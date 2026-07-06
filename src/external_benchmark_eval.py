"""
External Benchmark Evaluation

Evaluates coherence prediction on external benchmarks (DiscoEval tasks):
- BSOarxiv (academic text, hardest)
- BSOwiki (Wikipedia text)
- BSOrocstory (narrative text)
- DCwiki (discourse coherence, Wikipedia)
- DCchat (discourse coherence, chat)
- GCDC (pre-computed features, multi-domain)

Uses 7 baseline features extracted from raw sentences.
Supports optional extra features from CSV (e.g., Bhaskar's quantum features).
Supports pre-computed feature datasets (GCDC).
Supports quantum feature merging from Bhaskar's deliverables.
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    brier_score_loss,
    log_loss,
)

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.feature_extractor import CoherenceFeatureExtractor, extract_features_from_dataset

logger = logging.getLogger(__name__)

EXTERNAL_DATASETS = {
    "BSOarxiv": {"dataset_name": "discoeval", "task": "BSOarxiv", "domain": "Academic"},
    "BSOwiki": {"dataset_name": "discoeval", "task": "BSOwiki", "domain": "Factual"},
    "BSOrocstory": {"dataset_name": "discoeval", "task": "BSOrocstory", "domain": "Narrative"},
    "DCwiki": {"dataset_name": "discoeval", "task": "DCwiki", "domain": "Factual"},
    "DCchat": {"dataset_name": "discoeval", "task": "DCchat", "domain": "Conversational"},
}

PRECOMPUTED_DATASETS = {
    "GCDC": {
        "csv_path": "archive/week-6/day38_gcdc_scores.csv",
        "label_column": "binary_label",
        "feature_columns": [
            "von_neumann_entropy",
            "interaction_entropy",
            "topic_velocity",
            "neighbor_score",
        ],
        "domain": "Multi-domain (Clinton, Enron, Yelp, Yahoo)",
        "task": "Discourse Coherence Classification",
        "description": "GCDC dataset with pre-computed features (no raw sentences available)",
    },
}

QUANTUM_FEATURE_CSVS = {
    "quantum_similarity": {
        "path": "results/quantum_features/quantum_similarity_features.csv",
        "features": ["Fidelity", "Trace Similarity", "Quantum Overlap", "State Correlation"],
        "description": "Quantum state similarity measures",
    },
    "attention": {
        "path": "results/quantum_features/attention_features.csv",
        "features": ["Quantum Attention Weights", "State-Aware Attention", "Coherence Attention Maps"],
        "description": "Quantum attention mechanisms",
    },
    "propagation": {
        "path": "results/quantum_features/propagation_features.csv",
        "features": ["State Diffusion", "Coherence Flow", "Information Transport"],
        "description": "Quantum information propagation",
    },
    "representation": {
        "path": "results/quantum_features/quantum_representation_features.csv",
        "features": [
            "Fidelity", "Trace Similarity", "Quantum Overlap", "State Correlation",
            "Coherence Attention Maps", "Quantum Attention Weights", "State-Aware Attention",
            "Coherence Flow", "Information Transport", "State Diffusion",
        ],
        "description": "Combined quantum representation features",
    },
}

CLASSIFIERS = {
    "LR": lambda rs: LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=rs
    ),
    "RF": lambda rs: RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=rs
    ),
}


class ExternalBenchmarkEvaluator:
    """
    Evaluates coherence models on external benchmarks.

    Workflow:
    1. Load dataset via DatasetLoader
    2. Extract 7 baseline features via CoherenceFeatureExtractor
    3. Merge optional extra features from CSV
    4. Train + evaluate with 5-fold stratified CV
    5. Compute metrics with bootstrap confidence intervals
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        random_state: int = 42,
        n_folds: int = 5,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.random_state = random_state
        self.n_folds = n_folds
        self.dataset_loader = DatasetLoader(data_dir="data")
        self.feature_extractor = CoherenceFeatureExtractor(
            model_name=model_name, batch_size=batch_size
        )
        self._results_cache = {}

    def load_dataset(
        self, dataset_name: str, split: str = "test"
    ) -> List[CoherenceExample]:
        if dataset_name not in EXTERNAL_DATASETS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(EXTERNAL_DATASETS.keys())}"
            )
        info = EXTERNAL_DATASETS[dataset_name]
        examples = self.dataset_loader.load(
            info["dataset_name"], split=split, task=info["task"]
        )
        logger.info(f"Loaded {dataset_name} ({split}): {len(examples)} examples")
        return examples

    def extract_features(
        self, examples: List[CoherenceExample]
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        X, y, feature_names = extract_features_from_dataset(
            examples,
            model_name=self.model_name,
            batch_size=self.batch_size,
        )
        return X, y, feature_names

    def merge_extra_features(
        self,
        X: np.ndarray,
        feature_names: List[str],
        extra_csv_path: str,
        story_ids: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Merge additional features from a CSV file.

        Parameters
        ----------
        X : np.ndarray
            Baseline features (n_examples, n_baseline_features).
        feature_names : list of str
            Names of baseline features.
        extra_csv_path : str
            Path to CSV with extra features. Must have a 'story_id' column
            if story_ids is provided, otherwise row-order merge.
        story_ids : list of str, optional
            Story IDs for matching rows to the CSV.

        Returns
        -------
        X_merged : np.ndarray
            Combined features.
        merged_names : list of str
            Combined feature names.
        """
        if not os.path.exists(extra_csv_path):
            logger.warning(f"Extra features CSV not found: {extra_csv_path}")
            return X, feature_names

        extra_df = pd.read_csv(extra_csv_path)
        logger.info(
            f"Loaded extra features: {extra_csv_path} "
            f"({len(extra_df)} rows, {len(extra_df.columns)} columns)"
        )

        if story_ids is not None and "story_id" in extra_df.columns:
            extra_df = extra_df.set_index("story_id")
            extra_df = extra_df.loc[extra_df.index.isin(story_ids)]
            extra_arr = extra_df.values[: len(X)]
        else:
            extra_arr = extra_df.values[: len(X)]

        if extra_arr.shape[0] < X.shape[0]:
            pad = np.zeros((X.shape[0] - extra_arr.shape[0], extra_arr.shape[1]))
            extra_arr = np.vstack([extra_arr, pad])

        extra_names = [f"extra_{c}" for c in extra_df.columns]
        X_merged = np.hstack([X, extra_arr[: X.shape[0]]])
        merged_names = feature_names + extra_names

        logger.info(
            f"Merged features: {X.shape[1]} -> {X_merged.shape[1]} "
            f"(added {len(extra_names)} extra features)"
        )
        return X_merged, merged_names

    def merge_quantum_features(
        self,
        X: np.ndarray,
        feature_names: List[str],
        story_ids: Optional[List[str]] = None,
        feature_groups: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Merge quantum features from Bhaskar's CSVs.

        Parameters
        ----------
        X : np.ndarray
            Baseline features (n_examples, n_baseline_features).
        feature_names : list of str
            Names of baseline features.
        story_ids : list of str, optional
            Story IDs for matching rows to the CSVs.
        feature_groups : list of str, optional
            Which quantum feature groups to include.
            Options: "quantum_similarity", "attention", "propagation", "representation"
            Default: all available groups.

        Returns
        -------
        X_merged : np.ndarray
            Combined features.
        merged_names : list of str
            Combined feature names.
        """
        if feature_groups is None:
            feature_groups = list(QUANTUM_FEATURE_CSVS.keys())

        X_merged = X
        merged_names = list(feature_names)
        seen_features = set(feature_names)  # Track to avoid duplicates

        for group_name in feature_groups:
            if group_name not in QUANTUM_FEATURE_CSVS:
                logger.warning(f"Unknown quantum feature group: {group_name}")
                continue

            group_info = QUANTUM_FEATURE_CSVS[group_name]
            csv_path = group_info["path"]

            if not os.path.exists(csv_path):
                logger.warning(f"Quantum features CSV not found: {csv_path}")
                continue

            extra_df = pd.read_csv(csv_path)
            logger.info(
                f"Loaded quantum features ({group_name}): {csv_path} "
                f"({len(extra_df)} rows, {len(extra_df.columns)} columns)"
            )

            # Select only NEW features (not already added)
            available_features = [
                f for f in group_info["features"]
                if f in extra_df.columns and f not in seen_features
            ]
            if not available_features:
                logger.info(f"  Skipping {group_name}: all features already added")
                continue

            extra_arr = extra_df[available_features].values

            # Pad or truncate to match X shape
            if extra_arr.shape[0] < X.shape[0]:
                pad = np.zeros((X.shape[0] - extra_arr.shape[0], extra_arr.shape[1]))
                extra_arr = np.vstack([extra_arr, pad])
            elif extra_arr.shape[0] > X.shape[0]:
                extra_arr = extra_arr[: X.shape[0]]

            # Handle NaN/Inf
            extra_arr = np.nan_to_num(extra_arr, nan=0.0, posinf=0.0, neginf=0.0)

            X_merged = np.hstack([X_merged, extra_arr])
            merged_names.extend(available_features)
            seen_features.update(available_features)
            logger.info(
                f"  Added {len(available_features)} NEW features from {group_name}: {available_features}"
            )

        logger.info(
            f"Total features after quantum merge: {X.shape[1]} -> {X_merged.shape[1]}"
        )
        return X_merged, merged_names

    def evaluate_single(
        self,
        X: np.ndarray,
        y: np.ndarray,
        classifier_name: str = "LR",
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single classifier on a dataset using 5-fold stratified CV.

        Returns
        -------
        dict with keys: classifier, n_samples, n_features, metrics, fold_results
        """
        if len(np.unique(y)) < 2:
            return {"error": "Only one class present", "classifier": classifier_name}

        clf_factory = CLASSIFIERS.get(classifier_name)
        if clf_factory is None:
            raise ValueError(
                f"Unknown classifier: {classifier_name}. "
                f"Available: {list(CLASSIFIERS.keys())}"
            )

        skf = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=self.random_state
        )

        fold_metrics = []
        all_y_true = []
        all_y_pred = []
        all_y_prob = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            clf = clf_factory(self.random_state)
            clf.fit(X_train_s, y_train)

            y_pred = clf.predict(X_test_s)
            y_prob = clf.predict_proba(X_test_s)[:, 1]

            try:
                auc = roc_auc_score(y_test, y_prob)
            except ValueError:
                auc = 0.5

            fold_result = {
                "fold": fold_idx,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "auc": float(auc),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            }
            fold_metrics.append(fold_result)

            all_y_true.extend(y_test.tolist())
            all_y_pred.extend(y_pred.tolist())
            all_y_prob.extend(y_prob.tolist())

        all_y_true = np.array(all_y_true)
        all_y_prob = np.array(all_y_prob)

        mean_metrics = {
            "accuracy": float(np.mean([f["accuracy"] for f in fold_metrics])),
            "f1": float(np.mean([f["f1"] for f in fold_metrics])),
            "auc": float(np.mean([f["auc"] for f in fold_metrics])),
            "precision": float(np.mean([f["precision"] for f in fold_metrics])),
            "recall": float(np.mean([f["recall"] for f in fold_metrics])),
            "std_accuracy": float(np.std([f["accuracy"] for f in fold_metrics])),
            "std_f1": float(np.std([f["f1"] for f in fold_metrics])),
            "std_auc": float(np.std([f["auc"] for f in fold_metrics])),
        }

        try:
            mean_metrics["brier"] = float(brier_score_loss(all_y_true, all_y_prob))
        except Exception:
            mean_metrics["brier"] = None

        try:
            mean_metrics["log_loss"] = float(log_loss(all_y_true, all_y_prob))
        except Exception:
            mean_metrics["log_loss"] = None

        ci = self._bootstrap_ci(all_y_prob, all_y_true)

        return {
            "classifier": classifier_name,
            "n_samples": len(y),
            "n_features": X.shape[1],
            "feature_names": feature_names or [],
            "metrics": mean_metrics,
            "confidence_intervals": ci,
            "fold_results": fold_metrics,
        }

    def _bootstrap_ci(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
    ) -> Dict[str, float]:
        rng = np.random.RandomState(self.random_state)
        n = len(scores)
        boot_aucs = []

        for _ in range(n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            boot_scores = scores[idx]
            boot_labels = labels[idx]
            if len(np.unique(boot_labels)) < 2:
                continue
            try:
                boot_aucs.append(float(roc_auc_score(boot_labels, boot_scores)))
            except ValueError:
                continue

        if not boot_aucs:
            return {"auc_ci_lower": 0.5, "auc_ci_upper": 0.5, "auc_ci_mean": 0.5}

        alpha = 1 - ci_level
        return {
            "auc_ci_lower": float(np.percentile(boot_aucs, 100 * alpha / 2)),
            "auc_ci_upper": float(np.percentile(boot_aucs, 100 * (1 - alpha / 2))),
            "auc_ci_mean": float(np.mean(boot_aucs)),
        }

    def evaluate_dataset(
        self,
        dataset_name: str,
        split: str = "test",
        classifier_names: Optional[List[str]] = None,
        extra_features_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full evaluation pipeline for one external dataset.

        Parameters
        ----------
        dataset_name : str
            One of: BSOarxiv, BSOwiki, BSOrocstory, DCwiki, DCchat
        split : str
            Dataset split to evaluate on.
        classifier_names : list of str, optional
            Classifiers to evaluate. Default: ["LR", "RF"].
        extra_features_csv : str, optional
            Path to CSV with additional features to merge.

        Returns
        -------
        dict with dataset info, per-classifier results, and feature info
        """
        if classifier_names is None:
            classifier_names = ["LR", "RF"]

        logger.info(f"=== Evaluating {dataset_name} ({split}) ===")
        t0 = time.time()

        examples = self.load_dataset(dataset_name, split)
        X, y, feature_names = self.extract_features(examples)

        story_ids = [ex.metadata.get("story_id", str(i)) for i, ex in enumerate(examples)]

        if extra_features_csv is not None:
            X, feature_names = self.merge_extra_features(
                X, feature_names, extra_features_csv, story_ids
            )

        logger.info(
            f"  Features: {X.shape[1]}, Samples: {len(y)}, "
            f"Class balance: {np.mean(y):.3f}"
        )

        results = {
            "dataset": dataset_name,
            "domain": EXTERNAL_DATASETS[dataset_name]["domain"],
            "split": split,
            "n_samples": int(len(y)),
            "n_features": int(X.shape[1]),
            "class_balance": float(np.mean(y)),
            "feature_names": feature_names,
            "classifiers": {},
            "elapsed_seconds": 0.0,
        }

        for clf_name in classifier_names:
            logger.info(f"  Training {clf_name}...")
            clf_result = self.evaluate_single(X, y, clf_name, feature_names)
            results["classifiers"][clf_name] = clf_result
            logger.info(
                f"    {clf_name}: AUC={clf_result['metrics']['auc']:.4f}, "
                f"F1={clf_result['metrics']['f1']:.4f}"
            )

        results["elapsed_seconds"] = round(time.time() - t0, 2)
        self._results_cache[dataset_name] = results
        return results

    def evaluate_precomputed_dataset(
        self,
        dataset_name: str,
        classifier_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a dataset with pre-computed features (no raw sentences needed).

        Used for datasets like GCDC where features are already computed.
        """
        if dataset_name not in PRECOMPUTED_DATASETS:
            raise ValueError(
                f"Unknown precomputed dataset: {dataset_name}. "
                f"Available: {list(PRECOMPUTED_DATASETS.keys())}"
            )

        info = PRECOMPUTED_DATASETS[dataset_name]
        csv_path = info["csv_path"]

        if not os.path.exists(csv_path):
            return {"error": f"CSV not found: {csv_path}", "dataset": dataset_name}

        t0 = time.time()
        logger.info(f"Evaluating precomputed dataset: {dataset_name}")

        df = pd.read_csv(csv_path)
        logger.info(f"  Loaded {len(df)} rows from {csv_path}")

        y = df[info["label_column"]].values
        feature_cols = [c for c in info["feature_columns"] if c in df.columns]
        X = df[feature_cols].values
        feature_names = feature_cols

        logger.info(
            f"  Features: {X.shape[1]}, Samples: {len(y)}, "
            f"Class balance: {np.mean(y):.3f}"
        )

        if classifier_names is None:
            classifier_names = list(CLASSIFIERS.keys())

        results = {
            "dataset": dataset_name,
            "domain": info["domain"],
            "split": "all",
            "n_samples": int(len(y)),
            "n_features": int(X.shape[1]),
            "class_balance": float(np.mean(y)),
            "feature_names": feature_names,
            "classifiers": {},
            "elapsed_seconds": 0.0,
            "data_type": "precomputed",
            "note": info["description"],
        }

        for clf_name in classifier_names:
            logger.info(f"  Training {clf_name}...")
            clf_result = self.evaluate_single(X, y, clf_name, feature_names)
            results["classifiers"][clf_name] = clf_result
            logger.info(
                f"    {clf_name}: AUC={clf_result['metrics']['auc']:.4f}, "
                f"F1={clf_result['metrics']['f1']:.4f}"
            )

        results["elapsed_seconds"] = round(time.time() - t0, 2)
        self._results_cache[dataset_name] = results
        return results

    def evaluate_dataset_with_quantum(
        self,
        dataset_name: str,
        split: str = "test",
        classifier_names: Optional[List[str]] = None,
        quantum_groups: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a dataset with baseline features + quantum features.
        """
        if classifier_names is None:
            classifier_names = ["LR", "RF"]

        logger.info(f"=== Evaluating {dataset_name} with quantum features ===")
        t0 = time.time()

        examples = self.load_dataset(dataset_name, split)
        X, y, feature_names = self.extract_features(examples)

        story_ids = [ex.metadata.get("story_id", str(i)) for i, ex in enumerate(examples)]

        X, feature_names = self.merge_quantum_features(
            X, feature_names, story_ids, quantum_groups
        )

        logger.info(
            f"  Features: {X.shape[1]}, Samples: {len(y)}, "
            f"Class balance: {np.mean(y):.3f}"
        )

        results = {
            "dataset": dataset_name,
            "domain": EXTERNAL_DATASETS[dataset_name]["domain"],
            "split": split,
            "n_samples": int(len(y)),
            "n_features": int(X.shape[1]),
            "class_balance": float(np.mean(y)),
            "feature_names": feature_names,
            "classifiers": {},
            "elapsed_seconds": 0.0,
            "includes_quantum_features": True,
            "quantum_groups": quantum_groups or list(QUANTUM_FEATURE_CSVS.keys()),
        }

        for clf_name in classifier_names:
            logger.info(f"  Training {clf_name}...")
            clf_result = self.evaluate_single(X, y, clf_name, feature_names)
            results["classifiers"][clf_name] = clf_result
            logger.info(
                f"    {clf_name}: AUC={clf_result['metrics']['auc']:.4f}, "
                f"F1={clf_result['metrics']['f1']:.4f}"
            )

        results["elapsed_seconds"] = round(time.time() - t0, 2)
        return results

    def evaluate_all(
        self,
        dataset_names: Optional[List[str]] = None,
        split: str = "test",
        classifier_names: Optional[List[str]] = None,
        extra_features_csv: Optional[str] = None,
        include_precomputed: bool = True,
    ) -> Dict[str, Any]:
        if dataset_names is None:
            dataset_names = list(EXTERNAL_DATASETS.keys())

        all_results = {}
        for ds_name in dataset_names:
            try:
                result = self.evaluate_dataset(
                    ds_name, split, classifier_names, extra_features_csv
                )
                all_results[ds_name] = result
            except Exception as e:
                logger.error(f"Failed to evaluate {ds_name}: {e}")
                all_results[ds_name] = {"error": str(e), "dataset": ds_name}

        if include_precomputed:
            for ds_name in PRECOMPUTED_DATASETS:
                try:
                    result = self.evaluate_precomputed_dataset(
                        ds_name, classifier_names
                    )
                    all_results[ds_name] = result
                except Exception as e:
                    logger.error(f"Failed to evaluate precomputed {ds_name}: {e}")
                    all_results[ds_name] = {"error": str(e), "dataset": ds_name}

        summary = self._generate_summary(all_results)
        return {"results": all_results, "summary": summary}

    def cross_domain_transfer(
        self,
        source_dataset: str,
        target_dataset: str,
        classifier_name: str = "LR",
        extra_features_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Train on source, evaluate on target.
        """
        logger.info(f"Cross-domain: {source_dataset} -> {target_dataset}")

        source_examples = self.load_dataset(source_dataset, "train")
        X_src, y_src, feature_names = self.extract_features(source_examples)

        target_examples = self.load_dataset(target_dataset, "test")
        X_tgt, y_tgt, _ = self.extract_features(target_examples)

        if extra_features_csv is not None:
            src_ids = [
                ex.metadata.get("story_id", str(i))
                for i, ex in enumerate(source_examples)
            ]
            tgt_ids = [
                ex.metadata.get("story_id", str(i))
                for i, ex in enumerate(target_examples)
            ]
            X_src, feature_names = self.merge_extra_features(
                X_src, feature_names, extra_features_csv, src_ids
            )
            X_tgt, _ = self.merge_extra_features(
                X_tgt, feature_names, extra_features_csv, tgt_ids
            )

        scaler = StandardScaler()
        X_src_s = scaler.fit_transform(X_src)
        X_tgt_s = scaler.transform(X_tgt)

        clf_factory = CLASSIFIERS[classifier_name]
        clf = clf_factory(self.random_state)
        clf.fit(X_src_s, y_src)

        y_pred = clf.predict(X_tgt_s)
        y_prob = clf.predict_proba(X_tgt_s)[:, 1]

        try:
            target_auc = float(roc_auc_score(y_tgt, y_prob))
        except ValueError:
            target_auc = 0.5

        source_result = self.evaluate_single(
            X_src, y_src, classifier_name, feature_names
        )
        source_auc = source_result["metrics"]["auc"]

        return {
            "source_dataset": source_dataset,
            "target_dataset": target_dataset,
            "classifier": classifier_name,
            "source_auc": source_auc,
            "target_auc": target_auc,
            "auc_drop": float(source_auc - target_auc),
            "generalization_ratio": float(
                target_auc / source_auc if source_auc > 0 else 0.0
            ),
            "source_f1": source_result["metrics"]["f1"],
            "target_f1": float(f1_score(y_tgt, y_pred, zero_division=0)),
        }

    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        summary = {"datasets": {}, "overall": {}}

        aucs_lr = []
        aucs_rf = []

        for ds_name, ds_result in results.items():
            if "error" in ds_result:
                summary["datasets"][ds_name] = {"status": "FAILED"}
                continue

            ds_summary = {
                "n_samples": ds_result["n_samples"],
                "domain": ds_result.get("domain", "unknown"),
            }

            for clf_name, clf_result in ds_result.get("classifiers", {}).items():
                if "error" in clf_result:
                    continue
                m = clf_result["metrics"]
                ds_summary[clf_name] = {
                    "auc": m["auc"],
                    "f1": m["f1"],
                    "accuracy": m["accuracy"],
                }
                if clf_name == "LR":
                    aucs_lr.append(m["auc"])
                elif clf_name == "RF":
                    aucs_rf.append(m["auc"])

            summary["datasets"][ds_name] = ds_summary

        if aucs_lr:
            summary["overall"]["LR_mean_auc"] = float(np.mean(aucs_lr))
        if aucs_rf:
            summary["overall"]["RF_mean_auc"] = float(np.mean(aucs_rf))

        return summary


def run_external_benchmark(
    output_dir: str = "results/external_benchmark",
    extra_features_csv: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Convenience function to run full external benchmark evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)

    evaluator = ExternalBenchmarkEvaluator(**kwargs)
    results = evaluator.evaluate_all(extra_features_csv=extra_features_csv)

    json_path = os.path.join(output_dir, "external_benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {json_path}")

    report = generate_report(results)
    md_path = os.path.join(output_dir, "external_benchmark_report.md")
    with open(md_path, "w") as f:
        f.write(report)
    logger.info(f"Report saved to {md_path}")

    return results


def generate_report(results: Dict[str, Any]) -> str:
    lines = [
        "# External Benchmark Evaluation Report",
        "",
        f"**Generated by:** External Benchmark Evaluator",
        f"**Protocol:** 5-fold stratified CV, StandardScaler, bootstrap 95% CI",
        "",
        "---",
        "",
        "## 1. Results Summary",
        "",
        "| Dataset | Domain | n_samples | LR AUC | LR F1 | RF AUC | RF F1 |",
        "|---------|--------|-----------|--------|-------|--------|-------|",
    ]

    summary = results.get("summary", {})
    for ds_name, ds_info in summary.get("datasets", {}).items():
        if "status" in ds_info and ds_info["status"] == "FAILED":
            lines.append(f"| {ds_name} | - | - | FAILED | - | FAILED | - |")
            continue
        domain = ds_info.get("domain", "?")
        n = ds_info.get("n_samples", "?")
        lr = ds_info.get("LR", {})
        rf = ds_info.get("RF", {})
        lr_auc = f"{lr.get('auc', 0):.4f}" if lr else "-"
        lr_f1 = f"{lr.get('f1', 0):.4f}" if lr else "-"
        rf_auc = f"{rf.get('auc', 0):.4f}" if rf else "-"
        rf_f1 = f"{rf.get('f1', 0):.4f}" if rf else "-"
        lines.append(f"| {ds_name} | {domain} | {n} | {lr_auc} | {lr_f1} | {rf_auc} | {rf_f1} |")

    lines.extend(
        [
            "",
            "## 2. Detailed Per-Dataset Results",
            "",
        ]
    )

    for ds_name, ds_result in results.get("results", {}).items():
        if "error" in ds_result:
            lines.append(f"### {ds_name} -- FAILED: {ds_result['error']}")
            continue

        lines.append(f"### {ds_name} ({ds_result.get('domain', '?')})")
        lines.append(f"- Samples: {ds_result['n_samples']}")
        lines.append(f"- Features: {ds_result['n_features']}")
        lines.append(f"- Class balance: {ds_result['class_balance']:.3f}")
        lines.append("")

        for clf_name, clf_result in ds_result.get("classifiers", {}).items():
            if "error" in clf_result:
                lines.append(f"  **{clf_name}:** FAILED")
                continue
            m = clf_result["metrics"]
            ci = clf_result.get("confidence_intervals", {})
            ci_str = ""
            if ci:
                ci_str = f" 95% CI: [{ci.get('auc_ci_lower', 0):.4f}, {ci.get('auc_ci_upper', 0):.4f}]"
            lines.append(
                f"  **{clf_name}:** AUC={m['auc']:.4f}{ci_str}, "
                f"F1={m['f1']:.4f}, Acc={m['accuracy']:.4f}"
            )

        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "*Report generated by External Benchmark Evaluator*",
        ]
    )

    return "\n".join(lines)
