"""
Cross-Dataset Generalization Evaluation

Evaluates how well coherence prediction models generalize across datasets:
- Train on one dataset, evaluate on another
- Measure generalization gap (performance drop)
- Identify which features transfer best
- Analyze domain mismatch effects

Supported datasets:
- ROCStories (cloze-style, 5-sentence stories)
- DCwiki (discourse coherence, Wikipedia paragraphs)
- DCchat (discourse coherence, chat conversations)
- BSOrocstory (breaking sentence order, ROCStories)
- BSOwiki (breaking sentence order, Wikipedia)
- BSOarxiv (breaking sentence order, ArXiv)
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
)

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.feature_extractor import CoherenceFeatureExtractor, extract_features_from_dataset

logger = logging.getLogger(__name__)


class CrossDatasetEvaluator:
    """
    Evaluates cross-dataset generalization for coherence prediction.

    Workflow:
    1. Load source and target datasets
    2. Extract features from both
    3. Train classifier on source
    4. Evaluate on target
    5. Compute generalization metrics
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.random_state = random_state
        self.dataset_loader = DatasetLoader(data_dir="data")
        self.feature_extractor = CoherenceFeatureExtractor(
            model_name=model_name, batch_size=batch_size
        )

    def load_dataset(
        self,
        dataset_name: str,
        split: str = "test",
        task: Optional[str] = None,
        max_examples: Optional[int] = None,
    ) -> List[CoherenceExample]:
        """
        Load a dataset split.

        Parameters
        ----------
        dataset_name : str
            "rocstories" or "discoeval"
        split : str
            "train", "validation", or "test"
        task : str, optional
            For discoeval: "DCwiki", "DCchat", "BSOrocstory", "BSOwiki", "BSOarxiv"
        max_examples : int, optional
            Limit number of examples (for faster experimentation)

        Returns
        -------
        list of CoherenceExample
        """
        examples = self.dataset_loader.load(dataset_name, split=split, task=task)

        if max_examples is not None and len(examples) > max_examples:
            rng = np.random.RandomState(self.random_state)
            indices = rng.choice(len(examples), size=max_examples, replace=False)
            examples = [examples[i] for i in sorted(indices)]

        logger.info(
            f"Loaded {dataset_name}/{split}"
            f"{f' (task={task})' if task else ''}: "
            f"{len(examples)} examples"
        )
        return examples

    def extract_features(
        self, examples: List[CoherenceExample]
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract features from a list of examples.

        Returns
        -------
        X : np.ndarray of shape (n_examples, n_features)
        y : np.ndarray of shape (n_examples,)
        feature_names : list of str
        """
        return extract_features_from_dataset(
            examples, model_name=self.model_name, batch_size=self.batch_size
        )

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        classifier_name: str = "logistic_regression",
    ) -> Dict[str, Any]:
        """
        Train classifier on source data, evaluate on target data.

        Parameters
        ----------
        X_train, y_train : source dataset features and labels
        X_test, y_test : target dataset features and labels
        classifier_name : str
            "logistic_regression", "random_forest", or "svm"

        Returns
        -------
        dict with train_metrics, test_metrics, feature_importance, scaler
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = self._get_classifier(classifier_name)
        clf.fit(X_train_scaled, y_train)

        train_pred = clf.predict(X_train_scaled)
        test_pred = clf.predict(X_test_scaled)
        test_proba = clf.predict_proba(X_test_scaled)[:, 1]

        train_metrics = self._compute_metrics(y_train, train_pred, None)
        test_metrics = self._compute_metrics(y_test, test_pred, test_proba)

        feature_importance = self._extract_feature_importance(clf)

        return {
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "feature_importance": feature_importance,
            "classifier_name": classifier_name,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_std": scaler.scale_.tolist(),
        }

    def run_cross_dataset_experiment(
        self,
        source_dataset: str,
        source_split: str,
        source_task: Optional[str],
        target_dataset: str,
        target_split: str,
        target_task: Optional[str],
        max_examples_per_dataset: Optional[int] = None,
        classifier_name: str = "logistic_regression",
    ) -> Dict[str, Any]:
        """
        Run full cross-dataset experiment.

        Parameters
        ----------
        source_dataset, source_split, source_task : source dataset specification
        target_dataset, target_split, target_task : target dataset specification
        max_examples_per_dataset : int, optional
            Limit examples for faster experimentation
        classifier_name : str
            Classifier to use

        Returns
        -------
        dict with source_info, target_info, results, generalization_metrics
        """
        t_start = time.time()

        logger.info("=" * 60)
        logger.info(f"Cross-Dataset Experiment")
        logger.info(f"  Source: {source_dataset}/{source_split}"
                     f"{f' (task={source_task})' if source_task else ''}")
        logger.info(f"  Target: {target_dataset}/{target_split}"
                     f"{f' (task={target_task})' if target_task else ''}")
        logger.info("=" * 60)

        source_examples = self.load_dataset(
            source_dataset, source_split, source_task, max_examples_per_dataset
        )
        target_examples = self.load_dataset(
            target_dataset, target_split, target_task, max_examples_per_dataset
        )

        logger.info("Extracting features for source dataset...")
        X_source, y_source, feature_names = self.extract_features(source_examples)

        logger.info("Extracting features for target dataset...")
        X_target, y_target, _ = self.extract_features(target_examples)

        logger.info(f"Source: {X_source.shape[0]} examples, {X_source.shape[1]} features")
        logger.info(f"Target: {X_target.shape[0]} examples, {X_target.shape[1]} features")
        logger.info(f"Source label distribution: {dict(zip(*np.unique(y_source, return_counts=True)))}")
        logger.info(f"Target label distribution: {dict(zip(*np.unique(y_target, return_counts=True)))}")

        results = self.train_and_evaluate(
            X_source, y_source, X_target, y_target, classifier_name
        )

        source_result = self.train_and_evaluate(
            X_source, y_source, X_source, y_source, classifier_name
        )

        generalization_metrics = self._compute_generalization_metrics(
            source_result["test_metrics"],
            results["test_metrics"],
            feature_names,
            source_result["feature_importance"],
            results["feature_importance"],
        )

        elapsed = time.time() - t_start

        experiment_result = {
            "source": {
                "dataset": source_dataset,
                "split": source_split,
                "task": source_task,
                "n_examples": len(source_examples),
                "n_coherent": int(y_source.sum()),
                "n_incoherent": int((1 - y_source).sum()),
            },
            "target": {
                "dataset": target_dataset,
                "split": target_split,
                "task": target_task,
                "n_examples": len(target_examples),
                "n_coherent": int(y_target.sum()),
                "n_incoherent": int((1 - y_target).sum()),
            },
            "source_result": source_result,
            "target_result": results,
            "generalization_metrics": generalization_metrics,
            "feature_names": feature_names,
            "classifier": classifier_name,
            "elapsed_seconds": elapsed,
        }

        logger.info(f"\nResults:")
        logger.info(f"  Source AUC: {source_result['test_metrics']['roc_auc']:.4f}")
        logger.info(f"  Target AUC: {results['test_metrics']['roc_auc']:.4f}")
        logger.info(f"  AUC Drop: {generalization_metrics['auc_drop']:.4f}")
        logger.info(f"  Generalization Ratio: {generalization_metrics['generalization_ratio']:.4f}")
        logger.info(f"  Completed in {elapsed:.1f}s")

        return experiment_result

    def _get_classifier(self, name: str):
        if name == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state,
            )
        elif name == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=self.random_state,
            )
        elif name == "svm":
            return SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=self.random_state,
            )
        else:
            raise ValueError(f"Unknown classifier: {name}")

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: Optional[np.ndarray],
    ) -> Dict[str, float]:
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "n_samples": len(y_true),
            "n_coherent": int(y_true.sum()),
            "n_incoherent": int((1 - y_true).sum()),
        }

        if y_scores is not None and len(np.unique(y_true)) >= 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
        else:
            metrics["roc_auc"] = 0.5

        return metrics

    def _extract_feature_importance(self, clf) -> Dict[str, float]:
        if hasattr(clf, "coef_"):
            coefs = clf.coef_[0]
            return {f"feature_{i}": float(c) for i, c in enumerate(coefs)}
        elif hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            return {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
        return {}

    def _compute_generalization_metrics(
        self,
        source_metrics: Dict[str, float],
        target_metrics: Dict[str, float],
        feature_names: List[str],
        source_importance: Dict[str, float],
        target_importance: Dict[str, float],
    ) -> Dict[str, Any]:
        source_auc = source_metrics.get("roc_auc", 0.5)
        target_auc = target_metrics.get("roc_auc", 0.5)

        auc_drop = source_auc - target_auc
        generalization_ratio = target_auc / source_auc if source_auc > 0 else 0.0

        source_acc = source_metrics.get("accuracy", 0.0)
        target_acc = target_metrics.get("accuracy", 0.0)
        accuracy_drop = source_acc - target_acc

        source_f1 = source_metrics.get("f1_score", 0.0)
        target_f1 = target_metrics.get("f1_score", 0.0)
        f1_drop = source_f1 - target_f1

        feature_importance_shift = {}
        for i, name in enumerate(feature_names):
            src_key = f"feature_{i}"
            src_imp = source_importance.get(src_key, 0.0)
            tgt_imp = target_importance.get(src_key, 0.0)
            feature_importance_shift[name] = {
                "source_importance": src_imp,
                "target_importance": tgt_imp,
                "shift": tgt_imp - src_imp,
                "relative_shift": (tgt_imp - src_imp) / abs(src_imp) if abs(src_imp) > 1e-10 else 0.0,
            }

        return {
            "source_auc": source_auc,
            "target_auc": target_auc,
            "auc_drop": auc_drop,
            "generalization_ratio": generalization_ratio,
            "source_accuracy": source_acc,
            "target_accuracy": target_acc,
            "accuracy_drop": accuracy_drop,
            "source_f1": source_f1,
            "target_f1": target_f1,
            "f1_drop": f1_drop,
            "feature_importance_shift": feature_importance_shift,
        }


class CrossDatasetBenchmark:
    """
    Orchestrates multiple cross-dataset experiments and generates comparison report.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.evaluator = CrossDatasetEvaluator(
            model_name=model_name, batch_size=batch_size, random_state=random_state
        )

    def run_all_experiments(
        self,
        max_examples_per_dataset: Optional[int] = None,
        classifier_name: str = "logistic_regression",
    ) -> Dict[str, Any]:
        """
        Run cross-dataset experiments as specified in the plan:
        - Train on ROCStories, evaluate on DCwiki, DCchat
        - Train on DCwiki, evaluate on ROCStories
        - Train on DCchat, evaluate on ROCStories

        Returns
        -------
        dict with all experiment results
        """
        experiments = [
            {
                "name": "rocstories_to_dcwiki",
                "source": ("rocstories", "test", None),
                "target": ("discoeval", "test", "DCwiki"),
            },
            {
                "name": "rocstories_to_dcchat",
                "source": ("rocstories", "test", None),
                "target": ("discoeval", "test", "DCchat"),
            },
            {
                "name": "dcwiki_to_rocstories",
                "source": ("discoeval", "test", "DCwiki"),
                "target": ("rocstories", "test", None),
            },
            {
                "name": "dcchat_to_rocstories",
                "source": ("discoeval", "test", "DCchat"),
                "target": ("rocstories", "test", None),
            },
        ]

        all_results = {}
        for exp in experiments:
            logger.info(f"\n{'#' * 60}")
            logger.info(f"# Experiment: {exp['name']}")
            logger.info(f"{'#' * 60}")

            src_ds, src_split, src_task = exp["source"]
            tgt_ds, tgt_split, tgt_task = exp["target"]

            result = self.evaluator.run_cross_dataset_experiment(
                source_dataset=src_ds,
                source_split=src_split,
                source_task=src_task,
                target_dataset=tgt_ds,
                target_split=tgt_split,
                target_task=tgt_task,
                max_examples_per_dataset=max_examples_per_dataset,
                classifier_name=classifier_name,
            )

            all_results[exp["name"]] = result

        return all_results

    def generate_report(
        self, results: Dict[str, Any], output_path: Optional[str] = None
    ) -> str:
        """
        Generate text report from cross-dataset experiment results.
        """
        lines = []
        lines.append("=" * 70)
        lines.append("CROSS-DATASET GENERALIZATION REPORT")
        lines.append("Day 31: Cross-Dataset Generalization Study")
        lines.append("=" * 70)
        lines.append("")

        lines.append("EXPERIMENT SUMMARY")
        lines.append("-" * 70)
        header = (
            f"{'Experiment':<30} {'Source AUC':>12} {'Target AUC':>12} "
            f"{'AUC Drop':>10} {'Gen. Ratio':>12}"
        )
        lines.append(header)
        lines.append("-" * len(header))

        for name, result in results.items():
            gm = result["generalization_metrics"]
            lines.append(
                f"{name:<30} "
                f"{gm['source_auc']:>12.4f} "
                f"{gm['target_auc']:>12.4f} "
                f"{gm['auc_drop']:>10.4f} "
                f"{gm['generalization_ratio']:>12.4f}"
            )

        lines.append("")
        lines.append("=" * 70)
        lines.append("DETAILED RESULTS")
        lines.append("=" * 70)

        for name, result in results.items():
            lines.append("")
            lines.append(f"--- {name.upper()} ---")
            src = result["source"]
            tgt = result["target"]
            src_task_str = f"/{src['task']}" if src["task"] else ""
            tgt_task_str = f"/{tgt['task']}" if tgt["task"] else ""
            lines.append(f"Source: {src['dataset']}{src_task_str}")
            lines.append(f"  Examples: {src['n_examples']}"
                         f" (coherent: {src['n_coherent']},"
                         f" incoherent: {src['n_incoherent']})")
            lines.append(f"Target: {tgt['dataset']}{tgt_task_str}")
            lines.append(f"  Examples: {tgt['n_examples']}"
                         f" (coherent: {tgt['n_coherent']},"
                         f" incoherent: {tgt['n_incoherent']})")

            sm = result["source_result"]["test_metrics"]
            tm = result["target_result"]["test_metrics"]
            lines.append(f"Source metrics: AUC={sm['roc_auc']:.4f}, "
                         f"Acc={sm['accuracy']:.4f}, F1={sm['f1_score']:.4f}")
            lines.append(f"Target metrics: AUC={tm['roc_auc']:.4f}, "
                         f"Acc={tm['accuracy']:.4f}, F1={tm['f1_score']:.4f}")

            gm = result["generalization_metrics"]
            lines.append(f"Generalization: AUC drop={gm['auc_drop']:.4f}, "
                         f"Ratio={gm['generalization_ratio']:.4f}")

            if gm.get("feature_importance_shift"):
                lines.append("Feature importance shift:")
                for feat_name, shift_data in gm["feature_importance_shift"].items():
                    lines.append(
                        f"  {feat_name}: "
                        f"source={shift_data['source_importance']:.4f}, "
                        f"target={shift_data['target_importance']:.4f}, "
                        f"shift={shift_data['shift']:.4f}"
                    )

        lines.append("")
        lines.append("=" * 70)
        lines.append("ANALYSIS")
        lines.append("=" * 70)

        if results:
            avg_auc_drop = np.mean([
                r["generalization_metrics"]["auc_drop"] for r in results.values()
            ])
            avg_gen_ratio = np.mean([
                r["generalization_metrics"]["generalization_ratio"] for r in results.values()
            ])

            lines.append(f"Average AUC drop: {avg_auc_drop:.4f}")
            lines.append(f"Average generalization ratio: {avg_gen_ratio:.4f}")

            best_experiment = max(
                results.items(),
                key=lambda x: x[1]["generalization_metrics"]["generalization_ratio"],
            )
            worst_experiment = min(
                results.items(),
                key=lambda x: x[1]["generalization_metrics"]["generalization_ratio"],
            )

            lines.append(f"\nBest generalization: {best_experiment[0]} "
                         f"(ratio={best_experiment[1]['generalization_metrics']['generalization_ratio']:.4f})")
            lines.append(f"Worst generalization: {worst_experiment[0]} "
                         f"(ratio={worst_experiment[1]['generalization_metrics']['generalization_ratio']:.4f})")
        else:
            lines.append("No experiments to analyze.")

        lines.append("")
        lines.append("=" * 70)
        lines.append("END OF REPORT")
        lines.append("=" * 70)

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")

        return report
