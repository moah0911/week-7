"""
Reproducibility Analysis Module

Analyzes experimental reproducibility across multiple seeds:
- Multi-seed cross-validation
- Variance statistics for metrics
- Feature importance stability
- Confidence intervals

Day 37: Reproducibility Analysis
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


class ReproducibilityAnalyzer:
    """
    Analyzes experimental reproducibility across multiple seeds.

    Attributes
    ----------
    n_seeds : int
        Number of random seeds to use.
    seeds : list of int
        List of random seeds.
    k_folds : int
        Number of folds for cross-validation.
    """

    def __init__(self, n_seeds: int = 10, base_seed: int = 42, k_folds: int = 5):
        """
        Initialize ReproducibilityAnalyzer.

        Parameters
        ----------
        n_seeds : int
            Number of random seeds.
        base_seed : int
            Starting seed value.
        k_folds : int
            Number of folds for cross-validation.
        """
        self.n_seeds = n_seeds
        self.base_seed = base_seed
        self.seeds = list(range(base_seed, base_seed + n_seeds))
        self.k_folds = k_folds

    def _get_classifier(self, classifier_name: str = "logistic_regression", random_state: int = 42):
        """Get classifier by name."""
        if classifier_name == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            )
        elif classifier_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown classifier: {classifier_name}")

    def _compute_fold_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Compute metrics for a single fold."""
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "n_samples": len(y_true),
        }

        if len(np.unique(y_true)) >= 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        else:
            metrics["roc_auc"] = 0.0

        return metrics

    def _extract_feature_importance(self, classifier, feature_names: List[str]) -> Dict[str, float]:
        """Extract feature importance from classifier."""
        importance = {}
        if hasattr(classifier, "coef_"):
            coefs = classifier.coef_[0]
            for i, name in enumerate(feature_names[:len(coefs)]):
                importance[name] = float(abs(coefs[i]))
        elif hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            for i, name in enumerate(feature_names[:len(importances)]):
                importance[name] = float(importances[i])
        return importance

    def run_multi_seed_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        classifier_name: str = "logistic_regression",
    ) -> Dict[str, Any]:
        """
        Run K-fold cross-validation with multiple seeds.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels.
        feature_names : list of str, optional
            Feature names.
        classifier_name : str
            Classifier to use.

        Returns
        -------
        dict with per_seed_results and aggregated metrics
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]

        per_seed_results = {}
        all_fold_metrics = []

        for seed in self.seeds:
            logger.info(f"Running CV with seed {seed}...")
            kf = KFold(n_splits=self.k_folds, shuffle=True, random_state=seed)
            fold_results = []
            seed_feature_importance = []

            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                clf = self._get_classifier(classifier_name, random_state=seed)
                clf.fit(X_train_scaled, y_train)

                y_pred = clf.predict(X_test_scaled)
                y_proba = clf.predict_proba(X_test_scaled)[:, 1]

                fold_metrics = self._compute_fold_metrics(y_test, y_pred, y_proba)
                fold_metrics["fold"] = fold_idx + 1
                fold_metrics["seed"] = seed
                fold_results.append(fold_metrics)
                all_fold_metrics.append(fold_metrics)

                # Extract feature importance
                importance = self._extract_feature_importance(clf, feature_names)
                seed_feature_importance.append(importance)

            # Aggregate across folds for this seed
            seed_aggregated = self._aggregate_fold_results(fold_results)
            seed_aggregated["feature_importance"] = self._average_feature_importance(
                seed_feature_importance, feature_names
            )
            per_seed_results[seed] = seed_aggregated

        # Compute overall statistics
        overall_stats = self._compute_overall_statistics(per_seed_results)
        feature_stability = self._analyze_feature_importance_stability(
            per_seed_results, feature_names
        )

        return {
            "n_seeds": self.n_seeds,
            "k_folds": self.k_folds,
            "seeds": self.seeds,
            "classifier": classifier_name,
            "n_features": X.shape[1],
            "feature_names": feature_names,
            "per_seed_results": per_seed_results,
            "overall_statistics": overall_stats,
            "feature_importance_stability": feature_stability,
            "all_fold_metrics": all_fold_metrics,
        }

    def _aggregate_fold_results(self, fold_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate results across folds."""
        metric_keys = ["roc_auc", "f1_score", "accuracy", "precision", "recall"]
        aggregated = {}

        for key in metric_keys:
            values = [f[key] for f in fold_results if key in f]
            if values:
                aggregated[f"{key}_mean"] = float(np.mean(values))
                aggregated[f"{key}_std"] = float(np.std(values))

        # Use mean AUC as the primary metric for this seed
        aggregated["roc_auc"] = aggregated.get("roc_auc_mean", 0.0)
        aggregated["f1_score"] = aggregated.get("f1_score_mean", 0.0)
        aggregated["accuracy"] = aggregated.get("accuracy_mean", 0.0)

        return aggregated

    def _average_feature_importance(
        self, importance_list: List[Dict[str, float]], feature_names: List[str]
    ) -> Dict[str, float]:
        """Average feature importance across folds."""
        averaged = {}
        for name in feature_names:
            values = [imp.get(name, 0.0) for imp in importance_list]
            averaged[name] = float(np.mean(values)) if values else 0.0
        return averaged

    def _compute_overall_statistics(self, per_seed_results: Dict) -> Dict[str, Any]:
        """Compute overall statistics across seeds."""
        metric_keys = ["roc_auc", "f1_score", "accuracy"]
        statistics = {}

        for key in metric_keys:
            values = [per_seed_results[seed][key] for seed in self.seeds if key in per_seed_results[seed]]
            if values:
                values = np.array(values)
                mean_val = float(np.mean(values))
                std_val = float(np.std(values))
                cv = std_val / mean_val if mean_val > 0 else 0.0

                statistics[key] = {
                    "mean": mean_val,
                    "std": std_val,
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "range": float(np.max(values) - np.min(values)),
                    "cv": cv,
                    "cv_percent": cv * 100,
                    "ci_95_lower": float(np.percentile(values, 2.5)),
                    "ci_95_upper": float(np.percentile(values, 97.5)),
                    "stability": "STABLE" if cv < 0.01 else "MODERATE" if cv < 0.05 else "UNSTABLE",
                }

        return statistics

    def _analyze_feature_importance_stability(
        self, per_seed_results: Dict, feature_names: List[str]
    ) -> Dict[str, Any]:
        """Analyze feature importance stability across seeds."""
        # Collect feature importance for each seed
        seed_importances = {}
        for seed in self.seeds:
            if seed in per_seed_results and "feature_importance" in per_seed_results[seed]:
                seed_importances[seed] = per_seed_results[seed]["feature_importance"]

        if len(seed_importances) < 2:
            return {"error": "Not enough seeds for stability analysis"}

        # Compute pairwise Spearman correlations
        correlations = []
        seed_list = list(seed_importances.keys())

        for i in range(len(seed_list)):
            for j in range(i + 1, len(seed_list)):
                seed_i = seed_list[i]
                seed_j = seed_list[j]

                ranks_i = self._rank_features(seed_importances[seed_i], feature_names)
                ranks_j = self._rank_features(seed_importances[seed_j], feature_names)

                corr, _ = stats.spearmanr(ranks_i, ranks_j)
                correlations.append(float(corr) if not np.isnan(corr) else 0.0)

        # Compute per-feature stability
        per_feature_stability = {}
        for name in feature_names:
            values = [seed_importances[seed].get(name, 0.0) for seed in seed_list]
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                cv = std_val / mean_val if mean_val > 0 else 0.0
                per_feature_stability[name] = {
                    "mean_importance": float(mean_val),
                    "std_importance": float(std_val),
                    "cv": float(cv),
                    "stability": "STABLE" if cv < 0.1 else "MODERATE" if cv < 0.3 else "UNSTABLE",
                }

        # Rank features by stability
        stable_features = sorted(
            per_feature_stability.items(),
            key=lambda x: x[1]["cv"]
        )

        return {
            "mean_spearman_correlation": float(np.mean(correlations)) if correlations else 0.0,
            "min_spearman_correlation": float(np.min(correlations)) if correlations else 0.0,
            "max_spearman_correlation": float(np.max(correlations)) if correlations else 0.0,
            "per_feature_stability": per_feature_stability,
            "most_stable_features": [f[0] for f in stable_features[:3]],
            "least_stable_features": [f[0] for f in stable_features[-3:]],
        }

    def _rank_features(self, importance: Dict[str, float], feature_names: List[str]) -> List[int]:
        """Rank features by importance (descending)."""
        sorted_features = sorted(
            importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        rank_map = {name: rank for rank, (name, _) in enumerate(sorted_features)}
        return [rank_map.get(name, len(feature_names)) for name in feature_names]

    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generate reproducibility report.

        Parameters
        ----------
        results : dict
            Results from run_multi_seed_cv.

        Returns
        -------
        str with formatted report
        """
        lines = []
        lines.append("=" * 60)
        lines.append("REPRODUCIBILITY ANALYSIS REPORT - Day 37")
        lines.append("=" * 60)
        lines.append("")

        # Dataset info
        lines.append(f"Classifier: {results.get('classifier', 'N/A')}")
        lines.append(f"Seeds: {results.get('n_seeds', 'N/A')} ({results.get('seeds', [])[0]}-{results.get('seeds', [])[-1]})")
        lines.append(f"Folds: {results.get('k_folds', 'N/A')}")
        lines.append(f"Features: {results.get('n_features', 'N/A')}")
        lines.append("")

        # Overall statistics
        lines.append("-" * 60)
        lines.append("METRIC STABILITY ACROSS SEEDS")
        lines.append("-" * 60)
        lines.append("")

        stats = results.get("overall_statistics", {})
        for metric, stat in stats.items():
            lines.append(f"Metric: {metric}")
            lines.append(f"  Mean: {stat['mean']:.4f} ± {stat['std']:.4f}")
            lines.append(f"  Range: [{stat['min']:.4f}, {stat['max']:.4f}]")
            lines.append(f"  95% CI: [{stat['ci_95_lower']:.4f}, {stat['ci_95_upper']:.4f}]")
            lines.append(f"  CV: {stat['cv_percent']:.2f}% ({stat['stability']})")
            lines.append("")

        # Feature importance stability
        lines.append("-" * 60)
        lines.append("FEATURE IMPORTANCE STABILITY")
        lines.append("-" * 60)
        lines.append("")

        feature_stability = results.get("feature_importance_stability", {})
        if "error" not in feature_stability:
            lines.append(f"Mean Spearman correlation: {feature_stability['mean_spearman_correlation']:.4f}")
            lines.append(f"Range: [{feature_stability['min_spearman_correlation']:.4f}, {feature_stability['max_spearman_correlation']:.4f}]")
            lines.append("")

            lines.append("Most stable features:")
            for name in feature_stability.get("most_stable_features", []):
                info = feature_stability["per_feature_stability"].get(name, {})
                lines.append(f"  {name}: CV={info.get('cv', 0):.4f} ({info.get('stability', 'N/A')})")

            lines.append("")
            lines.append("Least stable features:")
            for name in feature_stability.get("least_stable_features", []):
                info = feature_stability["per_feature_stability"].get(name, {})
                lines.append(f"  {name}: CV={info.get('cv', 0):.4f} ({info.get('stability', 'N/A')})")

        lines.append("")
        lines.append("=" * 60)
        lines.append("END OF REPORT")
        lines.append("=" * 60)

        return "\n".join(lines)

    def generate_multi_dataset_report(self, all_results: Dict[str, Dict]) -> str:
        """
        Generate report for multiple datasets.

        Parameters
        ----------
        all_results : dict
            Dict mapping dataset name to results.

        Returns
        -------
        str with formatted report
        """
        lines = []
        lines.append("=" * 70)
        lines.append("REPRODUCIBILITY ANALYSIS - MULTI-DATASET REPORT")
        lines.append("Day 37: Reproducibility Analysis")
        lines.append("=" * 70)
        lines.append("")

        # Summary table
        lines.append("SUMMARY TABLE")
        lines.append("-" * 70)
        header = f"{'Dataset':<20} {'AUC Mean':>10} {'AUC Std':>10} {'AUC CV%':>10} {'F1 Mean':>10} {'F1 Std':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for dataset_name, results in all_results.items():
            stats = results.get("overall_statistics", {})
            auc = stats.get("roc_auc", {})
            f1 = stats.get("f1_score", {})

            lines.append(
                f"{dataset_name:<20} "
                f"{auc.get('mean', 0):>10.4f} "
                f"{auc.get('std', 0):>10.4f} "
                f"{auc.get('cv_percent', 0):>10.2f} "
                f"{f1.get('mean', 0):>10.4f} "
                f"{f1.get('std', 0):>10.4f}"
            )

        lines.append("")

        # Detailed results for each dataset
        for dataset_name, results in all_results.items():
            lines.append("=" * 70)
            lines.append(f"DATASET: {dataset_name}")
            lines.append("=" * 70)
            lines.append("")
            lines.append(self.generate_report(results))
            lines.append("")

        lines.append("=" * 70)
        lines.append("END OF MULTI-DATASET REPORT")
        lines.append("=" * 70)

        return "\n".join(lines)


def run_reproducibility_analysis(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
    dataset_name: str = "unknown",
    classifier_name: str = "logistic_regression",
    n_seeds: int = 10,
    k_folds: int = 5,
) -> Dict[str, Any]:
    """
    Run reproducibility analysis on a single dataset.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    feature_names : list of str, optional
        Feature names.
    dataset_name : str
        Dataset name.
    classifier_name : str
        Classifier to use.
    n_seeds : int
        Number of seeds.
    k_folds : int
        Number of folds.

    Returns
    -------
    dict with analysis results
    """
    analyzer = ReproducibilityAnalyzer(
        n_seeds=n_seeds,
        base_seed=42,
        k_folds=k_folds,
    )

    logger.info(f"Running reproducibility analysis for {dataset_name}...")
    results = analyzer.run_multi_seed_cv(
        X, y, feature_names, classifier_name
    )
    results["dataset"] = dataset_name

    return results
