"""
Prediction Reliability Analysis

Analyzes model prediction reliability through:
- Confidence calibration (ECE, MCE, Brier score)
- Prediction consistency across classifiers
- Uncertainty behavior (entropy, margin)
- Error analysis (misclassification patterns)

Extends existing ConfidenceAnalyzer from prediction_evaluation.py.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.prediction_evaluation import ConfidenceAnalyzer

logger = logging.getLogger(__name__)


class ReliabilityAnalyzer:
    """
    Comprehensive prediction reliability analysis.

    Analyzes:
    1. Calibration metrics (ECE, MCE, Brier, log loss)
    2. Confidence distribution analysis
    3. Uncertainty metrics (entropy, margin)
    4. Error patterns
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.confidence_analyzer = ConfidenceAnalyzer()

    def compute_calibration_metrics(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute calibration metrics.

        Returns
        -------
        dict with ece, mce, brier_score, log_loss, accuracy, roc_auc
        """
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)

        ece = self.confidence_analyzer.compute_expected_calibration_error(
            probabilities, labels, self.n_bins
        )
        mce = self.confidence_analyzer.compute_maximum_calibration_error(
            probabilities, labels, self.n_bins
        )

        brier = float(brier_score_loss(labels, probabilities))

        eps = 1e-10
        probs_clipped = np.clip(probabilities, eps, 1 - eps)
        ll = float(log_loss(labels, np.column_stack([1 - probs_clipped, probs_clipped])))

        predictions = (probabilities >= 0.5).astype(int)
        accuracy = float(accuracy_score(labels, predictions))

        roc_auc = 0.5
        if len(np.unique(labels)) >= 2:
            try:
                roc_auc = float(roc_auc_score(labels, probabilities))
            except Exception:
                pass

        return {
            "ece": ece,
            "mce": mce,
            "brier_score": brier,
            "log_loss": ll,
            "accuracy": accuracy,
            "roc_auc": roc_auc,
            "n_samples": len(labels),
            "n_coherent": int(labels.sum()),
            "n_incoherent": int((1 - labels).sum()),
        }

    def compute_reliability_diagram_data(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute data for reliability diagram visualization.
        """
        return self.confidence_analyzer.compute_reliability_data(
            probabilities, labels, self.n_bins
        )

    def analyze_confidence_distribution(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        confidence_threshold: float = 0.6,
    ) -> Dict[str, Any]:
        """
        Analyze confidence distribution patterns.
        """
        return self.confidence_analyzer.analyze_confidence_distribution(
            probabilities, labels, confidence_threshold
        )

    def compute_uncertainty_metrics(
        self,
        probabilities: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute uncertainty metrics from prediction probabilities.

        Metrics:
        - entropy: Shannon entropy of prediction distribution
        - margin: difference between top-2 class probabilities
        - confidence: max probability
        """
        probabilities = np.asarray(probabilities)
        eps = 1e-10
        probs_clipped = np.clip(probabilities, eps, 1 - eps)

        entropy_vals = -(
            probs_clipped * np.log2(probs_clipped) +
            (1 - probs_clipped) * np.log2(1 - probs_clipped)
        )

        margin = np.abs(probabilities - 0.5) * 2

        confidence = np.maximum(probabilities, 1 - probabilities)

        return {
            "entropy_mean": float(np.mean(entropy_vals)),
            "entropy_std": float(np.std(entropy_vals)),
            "entropy_max": float(np.max(entropy_vals)),
            "margin_mean": float(np.mean(margin)),
            "margin_std": float(np.std(margin)),
            "confidence_mean": float(np.mean(confidence)),
            "confidence_std": float(np.std(confidence)),
            "n_uncertain": int((margin < 0.1).sum()),
            "fraction_uncertain": float((margin < 0.1).mean()),
        }

    def analyze_error_patterns(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        features: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze patterns in misclassified examples.
        """
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)
        predictions = (probabilities >= 0.5).astype(int)

        correct_mask = predictions == labels
        error_mask = ~correct_mask

        n_errors = int(error_mask.sum())
        n_total = len(labels)
        error_rate = n_errors / n_total if n_total > 0 else 0.0

        error_probs = probabilities[error_mask] if n_errors > 0 else np.array([])
        correct_probs = probabilities[correct_mask] if n_errors < n_total else np.array([])

        analysis = {
            "n_errors": n_errors,
            "n_total": n_total,
            "error_rate": error_rate,
            "mean_error_confidence": float(np.mean(1 - error_probs)) if n_errors > 0 else 0.0,
            "mean_correct_confidence": float(np.mean(correct_probs)) if n_errors < n_total else 0.0,
        }

        if n_errors > 0:
            false_positives = int(((predictions == 1) & (labels == 0)).sum())
            false_negatives = int(((predictions == 0) & (labels == 1)).sum())
            analysis["false_positives"] = false_positives
            analysis["false_negatives"] = false_negatives

            if features is not None and feature_names is not None:
                error_features = features[error_mask]
                correct_features = features[correct_mask]
                feature_analysis = {}
                for i, name in enumerate(feature_names):
                    feature_analysis[name] = {
                        "error_mean": float(np.mean(error_features[:, i])),
                        "correct_mean": float(np.mean(correct_features[:, i])),
                        "difference": float(np.mean(error_features[:, i]) - np.mean(correct_features[:, i])),
                    }
                analysis["feature_patterns"] = feature_analysis

        return analysis

    def compute_all_metrics(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        features: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Compute all reliability metrics.
        """
        return {
            "calibration": self.compute_calibration_metrics(probabilities, labels),
            "reliability_diagram": self.compute_reliability_diagram_data(probabilities, labels),
            "confidence_distribution": self.analyze_confidence_distribution(probabilities, labels),
            "uncertainty": self.compute_uncertainty_metrics(probabilities),
            "error_analysis": self.analyze_error_patterns(probabilities, labels, features, feature_names),
        }


class CrossClassifierConsistency:
    """
    Analyzes prediction consistency across multiple classifiers.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def get_default_classifiers(self) -> Dict[str, Any]:
        return {
            "logistic_regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.random_state,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=self.random_state,
            ),
            "svm": SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=self.random_state,
            ),
        }

    def train_and_get_probabilities(
        self,
        classifiers: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Train classifiers and get probability predictions.
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        probabilities = {}
        for name, clf in classifiers.items():
            try:
                from sklearn.base import clone
                clf_copy = clone(clf)
                clf_copy.fit(X_train_scaled, y_train)
                proba = clf_copy.predict_proba(X_test_scaled)[:, 1]
                probabilities[name] = proba
            except Exception as e:
                logger.warning(f"Classifier {name} failed: {e}")

        return probabilities

    def compute_agreement_metrics(
        self,
        probabilities: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Compute agreement metrics across classifiers.
        """
        if len(probabilities) < 2:
            return {"error": "Need at least 2 classifiers"}

        names = list(probabilities.keys())
        predictions = {
            name: (proba >= 0.5).astype(int)
            for name, proba in probabilities.items()
        }

        pairwise_agreement = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                name_i, name_j = names[i], names[j]
                agreement = float(np.mean(predictions[name_i] == predictions[name_j]))
                pairwise_agreement[f"{name_i}_vs_{name_j}"] = agreement

        all_predictions = np.array([predictions[name] for name in names])
        unanimous_agreement = float(np.mean(np.all(all_predictions == all_predictions[0], axis=0)))

        mean_proba = np.mean([probabilities[name] for name in names], axis=0)
        proba_std = np.std([probabilities[name] for name in names], axis=0)

        return {
            "n_classifiers": len(names),
            "pairwise_agreement": pairwise_agreement,
            "mean_pairwise_agreement": float(np.mean(list(pairwise_agreement.values()))),
            "unanimous_agreement": unanimous_agreement,
            "mean_probability_std": float(np.mean(proba_std)),
            "max_probability_std": float(np.max(proba_std)),
        }


class ReliabilityBenchmark:
    """
    Orchestrates reliability analysis across multiple datasets.
    """

    def __init__(self, n_bins: int = 10, random_state: int = 42):
        self.n_bins = n_bins
        self.random_state = random_state
        self.reliability_analyzer = ReliabilityAnalyzer(n_bins=n_bins)
        self.consistency_analyzer = CrossClassifierConsistency(random_state=random_state)

    def run_dataset_analysis(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        dataset_name: str = "unknown",
    ) -> Dict[str, Any]:
        """
        Run full reliability analysis on a dataset.
        """
        from sklearn.model_selection import cross_val_predict

        logger.info(f"Running reliability analysis for {dataset_name}...")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        classifiers = self.consistency_analyzer.get_default_classifiers()

        all_proba = {}
        for name, clf in classifiers.items():
            try:
                from sklearn.base import clone
                clf_copy = clone(clf)
                proba = cross_val_predict(clf_copy, X_scaled, y, cv=5, method="predict_proba")[:, 1]
                all_proba[name] = proba
            except Exception as e:
                logger.warning(f"Classifier {name} failed: {e}")

        if not all_proba:
            return {"error": "All classifiers failed"}

        first_name = list(all_proba.keys())[0]
        main_proba = all_proba[first_name]

        metrics = self.reliability_analyzer.compute_all_metrics(
            main_proba, y, features=X, feature_names=feature_names
        )

        consistency = self.consistency_analyzer.compute_agreement_metrics(all_proba)

        return {
            "dataset": dataset_name,
            "n_samples": len(y),
            "n_features": X.shape[1],
            "main_classifier": first_name,
            "metrics": metrics,
            "consistency": consistency,
            "all_probabilities": {name: proba.tolist() for name, proba in all_proba.items()},
        }

    def generate_report(
        self,
        results: List[Dict[str, Any]],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate text report from reliability analysis results.
        """
        lines = []
        lines.append("=" * 70)
        lines.append("PREDICTION RELIABILITY REPORT")
        lines.append("Day 32: Prediction Reliability Analysis")
        lines.append("=" * 70)
        lines.append("")

        for result in results:
            if "error" in result:
                lines.append(f"Dataset: {result.get('dataset', 'unknown')} - ERROR: {result['error']}")
                continue

            dataset = result.get("dataset", "unknown")
            lines.append(f"Dataset: {dataset}")
            lines.append(f"  Samples: {result.get('n_samples', 0)}")
            lines.append(f"  Features: {result.get('n_features', 0)}")
            lines.append(f"  Classifier: {result.get('main_classifier', 'unknown')}")
            lines.append("")

            cal = result["metrics"]["calibration"]
            lines.append("  Calibration Metrics:")
            lines.append(f"    ECE: {cal['ece']:.4f}")
            lines.append(f"    MCE: {cal['mce']:.4f}")
            lines.append(f"    Brier Score: {cal['brier_score']:.4f}")
            lines.append(f"    Log Loss: {cal['log_loss']:.4f}")
            lines.append(f"    Accuracy: {cal['accuracy']:.4f}")
            lines.append(f"    ROC-AUC: {cal['roc_auc']:.4f}")
            lines.append("")

            unc = result["metrics"]["uncertainty"]
            lines.append("  Uncertainty Metrics:")
            lines.append(f"    Mean Entropy: {unc['entropy_mean']:.4f}")
            lines.append(f"    Mean Margin: {unc['margin_mean']:.4f}")
            lines.append(f"    Mean Confidence: {unc['confidence_mean']:.4f}")
            lines.append(f"    Uncertain Predictions: {unc['n_uncertain']} ({unc['fraction_uncertain']:.2%})")
            lines.append("")

            err = result["metrics"]["error_analysis"]
            lines.append("  Error Analysis:")
            lines.append(f"    Error Rate: {err['error_rate']:.4f}")
            lines.append(f"    Errors: {err['n_errors']}/{err['n_total']}")
            if "false_positives" in err:
                lines.append(f"    False Positives: {err['false_positives']}")
                lines.append(f"    False Negatives: {err['false_negatives']}")
            lines.append(f"    Mean Error Confidence: {err['mean_error_confidence']:.4f}")
            lines.append(f"    Mean Correct Confidence: {err['mean_correct_confidence']:.4f}")
            lines.append("")

            cons = result.get("consistency", {})
            if "error" not in cons:
                lines.append("  Cross-Classifier Consistency:")
                lines.append(f"    Classifiers: {cons.get('n_classifiers', 0)}")
                lines.append(f"    Mean Pairwise Agreement: {cons.get('mean_pairwise_agreement', 0):.4f}")
                lines.append(f"    Unanimous Agreement: {cons.get('unanimous_agreement', 0):.4f}")
                lines.append("")

            lines.append("-" * 70)

        lines.append("")
        lines.append("=" * 70)
        lines.append("SUMMARY")
        lines.append("=" * 70)

        if results:
            valid_results = [r for r in results if "error" not in r]
            if valid_results:
                avg_ece = np.mean([r["metrics"]["calibration"]["ece"] for r in valid_results])
                avg_brier = np.mean([r["metrics"]["calibration"]["brier_score"] for r in valid_results])
                avg_accuracy = np.mean([r["metrics"]["calibration"]["accuracy"] for r in valid_results])
                avg_error_rate = np.mean([r["metrics"]["error_analysis"]["error_rate"] for r in valid_results])

                lines.append(f"Average ECE: {avg_ece:.4f}")
                lines.append(f"Average Brier Score: {avg_brier:.4f}")
                lines.append(f"Average Accuracy: {avg_accuracy:.4f}")
                lines.append(f"Average Error Rate: {avg_error_rate:.4f}")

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
