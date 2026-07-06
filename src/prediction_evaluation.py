"""
Prediction Evaluation Framework

Unified framework for evaluating coherence prediction models:
- Classifier evaluation with train/test metrics and cross-validation
- Ranking quality evaluation (MRR, NDCG, precision@k)
- Prediction confidence and calibration analysis
- Comprehensive benchmark reporting
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

logger = logging.getLogger(__name__)


class ClassifierEvaluator:
    """
    Classifier evaluation with train/test metrics and cross-validation.

    Supports:
    - Single train/test evaluation
    - K-fold cross-validation
    - Multiple classifier comparison
    - Feature importance extraction
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def train_and_evaluate(
        self,
        classifier,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Train classifier and evaluate with comprehensive metrics.

        Parameters
        ----------
        classifier : sklearn-compatible classifier
            Must implement fit(), predict(), predict_proba().
        X_train, y_train : training data
        X_test, y_test : test data
        feature_names : optional list of feature names

        Returns
        -------
        dict with train_metrics, test_metrics, feature_importance, probability_data
        """
        from sklearn.preprocessing import StandardScaler

        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.int64)
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = np.asarray(y_test, dtype=np.int64)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        classifier.fit(X_train_scaled, y_train)

        train_pred = classifier.predict(X_train_scaled)
        test_pred = classifier.predict(X_test_scaled)
        test_proba = classifier.predict_proba(X_test_scaled)[:, 1]

        train_metrics = self._compute_metrics(y_train, train_pred, train_pred)
        test_metrics = self._compute_metrics(y_test, test_pred, test_proba)

        feature_importance = self._extract_feature_importance(
            classifier, feature_names, X_train.shape[1]
        )

        calibration_data = ConfidenceAnalyzer().compute_reliability_data(
            test_proba, y_test, n_bins=10
        )

        return {
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "feature_importance": feature_importance,
            "calibration_data": calibration_data,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_std": scaler.scale_.tolist(),
        }

    def cross_validate(
        self,
        classifier,
        X: np.ndarray,
        y: np.ndarray,
        k_folds: int = 5,
    ) -> Dict[str, Any]:
        """
        K-fold cross-validation with per-fold and aggregated metrics.

        Parameters
        ----------
        classifier : sklearn-compatible classifier
        X, y : full dataset
        k_folds : number of folds

        Returns
        -------
        dict with fold_results, mean_metrics, std_metrics, confidence_intervals
        """
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        kf = KFold(n_splits=k_folds, shuffle=True, random_state=self.random_state)
        fold_results = []

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            from sklearn.base import clone
            clf_fold = clone(classifier)
            clf_fold.fit(X_train_scaled, y_train)

            test_pred = clf_fold.predict(X_test_scaled)
            test_proba = clf_fold.predict_proba(X_test_scaled)[:, 1]

            fold_metrics = self._compute_metrics(y_test, test_pred, test_proba)
            fold_metrics["fold"] = fold_idx + 1
            fold_metrics["n_train"] = len(train_idx)
            fold_metrics["n_test"] = len(test_idx)
            fold_results.append(fold_metrics)

        metric_keys = [
            "accuracy", "precision", "recall", "f1_score", "roc_auc",
            "brier_score", "log_loss",
        ]
        mean_metrics = {}
        std_metrics = {}

        for key in metric_keys:
            values = [f[key] for f in fold_results if key in f]
            if values:
                mean_metrics[key] = float(np.mean(values))
                std_metrics[key] = float(np.std(values))

        confidence_intervals = {}
        test_scores = np.array([f.get("roc_auc", 0.0) for f in fold_results])
        if len(test_scores) > 1:
            ci_lower = float(np.percentile(test_scores, 2.5))
            ci_upper = float(np.percentile(test_scores, 97.5))
            confidence_intervals["roc_auc_95ci"] = [ci_lower, ci_upper]

        return {
            "fold_results": fold_results,
            "mean_metrics": mean_metrics,
            "std_metrics": std_metrics,
            "confidence_intervals": confidence_intervals,
            "k_folds": k_folds,
            "n_samples": len(y),
        }

    def evaluate_multiple_classifiers(
        self,
        classifiers_dict: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Compare multiple classifiers on same data.

        Parameters
        ----------
        classifiers_dict : {name: classifier_instance}
        X_train, y_train, X_test, y_test : data

        Returns
        -------
        dict of {classifier_name: evaluation_result}
        """
        results = {}
        for name, clf in classifiers_dict.items():
            logger.info(f"Evaluating classifier: {name}")
            try:
                result = self.train_and_evaluate(
                    clf, X_train, y_train, X_test, y_test, feature_names
                )
                result["classifier_name"] = name
                result["status"] = "success"
                results[name] = result
            except Exception as e:
                logger.error(f"Classifier {name} failed: {e}")
                results[name] = {
                    "classifier_name": name,
                    "status": "failed",
                    "error": str(e),
                }
        return results

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: np.ndarray,
    ) -> Dict[str, float]:
        """Compute comprehensive classification metrics."""
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "n_samples": len(y_true),
            "n_coherent": int(y_true.sum()),
            "n_incoherent": int((1 - y_true).sum()),
        }

        if len(np.unique(y_true)) >= 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
            metrics["brier_score"] = float(brier_score_loss(y_true, y_scores))
            metrics["log_loss"] = float(log_loss(y_true, np.column_stack([1 - y_scores, y_scores])))
        else:
            metrics["roc_auc"] = 0.0
            metrics["brier_score"] = 0.0
            metrics["log_loss"] = 0.0

        return metrics

    def _extract_feature_importance(
        self,
        classifier,
        feature_names: Optional[List[str]],
        n_features: int,
    ) -> Dict[str, Any]:
        """Extract feature importance from classifier."""
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]

        importance = {}
        if hasattr(classifier, "coef_"):
            coefs = classifier.coef_[0]
            for i, name in enumerate(feature_names[:len(coefs)]):
                importance[name] = {
                    "coefficient": float(coefs[i]),
                    "abs_coefficient": float(abs(coefs[i])),
                }
            importance["_sorted_by_importance"] = sorted(
                importance.keys(),
                key=lambda k: abs(importance[k].get("coefficient", 0)),
                reverse=True,
            )[:-1] if len(importance) > 1 else []
        elif hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            for i, name in enumerate(feature_names[:len(importances)]):
                importance[name] = {
                    "importance": float(importances[i]),
                }
            importance["_sorted_by_importance"] = sorted(
                [k for k in importance if not k.startswith("_")],
                key=lambda k: importance[k].get("importance", 0),
                reverse=True,
            )

        return importance


class RankingEvaluator:
    """
    Ranking quality evaluation for coherence scoring.

    Evaluates how well scoring functions rank coherent vs incoherent examples.
    """

    def __init__(self):
        pass

    def compute_mrr(self, scores: np.ndarray, labels: np.ndarray) -> float:
        """
        Compute Mean Reciprocal Rank.

        For each coherent example, find its rank among all examples
        scored by the method, then compute 1/rank.
        """
        scores = np.asarray(scores)
        labels = np.asarray(labels)

        coherent_indices = np.where(labels == 1)[0]
        if len(coherent_indices) == 0:
            return 0.0

        sorted_indices = np.argsort(-scores)
        ranks = []
        for idx in coherent_indices:
            rank = int(np.where(sorted_indices == idx)[0][0]) + 1
            ranks.append(1.0 / rank)

        return float(np.mean(ranks))

    def compute_ndcg(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        k: int = 5,
    ) -> float:
        """
        Compute Normalized Discounted Cumulative Gain at k.

        Parameters
        ----------
        scores : predicted scores
        labels : ground truth relevance labels (0/1)
        k : number of top positions to consider
        """
        scores = np.asarray(scores)
        labels = np.asarray(labels)

        sorted_indices = np.argsort(-scores)
        top_k_labels = labels[sorted_indices[:k]]

        gains = 2 ** top_k_labels - 1
        discounts = np.log2(np.arange(2, k + 2))
        dcg = float(np.sum(gains / discounts))

        ideal_labels = np.sort(labels)[::-1][:k]
        ideal_gains = 2 ** ideal_labels - 1
        idcg = float(np.sum(ideal_gains / discounts))

        return dcg / idcg if idcg > 0 else 0.0

    def compute_precision_at_k(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        k: int = 5,
    ) -> float:
        """Compute precision at k (fraction of top-k that are relevant)."""
        scores = np.asarray(scores)
        labels = np.asarray(labels)

        sorted_indices = np.argsort(-scores)
        top_k_labels = labels[sorted_indices[:k]]

        return float(np.mean(top_k_labels))

    def evaluate_ranking(
        self,
        scoring_fn: Callable[[List[List[str]]], np.ndarray],
        examples: List[Any],
    ) -> Dict[str, Any]:
        """
        Full ranking evaluation on a list of examples.

        Parameters
        ----------
        scoring_fn : function that takes list of sentence lists, returns scores
        examples : list of CoherenceExample or similar with .sentences and .label

        Returns
        -------
        dict with mrr, ndcg@5, precision@5, top1_accuracy
        """
        sentences_list = [ex.sentences for ex in examples]
        labels = np.array([ex.label for ex in examples])

        scores = scoring_fn(sentences_list)

        sorted_indices = np.argsort(-scores)
        top1_correct = int(labels[sorted_indices[0]] == 1) if len(sorted_indices) > 0 else 0

        return {
            "mrr": self.compute_mrr(scores, labels),
            "ndcg_5": self.compute_ndcg(scores, labels, k=5),
            "ndcg_10": self.compute_ndcg(scores, labels, k=10),
            "precision_at_5": self.compute_precision_at_k(scores, labels, k=5),
            "precision_at_10": self.compute_precision_at_k(scores, labels, k=10),
            "top1_accuracy": float(top1_correct),
            "n_examples": len(examples),
            "n_coherent": int(labels.sum()),
            "n_incoherent": int((1 - labels).sum()),
        }


class ConfidenceAnalyzer:
    """
    Prediction confidence and calibration analysis.

    Analyzes how well predicted probabilities reflect true correctness rates.
    """

    def __init__(self):
        pass

    def compute_expected_calibration_error(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Compute Expected Calibration Error (ECE).

        ECE = sum(|accuracy_in_bin - confidence_in_bin| * count_in_bin / n)
        """
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total = len(probabilities)

        for i in range(n_bins):
            mask = (probabilities >= bin_edges[i]) & (probabilities < bin_edges[i + 1])
            if i == n_bins - 1:
                mask = (probabilities >= bin_edges[i]) & (probabilities <= bin_edges[i + 1])

            count = mask.sum()
            if count == 0:
                continue

            bin_acc = float(labels[mask].mean())
            bin_conf = float(probabilities[mask].mean())
            ece += abs(bin_acc - bin_conf) * count / total

        return float(ece)

    def compute_maximum_calibration_error(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Compute Maximum Calibration Error (MCE)."""
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        max_error = 0.0

        for i in range(n_bins):
            mask = (probabilities >= bin_edges[i]) & (probabilities < bin_edges[i + 1])
            if i == n_bins - 1:
                mask = (probabilities >= bin_edges[i]) & (probabilities <= bin_edges[i + 1])

            count = mask.sum()
            if count == 0:
                continue

            bin_acc = float(labels[mask].mean())
            bin_conf = float(probabilities[mask].mean())
            max_error = max(max_error, abs(bin_acc - bin_conf))

        return float(max_error)

    def compute_reliability_data(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Compute data for reliability diagram.

        Returns bin_centers, bin_accuracies, bin_counts, bin_confidences.
        """
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = []
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []

        for i in range(n_bins):
            mask = (probabilities >= bin_edges[i]) & (probabilities < bin_edges[i + 1])
            if i == n_bins - 1:
                mask = (probabilities >= bin_edges[i]) & (probabilities <= bin_edges[i + 1])

            count = int(mask.sum())
            bin_counts.append(count)

            if count == 0:
                bin_centers.append(float((bin_edges[i] + bin_edges[i + 1]) / 2))
                bin_accuracies.append(0.0)
                bin_confidences.append(0.0)
            else:
                bin_centers.append(float(probabilities[mask].mean()))
                bin_accuracies.append(float(labels[mask].mean()))
                bin_confidences.append(float(probabilities[mask].mean()))

        return {
            "bin_centers": bin_centers,
            "bin_accuracies": bin_accuracies,
            "bin_confidences": bin_confidences,
            "bin_counts": bin_counts,
            "n_bins": n_bins,
            "ece": self.compute_expected_calibration_error(probabilities, labels, n_bins),
            "mce": self.compute_maximum_calibration_error(probabilities, labels, n_bins),
        }

    def analyze_confidence_distribution(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
        confidence_threshold: float = 0.6,
    ) -> Dict[str, Any]:
        """
        Analyze confidence distribution patterns.

        Returns stats on confidence by class, high/low confidence accuracy.
        """
        probabilities = np.asarray(probabilities)
        labels = np.asarray(labels, dtype=int)

        coherent_mask = labels == 1
        incoherent_mask = labels == 0

        high_conf_mask = probabilities >= confidence_threshold
        low_conf_mask = probabilities < confidence_threshold

        near_05_mask = (probabilities >= 0.4) & (probabilities <= 0.6)

        results = {
            "mean_confidence": float(np.mean(probabilities)),
            "std_confidence": float(np.std(probabilities)),
            "median_confidence": float(np.median(probabilities)),
            "n_high_confidence": int(high_conf_mask.sum()),
            "n_low_confidence": int(low_conf_mask.sum()),
            "n_near_decision_boundary": int(near_05_mask.sum()),
        }

        if high_conf_mask.sum() > 0:
            predictions_high = (probabilities[high_conf_mask] >= 0.5).astype(int)
            results["high_confidence_accuracy"] = float(
                np.mean(predictions_high == labels[high_conf_mask])
            )
        else:
            results["high_confidence_accuracy"] = 0.0

        if low_conf_mask.sum() > 0:
            predictions_low = (probabilities[low_conf_mask] >= 0.5).astype(int)
            results["low_confidence_accuracy"] = float(
                np.mean(predictions_low == labels[low_conf_mask])
            )
        else:
            results["low_confidence_accuracy"] = 0.0

        if coherent_mask.sum() > 0:
            results["mean_confidence_coherent"] = float(np.mean(probabilities[coherent_mask]))
        else:
            results["mean_confidence_coherent"] = 0.0

        if incoherent_mask.sum() > 0:
            results["mean_confidence_incoherent"] = float(np.mean(1 - probabilities[incoherent_mask]))
        else:
            results["mean_confidence_incoherent"] = 0.0

        return results


class PredictionBenchmark:
    """
    Unified benchmark interface combining classifier, ranking, and confidence evaluation.

    Provides a single entry point for comprehensive prediction model evaluation.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.classifier_evaluator = ClassifierEvaluator(random_state=random_state)
        self.ranking_evaluator = RankingEvaluator()
        self.confidence_analyzer = ConfidenceAnalyzer()

    def run_full_benchmark(
        self,
        classifiers_dict: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        scoring_fn: Optional[Callable] = None,
        test_examples: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run comprehensive benchmark: classifier + ranking + confidence analysis.

        Parameters
        ----------
        classifiers_dict : {name: classifier}
        X_train, y_train, X_test, y_test : data
        feature_names : optional feature names
        scoring_fn : optional scoring function for ranking evaluation
        test_examples : optional examples for ranking evaluation

        Returns
        -------
        dict with classifier_results, cross_validation, ranking, confidence
        """
        logger.info("Starting full prediction benchmark...")

        logger.info("Step 1: Classifier evaluation")
        classifier_results = self.classifier_evaluator.evaluate_multiple_classifiers(
            classifiers_dict, X_train, y_train, X_test, y_test, feature_names
        )

        logger.info("Step 2: Cross-validation (using first classifier)")
        first_clf_name = list(classifiers_dict.keys())[0]
        first_clf = classifiers_dict[first_clf_name]
        from sklearn.base import clone
        X_combined = np.vstack([X_train, X_test])
        y_combined = np.concatenate([y_train, y_test])
        cv_results = self.classifier_evaluator.cross_validate(
            clone(first_clf), X_combined, y_combined, k_folds=5
        )

        ranking_results = {}
        if scoring_fn is not None and test_examples is not None:
            logger.info("Step 3: Ranking evaluation")
            ranking_results = self.ranking_evaluator.evaluate_ranking(
                scoring_fn, test_examples
            )

        logger.info("Step 4: Confidence analysis")
        first_clf_result = classifier_results.get(first_clf_name, {})
        if first_clf_result.get("status") == "success":
            from sklearn.preprocessing import StandardScaler
            from sklearn.base import clone
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
            X_test_scaled = scaler.transform(np.asarray(X_test, dtype=np.float64))

            clf_for_conf = clone(first_clf)
            clf_for_conf.fit(X_train_scaled, np.asarray(y_train, dtype=np.int64))
            test_proba = clf_for_conf.predict_proba(X_test_scaled)[:, 1]

            confidence_results = {
                "calibration": self.confidence_analyzer.compute_reliability_data(
                    test_proba, np.asarray(y_test, dtype=int), n_bins=10
                ),
                "distribution": self.confidence_analyzer.analyze_confidence_distribution(
                    test_proba, np.asarray(y_test, dtype=int)
                ),
            }
        else:
            confidence_results = {"error": "No classifier available for confidence analysis"}

        benchmark_results = {
            "classifier_evaluation": classifier_results,
            "cross_validation": cv_results,
            "ranking_evaluation": ranking_results,
            "confidence_analysis": confidence_results,
            "metadata": {
                "n_train": len(y_train),
                "n_test": len(y_test),
                "n_features": X_train.shape[1] if len(X_train.shape) > 1 else 0,
                "feature_names": feature_names,
                "classifiers_evaluated": list(classifiers_dict.keys()),
            },
        }

        logger.info("Benchmark complete.")
        return benchmark_results

    def generate_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate text report from benchmark results.

        Parameters
        ----------
        results : output from run_full_benchmark
        output_path : optional path to save report

        Returns
        -------
        formatted report string
        """
        lines = []
        lines.append("=" * 70)
        lines.append("PREDICTION BENCHMARK REPORT")
        lines.append("=" * 70)
        lines.append("")

        meta = results.get("metadata", {})
        lines.append(f"Training samples: {meta.get('n_train', 'N/A')}")
        lines.append(f"Test samples: {meta.get('n_test', 'N/A')}")
        lines.append(f"Features: {meta.get('n_features', 'N/A')}")
        if meta.get("feature_names"):
            lines.append(f"Feature names: {', '.join(meta['feature_names'])}")
        lines.append("")

        lines.append("-" * 70)
        lines.append("CLASSIFIER EVALUATION")
        lines.append("-" * 70)
        header = (
            f"{'Classifier':<25} {'Accuracy':>10} {'F1':>10} "
            f"{'ROC-AUC':>10} {'Brier':>10}"
        )
        lines.append(header)
        lines.append("-" * len(header))

        for name, result in results.get("classifier_evaluation", {}).items():
            if result.get("status") != "success":
                lines.append(f"{name:<25} FAILED: {result.get('error', 'unknown')}")
                continue
            m = result.get("test_metrics", {})
            lines.append(
                f"{name:<25} "
                f"{m.get('accuracy', 0):>10.4f} "
                f"{m.get('f1_score', 0):>10.4f} "
                f"{m.get('roc_auc', 0):>10.4f} "
                f"{m.get('brier_score', 0):>10.4f}"
            )
        lines.append("")

        cv = results.get("cross_validation", {})
        if "mean_metrics" in cv:
            lines.append("-" * 70)
            lines.append("CROSS-VALIDATION (5-fold)")
            lines.append("-" * 70)
            mm = cv["mean_metrics"]
            sm = cv["std_metrics"]
            lines.append(f"ROC-AUC: {mm.get('roc_auc', 0):.4f} +/- {sm.get('roc_auc', 0):.4f}")
            lines.append(f"F1:      {mm.get('f1_score', 0):.4f} +/- {sm.get('f1_score', 0):.4f}")
            lines.append(f"Acc:     {mm.get('accuracy', 0):.4f} +/- {sm.get('accuracy', 0):.4f}")
            ci = cv.get("confidence_intervals", {}).get("roc_auc_95ci", [])
            if ci:
                lines.append(f"95% CI for ROC-AUC: [{ci[0]:.4f}, {ci[1]:.4f}]")
            lines.append("")

        ranking = results.get("ranking_evaluation", {})
        if ranking and "mrr" in ranking:
            lines.append("-" * 70)
            lines.append("RANKING EVALUATION")
            lines.append("-" * 70)
            lines.append(f"MRR:          {ranking.get('mrr', 0):.4f}")
            lines.append(f"NDCG@5:       {ranking.get('ndcg_5', 0):.4f}")
            lines.append(f"NDCG@10:      {ranking.get('ndcg_10', 0):.4f}")
            lines.append(f"Precision@5:  {ranking.get('precision_at_5', 0):.4f}")
            lines.append(f"Top-1 Acc:    {ranking.get('top1_accuracy', 0):.4f}")
            lines.append("")

        conf = results.get("confidence_analysis", {})
        if "calibration" in conf and "error" not in conf:
            lines.append("-" * 70)
            lines.append("CONFIDENCE ANALYSIS")
            lines.append("-" * 70)
            cal = conf["calibration"]
            lines.append(f"ECE: {cal.get('ece', 0):.4f}")
            lines.append(f"MCE: {cal.get('mce', 0):.4f}")
            dist = conf.get("distribution", {})
            lines.append(f"Mean confidence: {dist.get('mean_confidence', 0):.4f}")
            lines.append(f"High-conf accuracy: {dist.get('high_confidence_accuracy', 0):.4f}")
            lines.append(f"Low-conf accuracy:  {dist.get('low_confidence_accuracy', 0):.4f}")
            lines.append(f"Near boundary: {dist.get('n_near_decision_boundary', 0)} examples")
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
