"""
Tests for Prediction Evaluation Framework
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.prediction_evaluation import (
    ClassifierEvaluator,
    RankingEvaluator,
    ConfidenceAnalyzer,
    PredictionBenchmark,
)


@pytest.fixture
def synthetic_data():
    """Generate synthetic classification data."""
    rng = np.random.RandomState(42)
    n = 200
    X = rng.randn(n, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


@pytest.fixture
def split_data(synthetic_data):
    """Split synthetic data into train/test."""
    X, y = synthetic_data
    split = int(0.8 * len(X))
    return X[:split], y[:split], X[split:], y[split:]


@pytest.fixture
def sample_probabilities():
    """Generate sample probability predictions."""
    rng = np.random.RandomState(42)
    return rng.uniform(0.1, 0.9, 100)


@pytest.fixture
def sample_labels():
    """Generate sample binary labels."""
    rng = np.random.RandomState(42)
    return rng.randint(0, 2, 100)


class TestClassifierEvaluator:
    def test_train_and_evaluate(self, split_data):
        X_train, y_train, X_test, y_test = split_data
        clf = LogisticRegression(random_state=42, max_iter=1000)
        evaluator = ClassifierEvaluator(random_state=42)

        result = evaluator.train_and_evaluate(
            clf, X_train, y_train, X_test, y_test,
            feature_names=["f1", "f2", "f3", "f4"]
        )

        assert "train_metrics" in result
        assert "test_metrics" in result
        assert "feature_importance" in result
        assert "calibration_data" in result

        assert 0 <= result["train_metrics"]["accuracy"] <= 1
        assert 0 <= result["test_metrics"]["accuracy"] <= 1
        assert 0 <= result["test_metrics"]["roc_auc"] <= 1

    def test_cross_validate(self, synthetic_data):
        X, y = synthetic_data
        clf = LogisticRegression(random_state=42, max_iter=1000)
        evaluator = ClassifierEvaluator(random_state=42)

        result = evaluator.cross_validate(clf, X, y, k_folds=5)

        assert "fold_results" in result
        assert "mean_metrics" in result
        assert "std_metrics" in result
        assert len(result["fold_results"]) == 5
        assert 0 <= result["mean_metrics"]["roc_auc"] <= 1

    def test_evaluate_multiple_classifiers(self, split_data):
        X_train, y_train, X_test, y_test = split_data
        classifiers = {
            "LR": LogisticRegression(random_state=42, max_iter=1000),
            "RF": RandomForestClassifier(n_estimators=10, random_state=42),
        }
        evaluator = ClassifierEvaluator(random_state=42)

        results = evaluator.evaluate_multiple_classifiers(
            classifiers, X_train, y_train, X_test, y_test
        )

        assert "LR" in results
        assert "RF" in results
        assert results["LR"]["status"] == "success"
        assert results["RF"]["status"] == "success"


class TestRankingEvaluator:
    def test_compute_mrr(self):
        evaluator = RankingEvaluator()
        scores = np.array([0.9, 0.1, 0.8, 0.2])
        labels = np.array([1, 0, 0, 0])

        mrr = evaluator.compute_mrr(scores, labels)
        assert mrr == 1.0

    def test_compute_mrr_second_rank(self):
        evaluator = RankingEvaluator()
        scores = np.array([0.1, 0.9, 0.8, 0.2])
        labels = np.array([1, 0, 0, 0])

        mrr = evaluator.compute_mrr(scores, labels)
        # Coherent example (idx 0) has score 0.1, ranks 4th -> MRR = 1/4 = 0.25
        assert abs(mrr - 0.25) < 1e-6

    def test_compute_ndcg(self):
        evaluator = RankingEvaluator()
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        labels = np.array([1, 1, 0, 0])

        ndcg = evaluator.compute_ndcg(scores, labels, k=4)
        assert 0 <= ndcg <= 1

    def test_compute_precision_at_k(self):
        evaluator = RankingEvaluator()
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        labels = np.array([1, 1, 0, 0, 0])

        p_at_3 = evaluator.compute_precision_at_k(scores, labels, k=3)
        assert abs(p_at_3 - 2 / 3) < 1e-6


class TestConfidenceAnalyzer:
    def test_compute_expected_calibration_error(self, sample_probabilities, sample_labels):
        analyzer = ConfidenceAnalyzer()
        ece = analyzer.compute_expected_calibration_error(
            sample_probabilities, sample_labels, n_bins=10
        )
        assert 0 <= ece <= 1

    def test_compute_maximum_calibration_error(self, sample_probabilities, sample_labels):
        analyzer = ConfidenceAnalyzer()
        mce = analyzer.compute_maximum_calibration_error(
            sample_probabilities, sample_labels, n_bins=10
        )
        assert 0 <= mce <= 1

    def test_compute_reliability_data(self, sample_probabilities, sample_labels):
        analyzer = ConfidenceAnalyzer()
        data = analyzer.compute_reliability_data(
            sample_probabilities, sample_labels, n_bins=10
        )

        assert "bin_centers" in data
        assert "bin_accuracies" in data
        assert "bin_counts" in data
        assert "ece" in data
        assert "mce" in data
        assert len(data["bin_centers"]) == 10

    def test_analyze_confidence_distribution(self, sample_probabilities, sample_labels):
        analyzer = ConfidenceAnalyzer()
        result = analyzer.analyze_confidence_distribution(
            sample_probabilities, sample_labels
        )

        assert "mean_confidence" in result
        assert "std_confidence" in result
        assert "high_confidence_accuracy" in result
        assert "low_confidence_accuracy" in result
        assert 0 <= result["mean_confidence"] <= 1


class TestPredictionBenchmark:
    def test_run_full_benchmark(self, split_data):
        X_train, y_train, X_test, y_test = split_data
        classifiers = {
            "LR": LogisticRegression(random_state=42, max_iter=1000),
        }

        benchmark = PredictionBenchmark(random_state=42)
        results = benchmark.run_full_benchmark(
            classifiers_dict=classifiers,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=["f1", "f2", "f3", "f4"],
        )

        assert "classifier_evaluation" in results
        assert "cross_validation" in results
        assert "confidence_analysis" in results
        assert "metadata" in results
        assert results["metadata"]["n_train"] == len(y_train)
        assert results["metadata"]["n_test"] == len(y_test)

    def test_generate_report(self, split_data):
        X_train, y_train, X_test, y_test = split_data
        classifiers = {
            "LR": LogisticRegression(random_state=42, max_iter=1000),
        }

        benchmark = PredictionBenchmark(random_state=42)
        results = benchmark.run_full_benchmark(
            classifiers_dict=classifiers,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )

        report = benchmark.generate_report(results)
        assert "PREDICTION BENCHMARK REPORT" in report
        assert "CLASSIFIER EVALUATION" in report
        assert "CROSS-VALIDATION" in report
