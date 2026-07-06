"""
Tests for Prediction Reliability Analysis (Day 32)

Tests calibration metrics, uncertainty metrics, error analysis, and consistency.
"""

import pytest
import numpy as np
import tempfile
import os

from src.reliability_analysis import (
    ReliabilityAnalyzer,
    CrossClassifierConsistency,
    ReliabilityBenchmark,
)


class TestReliabilityAnalyzer:
    """Tests for ReliabilityAnalyzer class."""

    def test_init(self):
        analyzer = ReliabilityAnalyzer(n_bins=10)
        assert analyzer.n_bins == 10

    def test_compute_calibration_metrics(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        labels = np.array([1, 1, 1, 0, 0, 0])

        metrics = analyzer.compute_calibration_metrics(probabilities, labels)

        assert "ece" in metrics
        assert "mce" in metrics
        assert "brier_score" in metrics
        assert "log_loss" in metrics
        assert "accuracy" in metrics
        assert "roc_auc" in metrics
        assert metrics["accuracy"] == 1.0
        assert metrics["roc_auc"] == 1.0
        assert metrics["n_samples"] == 6
        assert metrics["n_coherent"] == 3
        assert metrics["n_incoherent"] == 3

    def test_compute_calibration_metrics_perfect(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([1.0, 1.0, 0.0, 0.0])
        labels = np.array([1, 1, 0, 0])

        metrics = analyzer.compute_calibration_metrics(probabilities, labels)

        assert metrics["ece"] == 0.0
        assert metrics["accuracy"] == 1.0

    def test_compute_calibration_metrics_random(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.5, 0.5, 0.5, 0.5])
        labels = np.array([1, 0, 1, 0])

        metrics = analyzer.compute_calibration_metrics(probabilities, labels)

        assert metrics["ece"] >= 0.0
        assert metrics["mce"] >= 0.0
        assert metrics["brier_score"] >= 0.0

    def test_compute_reliability_diagram_data(self):
        analyzer = ReliabilityAnalyzer(n_bins=5)
        probabilities = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        labels = np.array([0, 0, 1, 1, 1])

        data = analyzer.compute_reliability_diagram_data(probabilities, labels)

        assert "bin_centers" in data
        assert "bin_accuracies" in data
        assert "bin_confidences" in data
        assert "bin_counts" in data
        assert "ece" in data
        assert "mce" in data
        assert len(data["bin_centers"]) == 5
        assert len(data["bin_accuracies"]) == 5

    def test_analyze_confidence_distribution(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.8, 0.3, 0.2, 0.55])
        labels = np.array([1, 1, 0, 0, 1])

        dist = analyzer.analyze_confidence_distribution(probabilities, labels)

        assert "mean_confidence" in dist
        assert "std_confidence" in dist
        assert "median_confidence" in dist
        assert "n_high_confidence" in dist
        assert "n_low_confidence" in dist
        assert "n_near_decision_boundary" in dist
        assert "high_confidence_accuracy" in dist
        assert "low_confidence_accuracy" in dist
        assert "mean_confidence_coherent" in dist
        assert "mean_confidence_incoherent" in dist

    def test_compute_uncertainty_metrics(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.8, 0.51, 0.49, 0.2])

        metrics = analyzer.compute_uncertainty_metrics(probabilities)

        assert "entropy_mean" in metrics
        assert "entropy_std" in metrics
        assert "margin_mean" in metrics
        assert "margin_std" in metrics
        assert "confidence_mean" in metrics
        assert "confidence_std" in metrics
        assert "n_uncertain" in metrics
        assert "fraction_uncertain" in metrics
        assert metrics["n_uncertain"] == 2
        assert metrics["fraction_uncertain"] == 0.4

    def test_analyze_error_patterns(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.2, 0.7, 0.3])
        labels = np.array([1, 1, 0, 0])

        patterns = analyzer.analyze_error_patterns(probabilities, labels)

        assert "n_errors" in patterns
        assert "n_total" in patterns
        assert "error_rate" in patterns
        assert "mean_error_confidence" in patterns
        assert "mean_correct_confidence" in patterns
        assert patterns["n_errors"] == 2
        assert patterns["n_total"] == 4
        assert patterns["error_rate"] == 0.5

    def test_analyze_error_patterns_with_features(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.2, 0.7, 0.3])
        labels = np.array([1, 1, 0, 0])
        features = np.array([
            [0.8, 0.1],
            [0.2, 0.9],
            [0.3, 0.7],
            [0.7, 0.3],
        ])
        feature_names = ["feat1", "feat2"]

        patterns = analyzer.analyze_error_patterns(probabilities, labels, features, feature_names)

        assert "feature_patterns" in patterns
        assert "feat1" in patterns["feature_patterns"]
        assert "feat2" in patterns["feature_patterns"]
        assert "error_mean" in patterns["feature_patterns"]["feat1"]
        assert "correct_mean" in patterns["feature_patterns"]["feat1"]

    def test_compute_all_metrics(self):
        analyzer = ReliabilityAnalyzer()
        probabilities = np.array([0.9, 0.8, 0.3, 0.2])
        labels = np.array([1, 1, 0, 0])

        all_metrics = analyzer.compute_all_metrics(probabilities, labels)

        assert "calibration" in all_metrics
        assert "reliability_diagram" in all_metrics
        assert "confidence_distribution" in all_metrics
        assert "uncertainty" in all_metrics
        assert "error_analysis" in all_metrics


class TestCrossClassifierConsistency:
    """Tests for CrossClassifierConsistency class."""

    def test_init(self):
        consistency = CrossClassifierConsistency(random_state=42)
        assert consistency.random_state == 42

    def test_get_default_classifiers(self):
        consistency = CrossClassifierConsistency()
        classifiers = consistency.get_default_classifiers()

        assert "logistic_regression" in classifiers
        assert "random_forest" in classifiers
        assert "svm" in classifiers
        assert len(classifiers) == 3

    def test_compute_agreement_metrics(self):
        consistency = CrossClassifierConsistency()
        probabilities = {
            "clf1": np.array([0.9, 0.8, 0.3, 0.2]),
            "clf2": np.array([0.85, 0.75, 0.35, 0.25]),
        }

        metrics = consistency.compute_agreement_metrics(probabilities)

        assert "n_classifiers" in metrics
        assert "pairwise_agreement" in metrics
        assert "mean_pairwise_agreement" in metrics
        assert "unanimous_agreement" in metrics
        assert metrics["n_classifiers"] == 2
        assert "clf1_vs_clf2" in metrics["pairwise_agreement"]
        assert metrics["pairwise_agreement"]["clf1_vs_clf2"] == 1.0

    def test_compute_agreement_metrics_disagreement(self):
        consistency = CrossClassifierConsistency()
        probabilities = {
            "clf1": np.array([0.9, 0.8, 0.3, 0.2]),
            "clf2": np.array([0.2, 0.3, 0.8, 0.9]),
        }

        metrics = consistency.compute_agreement_metrics(probabilities)

        assert metrics["pairwise_agreement"]["clf1_vs_clf2"] == 0.0

    def test_compute_agreement_metrics_single_classifier(self):
        consistency = CrossClassifierConsistency()
        probabilities = {
            "clf1": np.array([0.9, 0.8, 0.3, 0.2]),
        }

        metrics = consistency.compute_agreement_metrics(probabilities)

        assert "error" in metrics


class TestReliabilityBenchmark:
    """Tests for ReliabilityBenchmark class."""

    def test_init(self):
        benchmark = ReliabilityBenchmark(n_bins=10, random_state=42)
        assert benchmark.n_bins == 10
        assert benchmark.random_state == 42

    def test_generate_report_empty(self):
        benchmark = ReliabilityBenchmark()
        report = benchmark.generate_report([])
        assert "PREDICTION RELIABILITY REPORT" in report

    def test_generate_report_with_results(self):
        benchmark = ReliabilityBenchmark()
        results = [
            {
                "dataset": "TestDataset",
                "n_samples": 100,
                "n_features": 7,
                "main_classifier": "logistic_regression",
                "metrics": {
                    "calibration": {
                        "ece": 0.05,
                        "mce": 0.1,
                        "brier_score": 0.15,
                        "log_loss": 0.5,
                        "accuracy": 0.85,
                        "roc_auc": 0.9,
                        "n_samples": 100,
                        "n_coherent": 50,
                        "n_incoherent": 50,
                    },
                    "uncertainty": {
                        "entropy_mean": 0.5,
                        "entropy_std": 0.1,
                        "margin_mean": 0.6,
                        "confidence_mean": 0.8,
                        "n_uncertain": 10,
                        "fraction_uncertain": 0.1,
                    },
                    "error_analysis": {
                        "n_errors": 15,
                        "n_total": 100,
                        "error_rate": 0.15,
                        "false_positives": 8,
                        "false_negatives": 7,
                        "mean_error_confidence": 0.3,
                        "mean_correct_confidence": 0.85,
                    },
                },
                "consistency": {
                    "n_classifiers": 3,
                    "mean_pairwise_agreement": 0.9,
                    "unanimous_agreement": 0.85,
                },
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.txt")
            report = benchmark.generate_report(results, output_path=output_path)

            assert "PREDICTION RELIABILITY REPORT" in report
            assert "TestDataset" in report
            assert "ECE: 0.0500" in report
            assert os.path.exists(output_path)

    def test_generate_report_with_error(self):
        benchmark = ReliabilityBenchmark()
        results = [
            {"dataset": "FailedDataset", "error": "All classifiers failed"}
        ]

        report = benchmark.generate_report(results)

        assert "FailedDataset" in report
        assert "ERROR" in report


class TestWithRealData:
    """Integration tests with real dataset files."""

    def test_reliability_analyzer_real_probabilities(self):
        analyzer = ReliabilityAnalyzer()

        np.random.seed(42)
        probabilities = np.random.beta(2, 2, size=100)
        labels = (probabilities > 0.5).astype(int)

        metrics = analyzer.compute_calibration_metrics(probabilities, labels)

        assert metrics["accuracy"] > 0.5
        assert metrics["roc_auc"] > 0.5
        assert 0 <= metrics["ece"] <= 1
        assert 0 <= metrics["mce"] <= 1
        assert metrics["brier_score"] >= 0

    def test_consistency_analyzer_real_data(self):
        consistency = CrossClassifierConsistency(random_state=42)

        np.random.seed(42)
        X_train = np.random.randn(100, 7)
        y_train = (X_train[:, 0] > 0).astype(int)
        X_test = np.random.randn(50, 7)

        classifiers = consistency.get_default_classifiers()
        probabilities = consistency.train_and_get_probabilities(
            classifiers, X_train, y_train, X_test
        )

        assert len(probabilities) == 3
        assert all(proba.shape == (50,) for proba in probabilities.values())

        agreement = consistency.compute_agreement_metrics(probabilities)
        assert agreement["n_classifiers"] == 3
        assert 0 <= agreement["mean_pairwise_agreement"] <= 1
        assert 0 <= agreement["unanimous_agreement"] <= 1
