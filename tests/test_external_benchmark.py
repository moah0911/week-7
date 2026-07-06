"""Tests for external benchmark evaluation."""

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.external_benchmark_eval import (
    ExternalBenchmarkEvaluator,
    EXTERNAL_DATASETS,
    PRECOMPUTED_DATASETS,
    generate_report,
)


class TestExternalBenchmarkEvaluator:
    def setup_method(self):
        self.evaluator = ExternalBenchmarkEvaluator(
            model_name="all-MiniLM-L6-v2",
            random_state=42,
        )

    def test_dataset_list(self):
        assert len(EXTERNAL_DATASETS) == 5
        assert "BSOarxiv" in EXTERNAL_DATASETS
        assert "DCwiki" in EXTERNAL_DATASETS

    def test_precomputed_datasets(self):
        assert "GCDC" in PRECOMPUTED_DATASETS
        assert PRECOMPUTED_DATASETS["GCDC"]["label_column"] == "binary_label"
        assert len(PRECOMPUTED_DATASETS["GCDC"]["feature_columns"]) == 4

    def test_load_discoeval_dataset(self):
        examples = self.evaluator.load_dataset("DCwiki", split="test")
        assert len(examples) > 0
        assert all(hasattr(ex, "sentences") for ex in examples)
        assert all(hasattr(ex, "label") for ex in examples)

    def test_load_dataset_invalid(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            self.evaluator.load_dataset("NonExistent", split="test")

    def test_extract_features_shape(self):
        examples = self.evaluator.load_dataset("DCwiki", split="test")
        subset = examples[:20]
        X, y, names = self.evaluator.extract_features(subset)
        assert X.shape == (20, 7)
        assert y.shape == (20,)
        assert len(names) == 7
        assert names[0] == "sbert_cosine"
        assert names[-1] == "topic_progression"

    def test_evaluate_single_returns_valid(self):
        X = np.random.randn(100, 7)
        y = np.array([0] * 50 + [1] * 50)
        result = self.evaluator.evaluate_single(X, y, "LR")
        assert "metrics" in result
        assert "auc" in result["metrics"]
        assert "f1" in result["metrics"]
        assert "accuracy" in result["metrics"]
        assert 0 <= result["metrics"]["auc"] <= 1
        assert result["classifier"] == "LR"

    def test_evaluate_single_has_ci(self):
        X = np.random.randn(100, 7)
        y = np.array([0] * 50 + [1] * 50)
        result = self.evaluator.evaluate_single(X, y, "RF")
        assert "confidence_intervals" in result
        ci = result["confidence_intervals"]
        assert ci["auc_ci_lower"] <= ci["auc_ci_upper"]

    def test_evaluate_single_has_folds(self):
        X = np.random.randn(100, 7)
        y = np.array([0] * 50 + [1] * 50)
        result = self.evaluator.evaluate_single(X, y, "LR")
        assert "fold_results" in result
        assert len(result["fold_results"]) == 5

    def test_merge_extra_features_csv(self):
        X = np.random.randn(10, 7)
        names = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as f:
            f.write("extra_a,extra_b\n")
            for i in range(10):
                f.write(f"{i},{i*2}\n")
            csv_path = f.name

        try:
            X_merged, merged_names = self.evaluator.merge_extra_features(
                X, names, csv_path
            )
            assert X_merged.shape == (10, 9)
            assert len(merged_names) == 9
            assert "extra_extra_a" in merged_names
        finally:
            os.unlink(csv_path)

    def test_merge_extra_features_missing_file(self):
        X = np.random.randn(10, 7)
        names = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
        X_merged, merged_names = self.evaluator.merge_extra_features(
            X, names, "/nonexistent/file.csv"
        )
        assert X_merged.shape == X.shape
        assert merged_names == names

    def test_bootstrap_ci(self):
        scores = np.random.rand(100)
        labels = np.array([0] * 50 + [1] * 50)
        ci = self.evaluator._bootstrap_ci(scores, labels, n_bootstrap=200)
        assert ci["auc_ci_lower"] <= ci["auc_ci_mean"] <= ci["auc_ci_upper"]

    def test_single_class_y(self):
        X = np.random.randn(50, 7)
        y = np.ones(50)
        result = self.evaluator.evaluate_single(X, y, "LR")
        assert "error" in result


class TestGenerateReport:
    def test_report_generates_string(self):
        results = {
            "summary": {
                "datasets": {
                    "BSOarxiv": {
                        "n_samples": 4000,
                        "domain": "Academic",
                        "LR": {"auc": 0.85, "f1": 0.83, "accuracy": 0.84},
                        "RF": {"auc": 0.82, "f1": 0.80, "accuracy": 0.81},
                    }
                },
                "overall": {"LR_mean_auc": 0.85, "RF_mean_auc": 0.82},
            },
            "results": {
                "BSOarxiv": {
                    "n_samples": 4000,
                    "n_features": 7,
                    "domain": "Academic",
                    "class_balance": 0.5,
                    "classifiers": {
                        "LR": {
                            "metrics": {"auc": 0.85, "f1": 0.83, "accuracy": 0.84},
                            "confidence_intervals": {
                                "auc_ci_lower": 0.83,
                                "auc_ci_upper": 0.87,
                            },
                        }
                    },
                }
            },
        }
        report = generate_report(results)
        assert isinstance(report, str)
        assert "BSOarxiv" in report
        assert "0.8500" in report

    def test_report_handles_failure(self):
        results = {
            "summary": {"datasets": {"BSOarxiv": {"status": "FAILED"}}},
            "results": {"BSOarxiv": {"error": "test error"}},
        }
        report = generate_report(results)
        assert "FAILED" in report
