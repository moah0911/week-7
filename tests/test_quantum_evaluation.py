"""Unit tests for quantum_evaluation.py module.

Tests the QuantumEvaluationFramework class for evaluating quantum-inspired models.
"""

import numpy as np
import pytest
from pathlib import Path
from src.quantum_evaluation import QuantumEvaluationFramework


class TestQuantumEvaluationFrameworkInit:
    """Test initialization."""

    def test_default_init(self):
        """Test default initialization."""
        framework = QuantumEvaluationFramework()
        assert framework.data_dir == Path("archive/week-6")
        assert framework.models == {}
        assert framework.results == {}

    def test_custom_init(self):
        """Test custom initialization."""
        framework = QuantumEvaluationFramework(data_dir="custom_dir")
        assert framework.data_dir == Path("custom_dir")

    def test_supported_models(self):
        """Test supported models list."""
        assert "learned_fusion_10" in QuantumEvaluationFramework.SUPPORTED_MODELS
        assert "rf_fusion_29" in QuantumEvaluationFramework.SUPPORTED_MODELS

    def test_benchmark_datasets(self):
        """Test benchmark datasets list."""
        assert "pipeline_1000" in QuantumEvaluationFramework.BENCHMARK_DATASETS
        assert "gcdc" in QuantumEvaluationFramework.BENCHMARK_DATASETS

    def test_official_numbers(self):
        """Test official numbers structure."""
        assert "learned_fusion_10" in QuantumEvaluationFramework.OFFICIAL_NUMBERS
        assert "rf_fusion_29" in QuantumEvaluationFramework.OFFICIAL_NUMBERS

    def test_baselines(self):
        """Test baselines structure."""
        assert "entity_grid" in QuantumEvaluationFramework.BASELINES
        assert "sbert_classical" in QuantumEvaluationFramework.BASELINES


class TestLoadModel:
    """Test model loading."""

    def test_load_learned_fusion(self):
        """Test loading learned fusion model."""
        framework = QuantumEvaluationFramework()
        try:
            framework.load_model("learned_fusion_10")
            assert "learned_fusion_10" in framework.models
            assert framework.models["learned_fusion_10"]["n_features"] == 10
        except FileNotFoundError:
            pytest.skip("Model files not found")

    def test_load_rf_fusion(self):
        """Test loading RF fusion model."""
        framework = QuantumEvaluationFramework()
        try:
            framework.load_model("rf_fusion_29")
            assert "rf_fusion_29" in framework.models
            assert framework.models["rf_fusion_29"]["n_features"] == 29
        except FileNotFoundError:
            pytest.skip("Model files not found")

    def test_load_unknown_model(self):
        """Test loading unknown model raises error."""
        framework = QuantumEvaluationFramework()
        with pytest.raises(ValueError, match="Unknown model"):
            framework.load_model("unknown_model")


class TestLoadBenchmark:
    """Test benchmark loading."""

    def test_load_pipeline_1000(self):
        """Test loading pipeline benchmark."""
        framework = QuantumEvaluationFramework()
        try:
            X, y, story_ids = framework.load_benchmark("pipeline_1000")
            assert X.shape[0] == 1000
            assert len(y) == 1000
            assert len(story_ids) == 1000
        except FileNotFoundError:
            pytest.skip("Benchmark files not found")

    def test_load_gcdc(self):
        """Test loading GCDC benchmark."""
        framework = QuantumEvaluationFramework()
        try:
            X, y, story_ids = framework.load_benchmark("gcdc")
            assert X.shape[0] > 0
            assert len(y) > 0
        except FileNotFoundError:
            pytest.skip("Benchmark files not found")

    def test_load_unknown_dataset(self):
        """Test loading unknown dataset raises error."""
        framework = QuantumEvaluationFramework()
        with pytest.raises(ValueError, match="Unknown dataset"):
            framework.load_benchmark("unknown_dataset")


class TestEvaluateModel:
    """Test model evaluation."""

    def test_evaluate_learned_fusion(self):
        """Test evaluating learned fusion model."""
        framework = QuantumEvaluationFramework()
        try:
            framework.load_model("learned_fusion_10")
            metrics = framework.evaluate_model("learned_fusion_10", "pipeline_1000")

            assert "auc" in metrics
            assert "f1" in metrics
            assert "accuracy" in metrics
            assert "brier_score" in metrics
            assert metrics["auc"] >= 0.0
            assert metrics["auc"] <= 1.0
        except FileNotFoundError:
            pytest.skip("Model/benchmark files not found")

    def test_evaluate_rf_fusion(self):
        """Test evaluating RF fusion model."""
        framework = QuantumEvaluationFramework()
        try:
            framework.load_model("rf_fusion_29")
            metrics = framework.evaluate_model("rf_fusion_29", "pipeline_1000")

            assert "auc" in metrics
            assert "f1" in metrics
            assert "accuracy" in metrics
        except FileNotFoundError:
            pytest.skip("Model/benchmark files not found")

    def test_evaluate_not_loaded(self):
        """Test evaluating model that's not loaded."""
        framework = QuantumEvaluationFramework()
        with pytest.raises(ValueError, match="not loaded"):
            framework.evaluate_model("learned_fusion_10", "pipeline_1000")


class TestValidateAgainstOfficial:
    """Test validation against official numbers."""

    def test_validation_pass(self):
        """Test validation with matching results."""
        framework = QuantumEvaluationFramework()
        results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                    "f1": 1.0,
                    "accuracy": 0.998,
                }
            }
        }

        validation = framework.validate_against_official(results)
        assert validation["status"] == "PASS"

    def test_validation_fail(self):
        """Test validation with non-matching results."""
        framework = QuantumEvaluationFramework()
        results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 0.5,  # Wrong value
                    "f1": 0.5,
                    "accuracy": 0.5,
                }
            }
        }

        validation = framework.validate_against_official(results)
        assert validation["status"] == "FAIL"

    def test_validation_checks(self):
        """Test validation checks structure."""
        framework = QuantumEvaluationFramework()
        results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                    "f1": 1.0,
                }
            }
        }

        validation = framework.validate_against_official(results)
        assert "checks" in validation
        assert len(validation["checks"]) > 0

        for check in validation["checks"]:
            assert "model" in check
            assert "dataset" in check
            assert "metric" in check
            assert "expected" in check
            assert "actual" in check
            assert "passed" in check


class TestCompareWithBaselines:
    """Test baseline comparison."""

    def test_comparison_structure(self):
        """Test comparison structure."""
        framework = QuantumEvaluationFramework()
        results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                }
            }
        }

        comparisons = framework.compare_with_baselines(results)
        assert len(comparisons) > 0

        for key, comp in comparisons.items():
            assert "model" in comp
            assert "dataset" in comp
            assert "entity_grid" in comp
            assert "sbert_classical" in comp

    def test_improvement_computation(self):
        """Test improvement computation."""
        framework = QuantumEvaluationFramework()
        results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                }
            }
        }

        comparisons = framework.compare_with_baselines(results)
        key = "learned_fusion_10_pipeline_1000"

        entity_grid = comparisons[key]["entity_grid"]
        assert entity_grid["improvement"] > 0  # Should improve over entity grid
        assert entity_grid["ratio"] > 1.0


class TestGenerateReport:
    """Test report generation."""

    def test_report_generation(self):
        """Test report generation."""
        framework = QuantumEvaluationFramework()
        framework.results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                    "f1": 1.0,
                    "accuracy": 0.998,
                    "brier_score": 0.0025,
                    "n_samples": 1000,
                }
            }
        }

        report = framework.generate_report()
        assert isinstance(report, str)
        assert "QUANTUM MODEL EVALUATION REPORT" in report
        assert "learned_fusion_10" in report
        assert "pipeline_1000" in report

    def test_report_contains_validation(self):
        """Test report contains validation section."""
        framework = QuantumEvaluationFramework()
        framework.results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                    "f1": 1.0,
                    "accuracy": 0.998,
                    "n_samples": 1000,
                }
            }
        }

        report = framework.generate_report()
        assert "VALIDATION" in report


class TestGenerateJsonResults:
    """Test JSON results generation."""

    def test_json_structure(self):
        """Test JSON results structure."""
        framework = QuantumEvaluationFramework()
        framework.results = {
            "learned_fusion_10": {
                "pipeline_1000": {
                    "auc": 1.0,
                    "f1": 1.0,
                    "accuracy": 0.998,
                }
            }
        }

        json_results = framework.generate_json_results()
        assert "models" in json_results
        assert "results" in json_results
        assert "validation" in json_results
        assert "comparisons" in json_results
        assert "baselines" in json_results
        assert "official_numbers" in json_results
