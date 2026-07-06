"""
Tests for Architecture Validation Module — Day 50
"""
import os
import sys
import json
import tempfile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.architecture_validation import ArchitectureValidator, MODULE_DEFINITIONS


@pytest.fixture
def sample_unified_csv(tmp_path):
    """Create a minimal unified CSV for testing."""
    n_samples = 100
    np.random.seed(42)
    labels = np.random.randint(0, 2, n_samples)
    data = {"story_id": [f"s{i}" for i in range(n_samples)], "label": labels}
    for module_def in MODULE_DEFINITIONS.values():
        for col in module_def["expected_columns"]:
            data[col] = np.random.randn(n_samples) + labels * 0.5
    df = pd.DataFrame(data)
    csv_path = tmp_path / "test_unified.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def validator(sample_unified_csv, tmp_path):
    return ArchitectureValidator(
        unified_csv=str(sample_unified_csv),
        results_dir=str(tmp_path / "results"),
    )


class TestArchitectureValidator:
    def test_init(self, validator):
        assert validator.results_dir.exists()
        assert validator.unified_csv.exists()

    def test_load_unified_features(self, validator):
        df = validator.load_unified_features()
        assert df.shape[0] == 100
        assert "label" in df.columns
        assert "story_id" in df.columns

    def test_validate_feature_synchronization_all_present(self, validator):
        df = validator.load_unified_features()
        report = validator.validate_feature_synchronization(df)
        assert report["summary"]["modules_with_missing"] == []

    def test_validate_feature_synchronization_missing(self, tmp_path):
        data = {"story_id": [f"s{i}" for i in range(10)], "label": [0, 1] * 5}
        csv_path = tmp_path / "minimal.csv"
        pd.DataFrame(data).to_csv(csv_path, index=False)
        v = ArchitectureValidator(unified_csv=str(csv_path), results_dir=str(tmp_path))
        df = v.load_unified_features()
        report = v.validate_feature_synchronization(df)
        assert len(report["summary"]["modules_with_missing"]) > 0

    def test_validate_interface_consistency(self, validator):
        df = validator.load_unified_features()
        report = validator.validate_interface_consistency(df)
        assert report["summary"]["total_columns"] > 0
        assert report["summary"]["numeric_columns"] > 0

    def test_validate_inference_pipeline(self, validator):
        df = validator.load_unified_features()
        report = validator.validate_inference_pipeline(df)
        assert report["model_performance"]["mean_auc"] > 0.5
        assert report["pipeline_trace"]["pipeline_status"] == "COMPLETE"

    def test_validate_runtime_stability(self, validator):
        df = validator.load_unified_features()
        report = validator.validate_runtime_stability(df)
        assert report["benchmarks"]["stability"] in ("STABLE", "UNSTABLE")
        assert report["benchmarks"]["fit_predict_full_data"]["mean_seconds"] > 0

    def test_validate_module_compatibility(self, validator):
        df = validator.load_unified_features()
        report = validator.validate_module_compatibility(df)
        assert report["matrix"]["modules_compared"] > 0

    def test_run_full_validation(self, validator):
        results = validator.run_full_validation()
        assert results["metadata"]["total_checks"] > 0
        assert results["metadata"]["passed_checks"] > 0
        assert results["metadata"]["modules_validated"] > 0

    def test_generate_checklist(self, validator):
        df = validator.load_unified_features()
        checklist = validator._generate_checklist(df)
        assert "feature_files" in checklist
        assert "modules" in checklist
        assert "data_quality" in checklist

    def test_generate_markdown_report(self, validator):
        validator.run_full_validation()
        report = validator._generate_markdown_report()
        assert "Architecture Validation Report" in report
        assert "Module Feature Synchronization" in report


class TestModuleDefinitions:
    def test_all_modules_have_expected_columns(self):
        for module_name, module_def in MODULE_DEFINITIONS.items():
            assert "expected_columns" in module_def
            assert "description" in module_def
            assert len(module_def["expected_columns"]) > 0

    def test_no_duplicate_columns_across_modules(self):
        all_cols = []
        for module_def in MODULE_DEFINITIONS.values():
            all_cols.extend(module_def["expected_columns"])
        assert len(all_cols) == len(set(all_cols)), "Duplicate columns across modules"
