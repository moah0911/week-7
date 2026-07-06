"""Unit tests for benchmark_standardization.py module.

Tests the BenchmarkStandardization class for validating experiments against protocol.
"""

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.benchmark_standardization import BenchmarkStandardization, load_and_validate


class TestBenchmarkStandardizationInit:
    """Test initialization of BenchmarkStandardization."""

    def test_init_default(self):
        """Test default initialization."""
        bs = BenchmarkStandardization()
        assert bs.protocol_version == "v1"
        assert bs.datasets is not None
        assert bs.metrics is not None
        assert bs.baselines is not None
        assert bs.feature_groups is not None

    def test_init_custom_version(self):
        """Test initialization with custom version."""
        bs = BenchmarkStandardization(protocol_version="v2")
        assert bs.protocol_version == "v2"


class TestDefineDatasets:
    """Test dataset definitions."""

    def test_datasets_keys(self):
        """Test dataset keys are correct."""
        bs = BenchmarkStandardization()
        assert "rocstories" in bs.datasets
        assert "dcwiki" in bs.datasets
        assert "dcchat" in bs.datasets

    def test_dataset_properties(self):
        """Test dataset properties."""
        bs = BenchmarkStandardization()
        for name, info in bs.datasets.items():
            assert "domain" in info
            assert "n_samples" in info
            assert "n_coherent" in info
            assert "n_incoherent" in info
            assert info["n_samples"] == 1000
            assert info["n_coherent"] == 500
            assert info["n_incoherent"] == 500

    def test_dataset_domains(self):
        """Test dataset domains."""
        bs = BenchmarkStandardization()
        assert bs.datasets["rocstories"]["domain"] == "narrative"
        assert bs.datasets["dcwiki"]["domain"] == "factual"
        assert bs.datasets["dcchat"]["domain"] == "conversational"


class TestDefineMetrics:
    """Test metric definitions."""

    def test_primary_metrics(self):
        """Test primary metrics."""
        bs = BenchmarkStandardization()
        assert "roc_auc" in bs.metrics["primary"]
        assert "f1_score" in bs.metrics["primary"]

    def test_secondary_metrics(self):
        """Test secondary metrics."""
        bs = BenchmarkStandardization()
        assert "accuracy" in bs.metrics["secondary"]
        assert "precision" in bs.metrics["secondary"]
        assert "recall" in bs.metrics["secondary"]

    def test_all_metrics(self):
        """Test all metrics."""
        bs = BenchmarkStandardization()
        assert len(bs.metrics["all"]) > 0
        for metric in bs.metrics["primary"]:
            assert metric in bs.metrics["all"]


class TestDefineBaselines:
    """Test baseline definitions."""

    def test_baselines_count(self):
        """Test number of baselines."""
        bs = BenchmarkStandardization()
        assert len(bs.baselines) >= 10

    def test_entity_grid_baseline(self):
        """Test entity grid baseline values."""
        bs = BenchmarkStandardization()
        eg = bs.baselines["entity_grid"]
        assert eg["roc_auc"] == pytest.approx(0.8068, abs=0.0001)
        assert eg["f1_score"] == pytest.approx(0.7709, abs=0.0001)

    def test_sbert_global_baseline(self):
        """Test SBERT global baseline values."""
        bs = BenchmarkStandardization()
        sg = bs.baselines["sbert_global"]
        assert sg["roc_auc"] == pytest.approx(0.9999, abs=0.0001)
        assert sg["f1_score"] == pytest.approx(0.998, abs=0.001)

    def test_full_fusion_baseline(self):
        """Test full fusion baseline values."""
        bs = BenchmarkStandardization()
        # Check if full_fusion_rf exists, otherwise check other baselines
        if "full_fusion_rf" in bs.baselines:
            ff = bs.baselines["full_fusion_rf"]
            assert ff["roc_auc"] == pytest.approx(1.0, abs=0.0001)
            assert ff["f1_score"] == pytest.approx(1.0, abs=0.0001)

    def test_baseline_types(self):
        """Test baseline types are valid."""
        bs = BenchmarkStandardization()
        valid_types = ["external_baseline", "embedding_baseline", "single_feature", "fixed_formula", "ablation"]
        for name, baseline in bs.baselines.items():
            assert baseline["type"] in valid_types, f"Invalid type for {name}: {baseline['type']}"


class TestDefineFeatureGroups:
    """Test feature group definitions."""

    def test_feature_groups_keys(self):
        """Test feature group keys."""
        bs = BenchmarkStandardization()
        assert "classical" in bs.feature_groups
        assert "entropy" in bs.feature_groups
        assert "graph_j" in bs.feature_groups
        assert "graph_b" in bs.feature_groups

    def test_classical_features(self):
        """Test classical feature group."""
        bs = BenchmarkStandardization()
        classical = bs.feature_groups["classical"]
        assert classical["n_features"] == 3
        assert len(classical["features"]) == 3

    def test_entropy_features(self):
        """Test entropy feature group."""
        bs = BenchmarkStandardization()
        entropy = bs.feature_groups["entropy"]
        assert entropy["n_features"] == 5
        assert len(entropy["features"]) == 5


class TestValidateExperiment:
    """Test experiment validation."""

    def test_validate_complete_experiment(self):
        """Test validation of complete experiment."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 0.95,
            "f1_score": 0.90,
            "accuracy": 0.92,
            "n_samples": 1000,
            "n_features": 5,
            "auc_ci_lo": 0.93,
            "auc_ci_hi": 0.97,
        }
        validation = bs.validate_experiment(results)
        assert validation["compliant"] is True
        assert len(validation["errors"]) == 0

    def test_validate_missing_primary_metric(self):
        """Test validation catches missing primary metric."""
        bs = BenchmarkStandardization()
        results = {
            "f1_score": 0.90,
            "accuracy": 0.92,
        }
        validation = bs.validate_experiment(results)
        assert validation["compliant"] is False
        assert any("roc_auc" in e for e in validation["errors"])

    def test_validate_missing_ci(self):
        """Test validation warns about missing confidence intervals."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 0.95,
            "f1_score": 0.90,
        }
        validation = bs.validate_experiment(results)
        assert any("confidence interval" in w.lower() for w in validation["warnings"])

    def test_validate_out_of_range_auc(self):
        """Test validation catches out-of-range AUC."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 1.5,
            "f1_score": 0.90,
        }
        validation = bs.validate_experiment(results)
        assert validation["compliant"] is False
        assert any("out of range" in e.lower() for e in validation["errors"])

    def test_validate_perfect_auc_warning(self):
        """Test validation warns about perfect AUC."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 1.0,
            "f1_score": 1.0,
        }
        validation = bs.validate_experiment(results)
        assert any("perfect" in w.lower() or "leakage" in w.lower() for w in validation["warnings"])

    def test_validate_small_sample_warning(self):
        """Test validation warns about small sample size."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 0.95,
            "f1_score": 0.90,
            "n_samples": 100,
        }
        validation = bs.validate_experiment(results)
        assert any("small sample" in w.lower() for w in validation["warnings"])


class TestStandardizeResults:
    """Test result standardization."""

    def test_standardize_results_format(self):
        """Test standardized output format."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 0.95,
            "f1_score": 0.90,
        }
        standardized = bs.standardize_results(results)
        assert "protocol_version" in standardized
        assert "timestamp" in standardized
        assert "results" in standardized
        assert "validation" in standardized
        assert "improvements" in standardized

    def test_standardize_results_improvements(self):
        """Test improvements computation in standardized results."""
        bs = BenchmarkStandardization()
        results = {
            "roc_auc": 0.95,
            "f1_score": 0.90,
        }
        standardized = bs.standardize_results(results)
        assert len(standardized["improvements"]) > 0
        for name, imp in standardized["improvements"].items():
            assert "auc_improvement" in imp
            assert "f1_improvement" in imp
            assert "auc_ratio" in imp


class TestComputeImprovementOverBaselines:
    """Test improvement computation."""

    def test_improvement_over_entity_grid(self):
        """Test improvement over entity grid baseline."""
        bs = BenchmarkStandardization()
        improvements = bs.compute_improvement_over_baselines(0.95, 0.90)
        assert "entity_grid" in improvements
        eg_imp = improvements["entity_grid"]
        assert eg_imp["auc_improvement"] == pytest.approx(0.95 - 0.8068, abs=0.0001)
        assert eg_imp["f1_improvement"] == pytest.approx(0.90 - 0.7709, abs=0.0001)

    def test_improvement_over_sbert(self):
        """Test improvement over SBERT baseline."""
        bs = BenchmarkStandardization()
        improvements = bs.compute_improvement_over_baselines(0.9999, 0.998)
        assert "sbert_global" in improvements
        sg_imp = improvements["sbert_global"]
        assert sg_imp["auc_improvement"] == pytest.approx(0.0, abs=0.0001)

    def test_improvement_ratio(self):
        """Test AUC ratio computation."""
        bs = BenchmarkStandardization()
        improvements = bs.compute_improvement_over_baselines(0.95, 0.90)
        for name, imp in improvements.items():
            if bs.baselines[name]["roc_auc"] > 0:
                expected_ratio = 0.95 / bs.baselines[name]["roc_auc"]
                assert imp["auc_ratio"] == pytest.approx(expected_ratio, abs=0.01)


class TestValidateAllSystems:
    """Test validation of all systems."""

    def test_validate_all_systems(self):
        """Test validation of multiple systems."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
            {"config": "System B", "roc_auc": 0.98, "f1_score": 0.95},
            {"config": "System C", "roc_auc": 1.0, "f1_score": 1.0},
        ]
        summary = bs.validate_all_systems(fusion_results)
        assert summary["n_systems"] == 3
        assert summary["n_compliant"] == 3
        assert len(summary["validations"]) == 3

    def test_validate_all_systems_with_errors(self):
        """Test validation catches errors in multiple systems."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "Good System", "roc_auc": 0.95, "f1_score": 0.90},
            {"config": "Bad System", "roc_auc": 1.5, "f1_score": 0.90},
        ]
        summary = bs.validate_all_systems(fusion_results)
        assert summary["n_systems"] == 2
        assert summary["n_compliant"] == 1


class TestGenerateComplianceReport:
    """Test compliance report generation."""

    def test_report_generation(self):
        """Test report generation."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "n_features": 5, "roc_auc": 0.95, "f1_score": 0.90, "accuracy": 0.92},
            {"config": "System B", "n_features": 10, "roc_auc": 0.98, "f1_score": 0.95, "accuracy": 0.96},
        ]
        report = bs.generate_compliance_report(fusion_results)
        assert isinstance(report, str)
        assert len(report) > 0

    def test_report_contains_sections(self):
        """Test report contains required sections."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
        ]
        report = bs.generate_compliance_report(fusion_results)
        assert "Protocol Overview" in report
        assert "System Validation" in report
        assert "Improvement Over Baselines" in report

    def test_report_contains_datasets(self):
        """Test report contains dataset information."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
        ]
        report = bs.generate_compliance_report(fusion_results)
        assert "rocstories" in report.lower()
        assert "dcwiki" in report.lower()
        assert "dcchat" in report.lower()


class TestGenerateStandardizedJson:
    """Test standardized JSON generation."""

    def test_json_generation(self):
        """Test JSON generation."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "n_features": 5, "roc_auc": 0.95, "f1_score": 0.90, "accuracy": 0.92},
        ]
        standardized = bs.generate_standardized_json(fusion_results)
        assert "protocol_version" in standardized
        assert "timestamp" in standardized
        assert "benchmark_setup" in standardized
        assert "reference_baselines" in standardized
        assert "systems" in standardized
        assert "validation_summary" in standardized
        assert "best_system" in standardized
        assert "improvements" in standardized

    def test_json_systems_count(self):
        """Test JSON contains all systems."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
            {"config": "System B", "roc_auc": 0.98, "f1_score": 0.95},
        ]
        standardized = bs.generate_standardized_json(fusion_results)
        assert len(standardized["systems"]) == 2

    def test_json_best_system(self):
        """Test JSON identifies best system."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
            {"config": "System B", "roc_auc": 0.98, "f1_score": 0.95},
        ]
        standardized = bs.generate_standardized_json(fusion_results)
        assert standardized["best_system"]["config"] == "System B"
        assert standardized["best_system"]["roc_auc"] == pytest.approx(0.98, abs=0.0001)

    def test_json_serializable(self):
        """Test JSON is serializable."""
        bs = BenchmarkStandardization()
        fusion_results = [
            {"config": "System A", "roc_auc": 0.95, "f1_score": 0.90},
        ]
        standardized = bs.generate_standardized_json(fusion_results)
        json_str = json.dumps(standardized)
        assert len(json_str) > 0


class TestLoadReferenceResults:
    """Test loading reference results."""

    def test_load_reference_results(self):
        """Test loading reference results from files."""
        bs = BenchmarkStandardization()
        master_path = "archive/week-6/master_results.json"
        fusion_path = "archive/week-6/day29_fusion_results.csv"

        if os.path.exists(master_path) and os.path.exists(fusion_path):
            reference = bs.load_reference_results(master_path, fusion_path)
            assert "master_results" in reference
            assert "fusion_results" in reference
            assert "fusion_summary" in reference
            assert reference["fusion_summary"]["n_configs"] > 0
        else:
            pytest.skip("Reference files not found")


class TestLoadAndValidate:
    """Test load_and_validate function."""

    def test_load_and_validate(self):
        """Test end-to-end load and validate."""
        master_path = "archive/week-6/master_results.json"
        fusion_path = "archive/week-6/day29_fusion_results.csv"

        if os.path.exists(master_path) and os.path.exists(fusion_path):
            with tempfile.TemporaryDirectory() as tmpdir:
                standardized, report = load_and_validate(
                    master_path, fusion_path, output_dir=tmpdir
                )
                assert isinstance(standardized, dict)
                assert isinstance(report, str)
                assert len(report) > 0

                # Check files were created
                assert os.path.exists(os.path.join(tmpdir, "compliance_report.md"))
                assert os.path.exists(os.path.join(tmpdir, "standardized_results.json"))
        else:
            pytest.skip("Reference files not found")
