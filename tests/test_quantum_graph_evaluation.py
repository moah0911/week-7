"""
Tests for Quantum Graph Evaluation Module
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from quantum_graph_evaluation import QuantumGraphEvaluator


class TestQuantumGraphEvaluator:
    """Test cases for QuantumGraphEvaluator."""

    def setup_method(self):
        """Set up test fixtures."""
        self.evaluator = QuantumGraphEvaluator(data_dir=".", results_dir="/tmp/test_qg")

    def test_init(self):
        """Test initialization."""
        assert self.evaluator.random_state == 42
        assert "baseline" in self.evaluator.feature_groups
        assert "quantum_graph" in self.evaluator.feature_groups

    def test_feature_groups_defined(self):
        """Test all feature groups are defined."""
        groups = self.evaluator.feature_groups
        assert len(groups) == 5
        assert "baseline" in groups
        assert "entropy" in groups
        assert "graph_j" in groups
        assert "graph_b" in groups
        assert "quantum_graph" in groups

    def test_baseline_features_count(self):
        """Test baseline group has 3 features."""
        assert len(self.evaluator.feature_groups["baseline"]) == 3

    def test_quantum_features_count(self):
        """Test quantum graph group has 5 features."""
        assert len(self.evaluator.feature_groups["quantum_graph"]) == 5

    def test_entropy_features_count(self):
        """Test entropy group has 5 features."""
        assert len(self.evaluator.feature_groups["entropy"]) == 5

    def test_graph_b_features_count(self):
        """Test graph_b group has 5 features."""
        assert len(self.evaluator.feature_groups["graph_b"]) == 5

    def test_experiments_defined(self):
        """Test all 8 experiments are defined."""
        assert len(self.evaluator.experiments) == 8

    def test_experiment_names(self):
        """Test experiment names are unique."""
        names = [e["name"] for e in self.evaluator.experiments]
        assert len(names) == len(set(names))

    def test_experiment_ids(self):
        """Test experiment IDs are unique."""
        ids = [e["id"] for e in self.evaluator.experiments]
        assert len(ids) == len(set(ids))

    def test_evaluate_feature_set(self):
        """Test feature set evaluation with synthetic data."""
        X, y = make_classification(
            n_samples=200,
            n_features=5,
            n_informative=3,
            random_state=42,
        )
        X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        y_series = pd.Series(y)

        results = self.evaluator.evaluate_feature_set(
            X_df, y_series, list(X_df.columns)
        )

        assert "logistic_regression" in results
        assert "random_forest" in results
        assert "auc_mean" in results["logistic_regression"]
        assert "f1_mean" in results["logistic_regression"]
        assert 0.0 <= results["logistic_regression"]["auc_mean"] <= 1.0
        assert 0.0 <= results["random_forest"]["auc_mean"] <= 1.0

    def test_run_ablation_study(self):
        """Test ablation study runs and returns DataFrame."""
        # This test requires real data; skip if not available
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        ablation_df = self.evaluator.run_ablation_study()

        assert isinstance(ablation_df, pd.DataFrame)
        assert len(ablation_df) == 8
        assert "lr_auc" in ablation_df.columns
        assert "rf_auc" in ablation_df.columns
        assert "lr_gain" in ablation_df.columns
        assert "rf_gain" in ablation_df.columns

    def test_run_ablation_study_experiment_ids(self):
        """Test ablation study returns correct experiment IDs."""
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        ablation_df = self.evaluator.run_ablation_study()
        expected_ids = {
            "baseline_only",
            "entropy_only",
            "graph_b_only",
            "quantum_only",
            "baseline_quantum",
            "entropy_quantum",
            "graph_b_quantum",
            "full",
        }
        actual_ids = set(ablation_df["experiment_id"])
        assert actual_ids == expected_ids

    def test_compute_feature_importance(self):
        """Test feature importance computation."""
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        importance = self.evaluator.compute_feature_importance()

        assert "group_importance" in importance
        assert "feature_importance" in importance
        assert "top_features" in importance
        assert len(importance["top_features"]) == 10
        assert len(importance["group_importance"]) == 5

    def test_group_importance_positive(self):
        """Test group importance values are non-negative."""
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        importance = self.evaluator.compute_feature_importance()
        for group, imp in importance["group_importance"].items():
            assert imp >= 0, f"{group} importance is negative: {imp}"

    def test_run_all(self):
        """Test complete pipeline."""
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        results = self.evaluator.run_all()

        assert "ablation_results" in results
        assert "feature_importance" in results
        assert "summary" in results
        assert len(results["ablation_results"]) == 8

    def test_summary_fields(self):
        """Test summary has required fields."""
        data_path = Path("fused_features.csv")
        if not data_path.exists():
            pytest.skip("fused_features.csv not found")

        results = self.evaluator.run_all()
        summary = results["summary"]

        assert "best_lr_experiment" in summary
        assert "best_lr_auc" in summary
        assert "best_rf_experiment" in summary
        assert "best_rf_auc" in summary
        assert "quantum_only_improvement" in summary
        assert "best_group" in summary
