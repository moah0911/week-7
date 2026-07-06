"""
Unit tests for Feature Benchmark module.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_benchmark import (
    FeatureBenchmarkLoader,
    SingleFeatureAnalyzer,
    FeatureSetComparator,
    AblationAnalyzer,
    FeatureRanker,
    FeatureBenchmark,
)


class TestFeatureBenchmarkLoader:
    """Tests for FeatureBenchmarkLoader class."""

    def test_init(self):
        loader = FeatureBenchmarkLoader()
        assert hasattr(loader, "feature_sets")
        assert "Baseline" in loader.feature_sets
        assert "Graph-Advanced" in loader.feature_sets
        assert "Graph-Structural" in loader.feature_sets

    def test_get_feature_sets(self):
        loader = FeatureBenchmarkLoader()
        sets = loader.get_feature_sets()
        assert isinstance(sets, dict)
        assert len(sets) == 3
        assert len(sets["Baseline"]) == 4
        assert len(sets["Graph-Advanced"]) == 7
        assert len(sets["Graph-Structural"]) == 3

    def test_get_all_graph_features(self):
        loader = FeatureBenchmarkLoader()
        features = loader.get_all_graph_features()
        assert len(features) == 10
        assert "graph_coherence_score" in features
        assert "graph_density" in features

    def test_prepare_features(self):
        loader = FeatureBenchmarkLoader()
        df = pd.DataFrame({
            "story_id": ["s1", "s2", "s3"],
            "label": [1, 0, 1],
            "feat_a": [1.0, 2.0, 3.0],
            "feat_b": [0.1, 0.2, 0.3],
        })
        X, y, features = loader.prepare_features(df, ["feat_a", "feat_b"])
        assert X.shape == (3, 2)
        assert len(y) == 3
        assert len(features) == 2

    def test_prepare_features_with_nan(self):
        loader = FeatureBenchmarkLoader()
        df = pd.DataFrame({
            "label": [1, 0, 1],
            "feat_a": [1.0, np.nan, 3.0],
        })
        X, y, features = loader.prepare_features(df, ["feat_a"])
        assert not np.isnan(X).any()


class TestSingleFeatureAnalyzer:
    """Tests for SingleFeatureAnalyzer class."""

    def test_init(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        assert analyzer.random_state == 42

    def test_compute_roc_auc(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100)
        y = (X > 0).astype(int)
        auc = analyzer.compute_roc_auc(X, y)
        assert 0.5 < auc <= 1.0

    def test_compute_cohens_d(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        X = np.array([1, 2, 3, 4, 5, 10, 11, 12, 13, 14], dtype=float)
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        d = analyzer.compute_cohens_d(X, y)
        assert d > 0

    def test_compute_spearman_r(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        X = np.array([1, 2, 3, 4, 5], dtype=float)
        y = np.array([1, 0, 1, 0, 1])
        r = analyzer.compute_spearman_r(X, y)
        assert -1 <= r <= 1

    def test_analyze_feature(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100)
        y = (X > 0).astype(int)
        result = analyzer.analyze_feature(X, y, "test")
        assert "roc_auc" in result
        assert "cohens_d" in result
        assert "spearman_r" in result
        assert result["feature_name"] == "test"

    def test_analyze_all_features(self):
        analyzer = SingleFeatureAnalyzer(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        results = analyzer.analyze_all_features(X, y, ["a", "b", "c"])
        assert len(results) == 3
        assert results[0]["feature_name"] == "a"


class TestFeatureSetComparator:
    """Tests for FeatureSetComparator class."""

    def test_init(self):
        comparator = FeatureSetComparator(random_state=42)
        assert comparator.random_state == 42

    def test_evaluate_feature_set(self):
        comparator = FeatureSetComparator(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        result = comparator.evaluate_feature_set(X, y, ["a", "b", "c"])
        assert "roc_auc" in result
        assert "f1_score" in result
        assert "feature_importance" in result
        assert result["n_features"] == 3


class TestAblationAnalyzer:
    """Tests for AblationAnalyzer class."""

    def test_init(self):
        analyzer = AblationAnalyzer(random_state=42)
        assert analyzer.random_state == 42

    def test_run_ablation(self):
        analyzer = AblationAnalyzer(random_state=42)
        np.random.seed(42)
        df = pd.DataFrame({
            "label": (np.random.randn(100) > 0).astype(int),
            "baseline_1": np.random.randn(100),
            "baseline_2": np.random.randn(100),
            "group1_a": np.random.randn(100),
            "group1_b": np.random.randn(100),
        })
        y = df["label"].values
        results = analyzer.run_ablation(
            df,
            ["baseline_1", "baseline_2"],
            {"Group1": ["group1_a", "group1_b"]},
            y,
        )
        assert len(results) == 3
        assert results[0]["configuration"] == "Baseline"
        assert results[1]["configuration"] == "Baseline + Group1"
        assert results[2]["configuration"] == "Baseline + All Graph"


class TestFeatureRanker:
    """Tests for FeatureRanker class."""

    def test_init(self):
        ranker = FeatureRanker()
        assert hasattr(ranker, "rank_by_roc_auc")

    def test_rank_by_roc_auc(self):
        ranker = FeatureRanker()
        results = [
            {"feature_name": "a", "roc_auc": 0.7, "cohens_d": 0.5, "spearman_r": 0.3},
            {"feature_name": "b", "roc_auc": 0.9, "cohens_d": 0.8, "spearman_r": 0.6},
            {"feature_name": "c", "roc_auc": 0.8, "cohens_d": 0.6, "spearman_r": 0.4},
        ]
        ranked = ranker.rank_by_roc_auc(results)
        assert ranked[0]["feature_name"] == "b"
        assert ranked[0]["roc_auc"] == 0.9
        assert ranked[0]["rank"] == 1


class TestFeatureBenchmark:
    """Tests for FeatureBenchmark class."""

    def test_init(self):
        benchmark = FeatureBenchmark(random_state=42)
        assert benchmark.random_state == 42
        assert hasattr(benchmark, "loader")
        assert hasattr(benchmark, "analyzer")
        assert hasattr(benchmark, "set_comparator")
        assert hasattr(benchmark, "ablation_analyzer")
        assert hasattr(benchmark, "ranker")

    def test_generate_report(self):
        benchmark = FeatureBenchmark(random_state=42)
        results = {
            "metadata": {
                "n_samples": 100,
                "n_coherent": 50,
                "n_incoherent": 50,
                "n_graph_features": 10,
            },
            "individual_analysis": [],
            "set_comparison": {},
            "ablation_study": [],
            "auc_ranking": [],
            "cohens_d_ranking": [],
            "spearman_ranking": [],
        }
        report = benchmark.generate_report(results)
        assert "FEATURE BENCHMARK RESULTS" in report
        assert "Total samples: 100" in report


class TestWithRealData:
    """Integration tests using actual CSV files."""

    def test_load_real_files(self):
        csv_files = [
            "pipeline_scores_with_entropy.csv",
            "bhaskar_graph_features.csv",
            "graph_scores.csv",
        ]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 3:
            pytest.skip("Not all CSV files available")

        loader = FeatureBenchmarkLoader()
        merged = loader.load_all_features()
        assert len(merged) > 0
        assert "story_id" in merged.columns
        assert "label" in merged.columns

    def test_full_benchmark_integration(self):
        csv_files = [
            "pipeline_scores_with_entropy.csv",
            "bhaskar_graph_features.csv",
            "graph_scores.csv",
        ]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 3:
            pytest.skip("Not all CSV files available")

        benchmark = FeatureBenchmark(random_state=42)
        results = benchmark.run_full_benchmark()
        assert "metadata" in results
        assert "individual_analysis" in results
        assert "set_comparison" in results
        assert "ablation_study" in results
        assert results["metadata"]["n_samples"] > 0
        assert len(results["individual_analysis"]) == 10
