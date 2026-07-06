"""
Unit tests for Unified Feature Comparison module.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.unified_feature_comparison import (
    UnifiedFeatureComparison,
    FeatureContributionAnalyzer,
    FeatureSetBenchmark,
    UnifiedComparisonPipeline,
)


class TestUnifiedFeatureComparison:
    """Tests for UnifiedFeatureComparison class."""

    def test_init(self):
        features = {
            "baseline": pd.DataFrame({"feat_a": [1, 2, 3], "feat_b": [4, 5, 6]}),
            "graph": pd.DataFrame({"feat_c": [7, 8, 9]}),
        }
        labels = pd.Series([0, 1, 0])
        comparison = UnifiedFeatureComparison(features, labels)
        assert len(comparison.feature_sets) == 2
        assert len(comparison.labels) == 3

    def test_init_with_numpy(self):
        features = {
            "set1": np.array([[1, 2], [3, 4], [5, 6]]),
            "set2": np.array([[7, 8], [9, 10], [11, 12]]),
        }
        labels = np.array([0, 1, 0])
        comparison = UnifiedFeatureComparison(features, labels)
        assert len(comparison.feature_sets) == 2

    def test_validate_feature_sets_mismatched(self):
        features = {
            "set1": pd.DataFrame({"a": [1, 2, 3]}),
            "set2": pd.DataFrame({"b": [1, 2]}),
        }
        labels = pd.Series([0, 1, 0])
        with pytest.raises(ValueError, match="has 2 examples, expected 3"):
            UnifiedFeatureComparison(features, labels)

    def test_get_feature_set_summary(self):
        features = {
            "baseline": pd.DataFrame({"feat_a": [1.0, 2.0, 3.0], "feat_b": [4.0, 5.0, 6.0]}),
            "graph": pd.DataFrame({"feat_c": [7.0, 8.0, 9.0]}),
        }
        labels = pd.Series([0, 1, 0])
        comparison = UnifiedFeatureComparison(features, labels)
        summary = comparison.get_feature_set_summary()
        assert len(summary) == 2
        assert "feature_set" in summary.columns
        assert "n_features" in summary.columns

    def test_compute_feature_correlations(self):
        features = {
            "baseline": pd.DataFrame({"feat_a": [1.0, 2.0, 3.0, 4.0, 5.0],
                                       "feat_b": [5.0, 4.0, 3.0, 2.0, 1.0]}),
            "graph": pd.DataFrame({"feat_c": [1.0, 2.0, 3.0, 4.0, 5.0]}),
        }
        labels = pd.Series([0, 1, 0, 1, 0])
        comparison = UnifiedFeatureComparison(features, labels)
        correlations = comparison.compute_feature_correlations()
        assert len(correlations) == 2
        assert correlations["baseline"].shape == (2, 2)

    def test_compute_feature_overlap(self):
        features = {
            "set1": pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
            "set2": pd.DataFrame({"b": [5, 6], "c": [7, 8]}),
        }
        labels = pd.Series([0, 1])
        comparison = UnifiedFeatureComparison(features, labels)
        overlap = comparison.compute_feature_overlap()
        assert len(overlap) == 1
        assert overlap["n_common_features"].values[0] == 1


class TestFeatureContributionAnalyzer:
    """Tests for FeatureContributionAnalyzer class."""

    def test_init(self):
        features = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        labels = pd.Series([0, 1, 0])
        analyzer = FeatureContributionAnalyzer(features, labels)
        assert len(analyzer.feature_groups) == 1

    def test_init_with_groups(self):
        features = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        labels = pd.Series([0, 1, 0])
        groups = {"group1": ["a"], "group2": ["b"]}
        analyzer = FeatureContributionAnalyzer(features, labels, groups)
        assert len(analyzer.feature_groups) == 2

    def test_analyze_group_contributions(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = (X[:, 0] > 0).astype(int)
        features = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        labels = pd.Series(y)
        groups = {"g1": ["a", "b"], "g2": ["c", "d"]}
        analyzer = FeatureContributionAnalyzer(features, labels, groups)
        results = analyzer.analyze_group_contributions()
        assert "g1" in results
        assert "g2" in results
        assert "mean_auc" in results["g1"]

    def test_compute_feature_importance_ranking(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        features = pd.DataFrame(X, columns=["a", "b", "c"])
        labels = pd.Series(y)
        analyzer = FeatureContributionAnalyzer(features, labels)
        ranking = analyzer.compute_feature_importance_ranking()
        assert len(ranking) == 3
        assert "feature" in ranking.columns
        assert "importance" in ranking.columns
        assert "rank" in ranking.columns

    def test_analyze_feature_redundancy(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        X[:, 2] = X[:, 0] + np.random.randn(100) * 0.01
        features = pd.DataFrame(X, columns=["a", "b", "c"])
        labels = pd.Series(np.random.randint(0, 2, 100))
        analyzer = FeatureContributionAnalyzer(features, labels)
        redundancy = analyzer.analyze_feature_redundancy()
        assert "n_high_corr_pairs" in redundancy
        assert "mean_abs_correlation" in redundancy


class TestFeatureSetBenchmark:
    """Tests for FeatureSetBenchmark class."""

    def test_init(self):
        features = {
            "set1": pd.DataFrame({"a": [1, 2, 3]}),
            "set2": pd.DataFrame({"b": [4, 5, 6]}),
        }
        labels = pd.Series([0, 1, 0])
        benchmark = FeatureSetBenchmark(features, labels)
        assert len(benchmark.feature_sets) == 2

    def test_benchmark_all_feature_sets(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        features = {
            "set1": pd.DataFrame(X[:, :2], columns=["a", "b"]),
            "set2": pd.DataFrame(X[:, 2:], columns=["c"]),
        }
        labels = pd.Series(y)
        benchmark = FeatureSetBenchmark(features, labels)
        results = benchmark.benchmark_all_feature_sets()
        assert len(results) == 2
        assert "mean_auc" in results.columns

    def test_compare_feature_sets(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        features = {
            "baseline": pd.DataFrame(X[:, :2], columns=["a", "b"]),
            "graph": pd.DataFrame(X[:, 2:], columns=["c"]),
        }
        labels = pd.Series(y)
        benchmark = FeatureSetBenchmark(features, labels)
        comparison = benchmark.compare_feature_sets("baseline", ["graph"])
        assert len(comparison) == 1
        assert "auc_difference" in comparison.columns

    def test_compare_feature_sets_missing_baseline(self):
        features = {"set1": pd.DataFrame({"a": [1, 2]})}
        labels = pd.Series([0, 1])
        benchmark = FeatureSetBenchmark(features, labels)
        with pytest.raises(ValueError, match="not found"):
            benchmark.compare_feature_sets("nonexistent", ["set1"])

    def test_analyze_feature_set_synergy(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = (X[:, 0] > 0).astype(int)
        features = {
            "set1": pd.DataFrame(X[:, :2], columns=["a", "b"]),
            "set2": pd.DataFrame(X[:, 2:], columns=["c", "d"]),
        }
        labels = pd.Series(y)
        benchmark = FeatureSetBenchmark(features, labels)
        synergy = benchmark.analyze_feature_set_synergy()
        assert "set1+set2" in synergy
        assert "synergy" in synergy["set1+set2"]


class TestUnifiedComparisonPipeline:
    """Tests for UnifiedComparisonPipeline class."""

    def test_init(self):
        features = {"set1": pd.DataFrame({"a": [1, 2]})}
        labels = pd.Series([0, 1])
        pipeline = UnifiedComparisonPipeline(features, labels)
        assert len(pipeline.feature_sets) == 1

    def test_run_full_comparison(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = (X[:, 0] > 0).astype(int)
        features = {
            "baseline": pd.DataFrame(X[:, :2], columns=["a", "b"]),
            "graph": pd.DataFrame(X[:, 2:], columns=["c", "d"]),
        }
        labels = pd.Series(y)
        pipeline = UnifiedComparisonPipeline(features, labels)
        results = pipeline.run_full_comparison()
        assert "benchmark_results" in results
        assert "synergy_results" in results
        assert "contribution_analyses" in results
        assert "correlation_summaries" in results

    def test_generate_report(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = (X[:, 0] > 0).astype(int)
        features = {
            "baseline": pd.DataFrame(X[:, :2], columns=["a", "b"]),
            "graph": pd.DataFrame(X[:, 2:], columns=["c", "d"]),
        }
        labels = pd.Series(y)
        pipeline = UnifiedComparisonPipeline(features, labels)
        results = pipeline.run_full_comparison()
        report = pipeline.generate_report(results)
        assert "UNIFIED FEATURE COMPARISON REPORT" in report
        assert "BENCHMARK RESULTS" in report
        assert "SYNERGY ANALYSIS" in report


class TestWithRealData:
    """Integration tests using actual CSV files."""

    def test_load_real_files(self):
        csv_files = ["pipeline_scores_with_entropy.csv", "bhaskar_graph_features_v2.csv"]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 2:
            pytest.skip("Not enough CSV files for integration test")

        df_pipeline = pd.read_csv("pipeline_scores_with_entropy.csv")
        df_graph = pd.read_csv("bhaskar_graph_features_v2.csv")

        common_ids = set(df_pipeline["story_id"]) & set(df_graph["story_id"])
        if len(common_ids) < 10:
            pytest.skip("Not enough common story_ids")

        merged = pd.merge(
            df_pipeline[df_pipeline["story_id"].isin(common_ids)],
            df_graph[df_graph["story_id"].isin(common_ids)],
            on="story_id",
        )
        assert len(merged) > 0

    def test_full_pipeline_integration(self):
        csv_files = ["pipeline_scores_with_entropy.csv", "bhaskar_graph_features_v2.csv"]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 2:
            pytest.skip("Not enough CSV files for integration test")

        df_pipeline = pd.read_csv("pipeline_scores_with_entropy.csv")
        df_graph = pd.read_csv("bhaskar_graph_features_v2.csv")

        common_ids = set(df_pipeline["story_id"]) & set(df_graph["story_id"])
        if len(common_ids) < 10:
            pytest.skip("Not enough common story_ids")

        merged = pd.merge(
            df_pipeline[df_pipeline["story_id"].isin(common_ids)],
            df_graph[df_graph["story_id"].isin(common_ids)],
            on="story_id",
        )

        if "label_x" in merged.columns:
            merged["label"] = merged["label_x"]

        baseline_features = ["coherence_score", "neighbor_score", "von_neumann_entropy", "interaction_entropy"]
        graph_features = [
            "graph_coherence_score", "spectral_entropy", "fiedler_value",
            "contradiction_score", "topic_velocity", "graph_density",
            "pagerank_max", "communities", "avg_shortest_path", "modularity", "fragmentation"
        ]

        valid_baseline = [f for f in baseline_features if f in merged.columns]
        valid_graph = [f for f in graph_features if f in merged.columns]

        if len(valid_baseline) < 2 or len(valid_graph) < 2:
            pytest.skip("Not enough valid features")

        feature_sets = {
            "Baseline": merged[valid_baseline],
            "Graph": merged[valid_graph],
        }
        labels = merged["label"]

        pipeline = UnifiedComparisonPipeline(feature_sets, labels)
        results = pipeline.run_full_comparison()
        report = pipeline.generate_report(results)

        assert "UNIFIED FEATURE COMPARISON REPORT" in report
        assert len(results["benchmark_results"]) == 2
