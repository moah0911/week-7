"""
Unit tests for Graph Feature Benchmark module.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph_feature_benchmark import (
    GraphFeatureLoader,
    SingleFeatureEvaluator,
    FeatureCorrelationAnalyzer,
    FeatureImportanceRanker,
    GraphFeatureBenchmark,
)


class TestGraphFeatureLoader:
    """Tests for GraphFeatureLoader class."""

    def test_init(self):
        loader = GraphFeatureLoader()
        assert hasattr(loader, "feature_categories")
        assert "density" in loader.feature_categories
        assert "centrality" in loader.feature_categories
        assert "pagerank" in loader.feature_categories
        assert "modularity" in loader.feature_categories
        assert "fragmentation" in loader.feature_categories
        assert "community" in loader.feature_categories

    def test_get_feature_categories(self):
        loader = GraphFeatureLoader()
        categories = loader.get_feature_categories()
        assert isinstance(categories, dict)
        assert len(categories) == 6

    def test_validate_feature_matrix(self):
        loader = GraphFeatureLoader()
        df = pd.DataFrame({
            "feature_a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "feature_b": [0.1, 0.2, 0.3, 0.4, 0.5],
            "story_id": ["s1", "s2", "s3", "s4", "s5"],
        })
        X, features = loader.validate_feature_matrix(df, ["feature_a", "feature_b"])
        assert X.shape == (5, 2)
        assert len(features) == 2
        assert "feature_a" in features
        assert "feature_b" in features

    def test_validate_feature_matrix_with_nan(self):
        loader = GraphFeatureLoader()
        df = pd.DataFrame({
            "feature_a": [1.0, np.nan, 3.0, 4.0, 5.0],
            "feature_b": [0.1, 0.2, 0.3, 0.4, 0.5],
        })
        X, features = loader.validate_feature_matrix(df, ["feature_a", "feature_b"])
        assert not np.isnan(X).any()

    def test_merge_features(self):
        loader = GraphFeatureLoader()
        df1 = pd.DataFrame({"story_id": ["s1", "s2"], "feat_a": [1, 2]})
        df2 = pd.DataFrame({"story_id": ["s1", "s2"], "feat_b": [3, 4]})
        merged = loader.merge_features([df1, df2])
        assert "feat_a" in merged.columns
        assert "feat_b" in merged.columns
        assert len(merged) == 2


class TestSingleFeatureEvaluator:
    """Tests for SingleFeatureEvaluator class."""

    def test_init(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        assert evaluator.random_state == 42

    def test_evaluate_feature(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100)
        y = (X > 0).astype(int)
        result = evaluator.evaluate_feature(X, y, "test_feature")
        assert "roc_auc" in result
        assert "f1_score" in result
        assert "accuracy" in result
        assert "cohens_d" in result
        assert "pearson" in result
        assert "spearman" in result
        assert "kendall" in result
        assert result["roc_auc"] > 0.5
        assert isinstance(result["cohens_d"], float)

    def test_evaluate_all_features(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        feature_names = ["feat_a", "feat_b", "feat_c"]
        results = evaluator.evaluate_all_features(X, y, feature_names)
        assert len(results) == 3
        assert "feat_a" in results
        assert "feat_b" in results
        assert "feat_c" in results

    def test_compute_correlation_with_labels(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = (X[:, 0] > 0).astype(int)
        feature_names = ["feat_a", "feat_b"]
        correlations = evaluator.compute_correlation_with_labels(X, y, feature_names)
        assert len(correlations) == 2
        assert "feat_a" in correlations
        assert "feat_b" in correlations

    def test_compute_cohens_d(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        np.random.seed(42)
        X = np.concatenate([np.random.randn(50) + 2, np.random.randn(50)])
        y = np.concatenate([np.ones(50, dtype=int), np.zeros(50, dtype=int)])
        d = evaluator.compute_cohens_d(X, y)
        assert isinstance(d, float)
        assert abs(d) > 1.0

    def test_compute_cohens_d_identical(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        X = np.ones(100)
        y = np.concatenate([np.ones(50, dtype=int), np.zeros(50, dtype=int)])
        d = evaluator.compute_cohens_d(X, y)
        assert d == 0.0

    def test_evaluate_feature_single_class(self):
        evaluator = SingleFeatureEvaluator(random_state=42)
        X = np.ones(100)
        y = np.ones(100, dtype=int)
        result = evaluator.evaluate_feature(X, y, "constant")
        assert "error" in result


class TestFeatureCorrelationAnalyzer:
    """Tests for FeatureCorrelationAnalyzer class."""

    def test_init(self):
        analyzer = FeatureCorrelationAnalyzer()
        assert hasattr(analyzer, "compute_correlation_matrix")

    def test_compute_correlation_matrix(self):
        analyzer = FeatureCorrelationAnalyzer()
        np.random.seed(42)
        X = np.random.randn(100, 3)
        feature_names = ["a", "b", "c"]
        corr_matrix = analyzer.compute_correlation_matrix(X, feature_names)
        assert corr_matrix.shape == (3, 3)
        assert list(corr_matrix.columns) == ["a", "b", "c"]

    def test_identify_redundant_features(self):
        analyzer = FeatureCorrelationAnalyzer()
        np.random.seed(42)
        X = np.random.randn(100, 3)
        X[:, 2] = X[:, 0] + np.random.randn(100) * 0.01
        feature_names = ["a", "b", "c"]
        corr_matrix = analyzer.compute_correlation_matrix(X, feature_names)
        redundant = analyzer.identify_redundant_features(corr_matrix, threshold=0.9)
        assert len(redundant) >= 1
        assert any(("a" in pair or "c" in pair) for pair in redundant)

    def test_compute_feature_variance(self):
        analyzer = FeatureCorrelationAnalyzer()
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=float)
        feature_names = ["low_var", "high_var"]
        variances = analyzer.compute_feature_variance(X, feature_names)
        assert "low_var" in variances
        assert "high_var" in variances

    def test_get_low_variance_features(self):
        analyzer = FeatureCorrelationAnalyzer()
        variances = {"a": 1e-8, "b": 1.0, "c": 1e-10}
        low_var = analyzer.get_low_variance_features(variances, threshold=1e-6)
        assert "a" in low_var
        assert "c" in low_var
        assert "b" not in low_var


class TestFeatureImportanceRanker:
    """Tests for FeatureImportanceRanker class."""

    def test_init(self):
        ranker = FeatureImportanceRanker()
        assert hasattr(ranker, "rank_by_auc")

    def test_rank_by_auc(self):
        ranker = FeatureImportanceRanker()
        evaluation_results = {
            "feat_a": {"roc_auc": 0.9},
            "feat_b": {"roc_auc": 0.7},
            "feat_c": {"roc_auc": 0.8},
        }
        ranking = ranker.rank_by_auc(evaluation_results)
        assert len(ranking) == 3
        assert ranking[0][0] == "feat_a"
        assert ranking[0][1] == 0.9

    def test_rank_by_correlation(self):
        ranker = FeatureImportanceRanker()
        correlation_results = {
            "feat_a": {"spearman": 0.8},
            "feat_b": {"spearman": 0.3},
            "feat_c": {"spearman": 0.6},
        }
        ranking = ranker.rank_by_correlation(correlation_results, method="spearman")
        assert len(ranking) == 3
        assert ranking[0][0] == "feat_a"

    def test_generate_final_ranking(self):
        ranker = FeatureImportanceRanker()
        auc_ranking = [("a", 0.9), ("b", 0.7), ("c", 0.8)]
        corr_ranking = [("a", 0.8), ("c", 0.6), ("b", 0.3)]
        final = ranker.generate_final_ranking(auc_ranking, corr_ranking)
        assert len(final) == 3
        assert final[0]["feature_name"] == "a"


class TestGraphFeatureBenchmark:
    """Tests for GraphFeatureBenchmark class."""

    def test_init(self):
        benchmark = GraphFeatureBenchmark(random_state=42)
        assert benchmark.random_state == 42
        assert hasattr(benchmark, "loader")
        assert hasattr(benchmark, "evaluator")
        assert hasattr(benchmark, "correlation_analyzer")
        assert hasattr(benchmark, "ranker")

    def test_run_single_feature_benchmark(self):
        benchmark = GraphFeatureBenchmark(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        feature_names = ["feat_a", "feat_b", "feat_c"]
        results = benchmark.run_single_feature_benchmark(X, y, feature_names)
        assert "evaluation_results" in results
        assert "correlation_results" in results
        assert "auc_ranking" in results
        assert "final_ranking" in results

    def test_run_category_benchmark(self):
        benchmark = GraphFeatureBenchmark(random_state=42)
        np.random.seed(42)
        X = np.random.randn(100, 4)
        y = (X[:, 0] > 0).astype(int)
        feature_names = ["density", "centrality", "pagerank", "modularity"]
        category_mapping = {
            "density": ["density"],
            "centrality": ["centrality"],
            "pagerank": ["pagerank"],
            "modularity": ["modularity"],
        }
        results = benchmark.run_category_benchmark(X, y, feature_names, category_mapping)
        assert len(results) == 4
        assert "density" in results
        assert "mean_auc" in results["density"]

    def test_generate_report(self):
        benchmark = GraphFeatureBenchmark(random_state=42)
        results = {
            "metadata": {"n_samples": 100, "n_coherent": 50, "n_incoherent": 50, "n_features": 3},
            "single_feature_results": {
                "evaluation_results": {},
                "correlation_results": {},
                "auc_ranking": [],
                "final_ranking": [],
            },
            "category_results": {},
            "redundant_features": [],
        }
        report = benchmark.generate_report(results)
        assert "GRAPH FEATURE BENCHMARK REPORT" in report
        assert "Total samples: 100" in report


class TestWithRealData:
    """Integration tests using actual CSV files."""

    def test_load_real_files(self):
        loader = GraphFeatureLoader()
        csv_files = [
            "graph_features.csv",
            "community_features.csv",
            "graph_scores.csv",
            "graph_score.csv",
            "fragmentation_features.csv",
        ]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 2:
            pytest.skip("Not enough CSV files for integration test")

        merged = loader.load_all_features()
        assert len(merged) > 0
        assert "story_id" in merged.columns

    def test_full_benchmark_integration(self):
        csv_files = [
            "graph_features.csv",
            "community_features.csv",
            "graph_scores.csv",
            "graph_score.csv",
            "fragmentation_features.csv",
        ]
        existing_files = [f for f in csv_files if os.path.exists(f)]
        if len(existing_files) < 2:
            pytest.skip("Not enough CSV files for integration test")

        benchmark = GraphFeatureBenchmark(random_state=42)
        results = benchmark.run_full_benchmark()
        assert "metadata" in results
        assert "single_feature_results" in results
        assert "category_results" in results
        assert results["metadata"]["n_samples"] > 0
