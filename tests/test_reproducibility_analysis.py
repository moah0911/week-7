"""Unit tests for reproducibility_analysis.py module.

Tests the ReproducibilityAnalyzer class for multi-seed experiments and variance studies.
"""

import numpy as np
import pytest
from src.reproducibility_analysis import ReproducibilityAnalyzer, run_reproducibility_analysis


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 100
    n_features = 5

    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    feature_names = [f"feature_{i}" for i in range(n_features)]

    return X, y, feature_names


@pytest.fixture
def easy_data():
    """Create easy data with clear separation."""
    np.random.seed(42)
    n_samples = 200
    n_features = 3

    X = np.random.randn(n_samples, n_features)
    X[:100] += 2  # Shift class 1
    y = np.array([1] * 100 + [0] * 100)
    feature_names = ["feat_a", "feat_b", "feat_c"]

    return X, y, feature_names


class TestReproducibilityAnalyzerInit:
    """Test initialization."""

    def test_default_init(self):
        """Test default initialization."""
        analyzer = ReproducibilityAnalyzer()
        assert analyzer.n_seeds == 10
        assert analyzer.base_seed == 42
        assert len(analyzer.seeds) == 10
        assert analyzer.k_folds == 5

    def test_custom_init(self):
        """Test custom initialization."""
        analyzer = ReproducibilityAnalyzer(n_seeds=5, base_seed=100, k_folds=3)
        assert analyzer.n_seeds == 5
        assert analyzer.base_seed == 100
        assert analyzer.seeds == [100, 101, 102, 103, 104]
        assert analyzer.k_folds == 3

    def test_seeds_range(self):
        """Test seeds are in correct range."""
        analyzer = ReproducibilityAnalyzer(n_seeds=3, base_seed=50)
        assert analyzer.seeds == [50, 51, 52]


class TestGetClassifier:
    """Test classifier creation."""

    def test_logistic_regression(self, sample_data):
        """Test logistic regression creation."""
        analyzer = ReproducibilityAnalyzer()
        clf = analyzer._get_classifier("logistic_regression")
        assert clf is not None

    def test_random_forest(self, sample_data):
        """Test random forest creation."""
        analyzer = ReproducibilityAnalyzer()
        clf = analyzer._get_classifier("random_forest")
        assert clf is not None

    def test_unknown_classifier(self, sample_data):
        """Test unknown classifier raises error."""
        analyzer = ReproducibilityAnalyzer()
        with pytest.raises(ValueError, match="Unknown classifier"):
            analyzer._get_classifier("unknown_model")


class TestComputeFoldMetrics:
    """Test fold metrics computation."""

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        analyzer = ReproducibilityAnalyzer()
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.2, 0.1])

        metrics = analyzer._compute_fold_metrics(y_true, y_pred, y_proba)

        assert metrics["accuracy"] == 1.0
        assert metrics["f1_score"] == 1.0
        assert metrics["roc_auc"] == 1.0
        assert metrics["n_samples"] == 4

    def test_random_predictions(self):
        """Test metrics with random predictions."""
        analyzer = ReproducibilityAnalyzer()
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([1, 1, 0, 0])
        y_proba = np.array([0.6, 0.6, 0.4, 0.4])

        metrics = analyzer._compute_fold_metrics(y_true, y_pred, y_proba)

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_score"] <= 1
        assert 0 <= metrics["roc_auc"] <= 1


class TestExtractFeatureImportance:
    """Test feature importance extraction."""

    def test_linear_model_importance(self):
        """Test importance from linear model."""
        from sklearn.linear_model import LogisticRegression

        analyzer = ReproducibilityAnalyzer()
        X = np.random.randn(100, 3)
        y = np.random.randint(0, 2, 100)

        clf = LogisticRegression(max_iter=100)
        clf.fit(X, y)

        importance = analyzer._extract_feature_importance(clf, ["a", "b", "c"])

        assert "a" in importance
        assert "b" in importance
        assert "c" in importance
        assert all(v >= 0 for v in importance.values())

    def test_tree_model_importance(self):
        """Test importance from tree model."""
        from sklearn.ensemble import RandomForestClassifier

        analyzer = ReproducibilityAnalyzer()
        X = np.random.randn(100, 3)
        y = np.random.randint(0, 2, 100)

        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(X, y)

        importance = analyzer._extract_feature_importance(clf, ["a", "b", "c"])

        assert "a" in importance
        assert "b" in importance
        assert "c" in importance
        assert all(v >= 0 for v in importance.values())


class TestRunMultiSeedCV:
    """Test multi-seed cross-validation."""

    def test_returns_correct_structure(self, easy_data):
        """Test result structure."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)

        assert "n_seeds" in results
        assert "k_folds" in results
        assert "seeds" in results
        assert "classifier" in results
        assert "n_features" in results
        assert "feature_names" in results
        assert "per_seed_results" in results
        assert "overall_statistics" in results
        assert "feature_importance_stability" in results
        assert "all_fold_metrics" in results

    def test_per_seed_results_count(self, easy_data):
        """Test correct number of seed results."""
        X, y, feature_names = easy_data
        n_seeds = 3
        analyzer = ReproducibilityAnalyzer(n_seeds=n_seeds, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)

        assert len(results["per_seed_results"]) == n_seeds
        for seed in analyzer.seeds:
            assert seed in results["per_seed_results"]

    def test_fold_metrics_count(self, easy_data):
        """Test correct number of fold metrics."""
        X, y, feature_names = easy_data
        n_seeds = 2
        k_folds = 3
        analyzer = ReproducibilityAnalyzer(n_seeds=n_seeds, k_folds=k_folds)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)

        expected_folds = n_seeds * k_folds
        assert len(results["all_fold_metrics"]) == expected_folds

    def test_overall_statistics_keys(self, easy_data):
        """Test overall statistics keys."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stats = results["overall_statistics"]

        assert "roc_auc" in stats
        assert "f1_score" in stats
        assert "accuracy" in stats

        for metric_stat in stats.values():
            assert "mean" in metric_stat
            assert "std" in metric_stat
            assert "min" in metric_stat
            assert "max" in metric_stat
            assert "cv" in metric_stat
            assert "stability" in metric_stat

    def test_feature_importance_stability(self, easy_data):
        """Test feature importance stability analysis."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stability = results["feature_importance_stability"]

        assert "mean_spearman_correlation" in stability
        assert "per_feature_stability" in stability
        assert "most_stable_features" in stability
        assert "least_stable_features" in stability


class TestVarianceMetrics:
    """Test variance metrics computation."""

    def test_variance_statistics(self, easy_data):
        """Test variance statistics computation."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=5, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stats = results["overall_statistics"]

        for metric_name, metric_stat in stats.items():
            assert metric_stat["min"] <= metric_stat["mean"] <= metric_stat["max"]
            assert metric_stat["std"] >= 0
            assert metric_stat["cv"] >= 0
            assert metric_stat["ci_95_lower"] <= metric_stat["mean"]
            assert metric_stat["ci_95_upper"] >= metric_stat["mean"]

    def test_stability_classification(self, easy_data):
        """Test stability classification."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=5, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stats = results["overall_statistics"]

        valid_stabilities = ["STABLE", "MODERATE", "UNSTABLE"]
        for metric_stat in stats.values():
            assert metric_stat["stability"] in valid_stabilities


class TestFeatureImportanceStability:
    """Test feature importance stability analysis."""

    def test_spearman_correlation_range(self, easy_data):
        """Test Spearman correlation is in valid range."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stability = results["feature_importance_stability"]

        assert -1 <= stability["mean_spearman_correlation"] <= 1
        assert -1 <= stability["min_spearman_correlation"] <= 1
        assert -1 <= stability["max_spearman_correlation"] <= 1

    def test_per_feature_stability(self, easy_data):
        """Test per-feature stability computation."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        stability = results["feature_importance_stability"]

        for name in feature_names:
            assert name in stability["per_feature_stability"]
            info = stability["per_feature_stability"][name]
            assert "mean_importance" in info
            assert "std_importance" in info
            assert "cv" in info
            assert "stability" in info


class TestReportGeneration:
    """Test report generation."""

    def test_generate_report(self, easy_data):
        """Test single dataset report."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        report = analyzer.generate_report(results)

        assert isinstance(report, str)
        assert len(report) > 0
        assert "REPRODUCIBILITY ANALYSIS REPORT" in report
        assert "METRIC STABILITY" in report
        assert "FEATURE IMPORTANCE STABILITY" in report

    def test_generate_multi_dataset_report(self, easy_data):
        """Test multi-dataset report."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=2, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        all_results = {"test_dataset": results}

        report = analyzer.generate_multi_dataset_report(all_results)

        assert isinstance(report, str)
        assert "MULTI-DATASET REPORT" in report
        assert "test_dataset" in report

    def test_report_contains_metrics(self, easy_data):
        """Test report contains metric information."""
        X, y, feature_names = easy_data
        analyzer = ReproducibilityAnalyzer(n_seeds=3, k_folds=3)

        results = analyzer.run_multi_seed_cv(X, y, feature_names)
        report = analyzer.generate_report(results)

        assert "roc_auc" in report
        assert "f1_score" in report
        assert "accuracy" in report


class TestRunReproducibilityAnalysis:
    """Test run_reproducibility_analysis function."""

    def test_function_returns_results(self, easy_data):
        """Test function returns correct results."""
        X, y, feature_names = easy_data

        results = run_reproducibility_analysis(
            X, y, feature_names,
            dataset_name="test_dataset",
            n_seeds=2,
            k_folds=3,
        )

        assert "dataset" in results
        assert results["dataset"] == "test_dataset"
        assert "per_seed_results" in results
        assert "overall_statistics" in results

    def test_function_with_defaults(self, easy_data):
        """Test function with default parameters."""
        X, y, feature_names = easy_data

        results = run_reproducibility_analysis(X, y, feature_names)

        assert results["n_seeds"] == 10
        assert results["k_folds"] == 5
