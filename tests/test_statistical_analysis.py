import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.statistical_analysis import (
    bootstrap_confidence_interval,
    paired_significance_test,
    effect_size_cohen_d,
    effect_size_interpretation,
    variance_analysis,
    summary_statistics_table,
    mcnemar_test,
    friedman_test,
    bonferroni_correction,
    mcnemar_table,
    paired_comparison_summary,
)


class TestBootstrapConfidenceInterval:
    def test_returns_dict_with_expected_keys(self):
        scores = np.random.rand(100)
        labels = (scores > 0.5).astype(int)
        result = bootstrap_confidence_interval(scores, labels, n_bootstrap=100)
        assert "mean" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert "std" in result

    def test_ci_contains_mean(self):
        scores = np.random.rand(100)
        labels = (scores > 0.5).astype(int)
        result = bootstrap_confidence_interval(scores, labels, n_bootstrap=100)
        assert result["ci_lower"] <= result["mean"] <= result["ci_upper"]

    def test_perfect_scores_narrow_ci(self):
        scores = np.array([0.9, 0.95, 0.88, 0.92, 0.91, 0.89, 0.93, 0.94, 0.90, 0.87])
        labels = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        result = bootstrap_confidence_interval(scores, labels, n_bootstrap=100)
        assert result["std"] < 0.1


class TestPairedSignificanceTest:
    def test_identical_scores_not_significant(self):
        scores = np.array([0.8, 0.7, 0.9, 0.6, 0.5])
        result = paired_significance_test(scores, scores, np.array([1, 0, 1, 0, 1]))
        # With identical scores, p-value should be NaN or 1.0 (not significant)
        p = result["paired_t_pvalue"]
        assert p != p or p == pytest.approx(1.0, abs=0.01)  # NaN check or ~1.0

    def test_different_scores_significant(self):
        a = np.array([0.9, 0.95, 0.88, 0.92, 0.91, 0.89, 0.93, 0.94, 0.90, 0.87])
        b = np.array([0.5, 0.55, 0.48, 0.52, 0.51, 0.49, 0.53, 0.54, 0.50, 0.47])
        labels = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        result = paired_significance_test(a, b, labels)
        assert result["paired_t_pvalue"] < 0.05

    def test_mismatched_lengths_returns_error(self):
        result = paired_significance_test(
            np.array([0.8, 0.7]),
            np.array([0.5]),
            np.array([1, 0]),
        )
        assert "error" in result


class TestEffectSizeCohenD:
    def test_identical_groups_zero(self):
        a = np.array([0.8, 0.7, 0.9, 0.6, 0.5])
        d = effect_size_cohen_d(a, a)
        assert d == pytest.approx(0.0, abs=0.01)

    def test_different_groups_nonzero(self):
        a = np.array([0.9, 0.95, 0.88, 0.92, 0.91])
        b = np.array([0.5, 0.55, 0.48, 0.52, 0.51])
        d = effect_size_cohen_d(a, b)
        assert abs(d) > 1.0

    def test_interpretation(self):
        assert effect_size_interpretation(0.1) == "negligible"
        assert effect_size_interpretation(0.3) == "small"
        assert effect_size_interpretation(0.6) == "medium"
        assert effect_size_interpretation(1.0) == "large"


class TestVarianceAnalysis:
    def test_returns_metrics(self):
        results = {
            "method_a": {"metrics": {"roc_auc": 0.85, "f1_score": 0.80, "accuracy": 0.82}},
            "method_b": {"metrics": {"roc_auc": 0.75, "f1_score": 0.70, "accuracy": 0.72}},
        }
        analysis = variance_analysis(results)
        assert "roc_auc" in analysis
        assert "f1_score" in analysis
        assert analysis["roc_auc"]["mean"] == pytest.approx(0.80, abs=0.01)

    def test_insufficient_data(self):
        results = {"method_a": {"metrics": {"roc_auc": 0.85}}}
        analysis = variance_analysis(results)
        assert "roc_auc" not in analysis


class TestSummaryStatisticsTable:
    def test_returns_string(self):
        results = {
            "baseline_a": {
                "metrics": {"roc_auc": 0.85, "f1_score": 0.80, "accuracy": 0.82},
                "scores": np.random.rand(50),
                "labels": np.random.randint(0, 2, 50),
            },
        }
        table = summary_statistics_table(results)
        assert isinstance(table, str)
        assert "baseline_a" in table


class TestMcNemarTest:
    def test_identical_predictions_no_disagreement(self):
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
        y_pred_a = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
        y_pred_b = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        assert result["n01"] == 0
        assert result["n10"] == 0
        assert result["interpretation"] == "no_disagreement"

    def test_one_classifier_better(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred_a = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred_b = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        assert result["n01"] == 10
        assert result["n10"] == 0
        assert result["interpretation"] == "classifier_a_better"

    def test_continuity_correction(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred_a = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred_b = np.array([0, 1, 1, 1, 0, 1, 0, 1, 0, 1])
        result_no_corr = mcnemar_test(y_true, y_pred_a, y_pred_b, continuity_correction=False)
        result_corr = mcnemar_test(y_true, y_pred_a, y_pred_b, continuity_correction=True)
        assert result_no_corr["chi2_statistic"] >= result_corr["chi2_statistic"]

    def test_returns_expected_keys(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        y_pred_a = np.array([0, 1, 0, 1, 0, 0, 0, 1])
        y_pred_b = np.array([0, 1, 1, 1, 0, 1, 0, 1])
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        assert "chi2_statistic" in result
        assert "p_value" in result
        assert "significant_05" in result
        assert "significant_01" in result


class TestFriedmanTest:
    def test_identical_groups(self):
        a = np.array([0.8, 0.7, 0.9, 0.6, 0.5])
        result = friedman_test(a, a, a)
        assert result["n_classifiers"] == 3
        assert result["n_observations"] == 5
        assert len(result["mean_ranks"]) == 3

    def test_different_groups(self):
        a = np.array([0.9, 0.95, 0.88, 0.92, 0.91])
        b = np.array([0.5, 0.55, 0.48, 0.52, 0.51])
        c = np.array([0.3, 0.35, 0.28, 0.32, 0.31])
        result = friedman_test(a, b, c)
        assert result["chi2_statistic"] > 0
        assert result["n_classifiers"] == 3
        assert result["n_observations"] == 5

    def test_multiple_classifiers(self):
        a = np.array([0.9, 0.95, 0.88])
        b = np.array([0.7, 0.75, 0.68])
        c = np.array([0.5, 0.55, 0.48])
        result = friedman_test(a, b, c)
        assert result["n_classifiers"] == 3
        assert len(result["mean_ranks"]) == 3

    def test_two_classifiers_uses_wilcoxon(self):
        a = np.array([0.9, 0.95, 0.88, 0.92, 0.91])
        b = np.array([0.5, 0.55, 0.48, 0.52, 0.51])
        result = friedman_test(a, b)
        assert result.get("test_used") == "wilcoxon_paired"
        assert "p_value" in result

    def test_mismatched_lengths(self):
        result = friedman_test(np.array([0.8, 0.7]), np.array([0.5]))
        assert "error" in result


class TestBonferroniCorrection:
    def test_single_test(self):
        pvals = np.array([0.03])
        adjusted = bonferroni_correction(pvals)
        assert adjusted[0] == pytest.approx(0.03, abs=0.001)

    def test_multiple_tests(self):
        pvals = np.array([0.01, 0.04, 0.03])
        adjusted = bonferroni_correction(pvals)
        assert adjusted[0] == pytest.approx(0.03, abs=0.001)
        assert adjusted[1] == pytest.approx(0.12, abs=0.001)
        assert adjusted[2] == pytest.approx(0.09, abs=0.001)

    def test_cap_at_one(self):
        pvals = np.array([0.5, 0.6])
        adjusted = bonferroni_correction(pvals)
        assert adjusted[0] == 1.0
        assert adjusted[1] == 1.0

    def test_small_pvalues(self):
        pvals = np.array([0.001, 0.002, 0.003])
        adjusted = bonferroni_correction(pvals)
        assert adjusted[0] == pytest.approx(0.003, abs=0.001)
        assert adjusted[1] == pytest.approx(0.006, abs=0.001)
        assert adjusted[2] == pytest.approx(0.009, abs=0.001)


class TestMcNemarTable:
    def test_returns_formatted_string(self):
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred_a = np.array([0, 1, 0, 1, 0, 1])
        y_pred_b = np.array([0, 1, 1, 1, 0, 1])
        table = mcnemar_table(y_true, y_pred_a, y_pred_b)
        assert isinstance(table, str)
        assert "McNemar Contingency Table" in table
        assert "Chi2" in table


class TestPairedComparisonSummary:
    def test_returns_formatted_table(self):
        comparison_results = {
            "LR_vs_RF|DCwiki": {
                "paired_t": {"paired_t_statistic": 2.5, "paired_t_pvalue": 0.03},
                "wilcoxon": {"wilcoxon_statistic": 15.0, "wilcoxon_pvalue": 0.04},
            }
        }
        table = paired_comparison_summary(comparison_results)
        assert isinstance(table, str)
        assert "LR_vs_RF|DCwiki" in table
        assert "paired_t" in table
        assert "wilcoxon" in table

    def test_handles_error_results(self):
        comparison_results = {
            "test": {"paired_t": {"error": "mismatched_lengths"}}
        }
        table = paired_comparison_summary(comparison_results)
        assert "ERROR" in table
