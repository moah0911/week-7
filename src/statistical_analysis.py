"""
Statistical Analysis for Coherence Benchmarking

Provides statistical validation tools for comparing baseline performance:
- Bootstrap confidence intervals
- Paired significance tests (t-test, Wilcoxon, McNemar)
- Effect size calculations (Cohen's d)
- Multiple comparison correction (Bonferroni)
- Variance analysis
- Summary statistics tables
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def bootstrap_confidence_interval(
    scores: np.ndarray,
    labels: np.ndarray,
    metric_fn: Optional[callable] = None,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Compute bootstrap confidence interval for a metric.

    Parameters
    ----------
    scores : np.ndarray
        Predicted scores (continuous).
    labels : np.ndarray
        Ground truth labels (0/1).
    metric_fn : callable, optional
        Metric function(scores, labels) -> float.
        Defaults to ROC-AUC.
    n_bootstrap : int
        Number of bootstrap iterations.
    ci : float
        Confidence level (e.g., 0.95 for 95% CI).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys: mean, ci_lower, ci_upper, std
    """
    from sklearn.metrics import roc_auc_score

    if metric_fn is None:
        metric_fn = lambda s, l: roc_auc_score(l, s) if len(np.unique(l)) >= 2 else 0.0

    rng = np.random.RandomState(random_state)
    n = len(scores)
    bootstrap_values = []

    for _ in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        boot_scores = scores[indices]
        boot_labels = labels[indices]
        if len(np.unique(boot_labels)) < 2:
            continue
        try:
            val = metric_fn(boot_scores, boot_labels)
            bootstrap_values.append(val)
        except Exception:
            continue

    if not bootstrap_values:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "std": 0.0}

    bootstrap_values = np.array(bootstrap_values)
    alpha = 1 - ci
    ci_lower = float(np.percentile(bootstrap_values, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_values, 100 * (1 - alpha / 2)))

    return {
        "mean": float(np.mean(bootstrap_values)),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std": float(np.std(bootstrap_values)),
    }


def paired_significance_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """
    Paired significance test between two scoring methods.

    Performs both paired t-test and Wilcoxon signed-rank test.

    Parameters
    ----------
    scores_a, scores_b : np.ndarray
        Scores from two methods on the same examples.
    labels : np.ndarray
        Ground truth labels.

    Returns
    -------
    dict with t_test and wilcoxon results
    """
    if len(scores_a) != len(scores_b):
        return {"error": "Score arrays must have same length"}

    diff = scores_a - scores_b

    # Paired t-test
    t_stat, t_pvalue = stats.ttest_rel(scores_a, scores_b)

    # Wilcoxon signed-rank test
    try:
        w_stat, w_pvalue = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_pvalue = 0.0, 1.0

    return {
        "paired_t_statistic": float(t_stat),
        "paired_t_pvalue": float(t_pvalue),
        "significant_t_05": bool(t_pvalue < 0.05),
        "significant_t_01": bool(t_pvalue < 0.01),
        "wilcoxon_statistic": float(w_stat),
        "wilcoxon_pvalue": float(w_pvalue),
        "significant_wilcoxon_05": bool(w_pvalue < 0.05),
        "mean_difference": float(np.mean(diff)),
    }


def effect_size_cohen_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """
    Compute Cohen's d effect size between two groups.

    Parameters
    ----------
    group_a, group_b : np.ndarray
        Score arrays from two methods.

    Returns
    -------
    float : Cohen's d value
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return 0.0

    var_a = np.var(group_a, ddof=1)
    var_b = np.var(group_b, ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))

    if pooled_std == 0:
        return 0.0

    return float((np.mean(group_a) - np.mean(group_b)) / pooled_std)


def effect_size_interpretation(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def variance_analysis(results_dict: Dict[str, Dict]) -> Dict[str, Any]:
    """
    Analyze variance in performance across multiple methods/tasks.

    Parameters
    ----------
    results_dict : dict
        {method_key: {"metrics": {"roc_auc": float, "f1_score": float, ...}}}

    Returns
    -------
    dict with variance statistics per metric
    """
    metrics_of_interest = ["roc_auc", "f1_score", "accuracy"]
    analysis = {}

    for metric in metrics_of_interest:
        values = []
        for key, result in results_dict.items():
            if "metrics" in result and metric in result["metrics"]:
                values.append(result["metrics"][metric])

        if len(values) < 2:
            continue

        values = np.array(values)
        analysis[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
            "cv": float(np.std(values) / np.mean(values)) if np.mean(values) != 0 else 0.0,
            "n_methods": len(values),
        }

    return analysis


def summary_statistics_table(results_dict: Dict[str, Dict]) -> str:
    """
    Generate a formatted table with summary statistics and confidence intervals.

    Parameters
    ----------
    results_dict : dict
        {method_key: {"metrics": {...}, "scores": np.ndarray, "labels": np.ndarray}}

    Returns
    -------
    str : formatted table
    """
    header = (
        f"{'Method':<30} {'ROC-AUC':>10} {'95% CI':>20} "
        f"{'F1':>10} {'Accuracy':>10}"
    )
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for method_key, result in results_dict.items():
        if "metrics" not in result:
            lines.append(f"{method_key:<30} ERROR: no metrics")
            continue

        m = result["metrics"]
        roc = m.get("roc_auc", 0.0)
        f1 = m.get("f1_score", 0.0)
        acc = m.get("accuracy", 0.0)

        # Compute CI if scores and labels available
        scores = result.get("scores")
        labels = result.get("labels")
        if scores is not None and labels is not None and len(scores) > 10:
            ci_result = bootstrap_confidence_interval(
                np.array(scores), np.array(labels), n_bootstrap=500
            )
            ci_str = f"[{ci_result['ci_lower']:.3f}, {ci_result['ci_upper']:.3f}]"
        else:
            ci_str = "N/A"

        lines.append(
            f"{method_key:<30} "
            f"{roc:>10.4f} "
            f"{ci_str:>20} "
            f"{f1:>10.4f} "
            f"{acc:>10.4f}"
        )

    lines.append(separator)
    return "\n".join(lines)


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    continuity_correction: bool = True,
) -> Dict[str, float]:
    """
    McNemar's test for comparing two classifiers on the same data.

    Tests the null hypothesis that both classifiers have the same error rate.
    Uses the 2x2 contingency table of disagreements:

                    Predicted B
                    Correct  Wrong
    Predicted A  Correct   n00      n01
                Wrong      n10      n11

    The test statistic is: chi2 = (n01 - n10)^2 / (n01 + n10)
    With continuity correction: chi2 = (|n01 - n10| - 1)^2 / (n01 + n10)

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels (0/1).
    y_pred_a : np.ndarray
        Predictions from classifier A (0/1).
    y_pred_b : np.ndarray
        Predictions from classifier B (0/1).
    continuity_correction : bool
        Apply Yates' continuity correction (default: True).

    Returns
    -------
    dict with keys: chi2_statistic, p_value, n00, n01, n10, n11,
                    significant_05, significant_01, interpretation
    """
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)

    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true

    n00 = int(np.sum(correct_a & correct_b))
    n01 = int(np.sum(correct_a & ~correct_b))
    n10 = int(np.sum(~correct_a & correct_b))
    n11 = int(np.sum(~correct_a & ~correct_b))

    n_discordant = n01 + n10

    if n_discordant == 0:
        return {
            "chi2_statistic": 0.0,
            "p_value": 1.0,
            "n00": n00,
            "n01": n01,
            "n10": n10,
            "n11": n11,
            "significant_05": False,
            "significant_01": False,
            "interpretation": "no_disagreement",
        }

    if continuity_correction:
        chi2 = (abs(n01 - n10) - 1) ** 2 / n_discordant
    else:
        chi2 = (n01 - n10) ** 2 / n_discordant

    p_value = 1.0 - stats.chi2.cdf(chi2, df=1)

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p_value),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "significant_05": bool(p_value < 0.05),
        "significant_01": bool(p_value < 0.01),
        "interpretation": (
            "classifier_a_better" if n01 > n10 else
            "classifier_b_better" if n10 > n01 else
            "no_difference"
        ),
    }


def friedman_test(*groups: np.ndarray) -> Dict[str, Any]:
    """
    Friedman test for comparing multiple classifiers (non-parametric ANOVA).

    Tests the null hypothesis that all classifiers perform equally.
    Requires multiple observations (e.g., per-fold scores).

    Parameters
    ----------
    *groups : np.ndarray
        Variable number of arrays, each containing scores from one classifier.
        All arrays must have the same length (number of folds/observations).

    Returns
    -------
    dict with keys: chi2_statistic, p_value, significant_05, significant_01,
                    n_classifiers, n_observations, mean_ranks
    """
    groups = [np.asarray(g) for g in groups]

    n_groups = len(groups)
    if n_groups < 2:
        return {"error": "Need at least 2 groups"}

    n_obs = len(groups[0])
    for i, g in enumerate(groups):
        if len(g) != n_obs:
            return {"error": f"Group {i} has different length ({len(g)} vs {n_obs})"}

    if n_groups < 3:
        from scipy.stats import wilcoxon
        stat, p_value = wilcoxon(groups[0], groups[1])
        mean_ranks = np.zeros(n_groups)
        ranks = np.column_stack([stats.rankdata(g) for g in groups])
        mean_ranks = np.mean(ranks, axis=0)
        return {
            "test_used": "wilcoxon_paired",
            "statistic": float(stat),
            "p_value": float(p_value),
            "significant_05": bool(p_value < 0.05),
            "significant_01": bool(p_value < 0.01),
            "n_classifiers": n_groups,
            "n_observations": n_obs,
            "mean_ranks": {f"classifier_{i}": float(r) for i, r in enumerate(mean_ranks)},
        }

    chi2, p_value = stats.friedmanchisquare(*groups)

    all_scores = np.column_stack(groups)
    ranks = np.zeros_like(all_scores)
    for i in range(n_obs):
        ranks[i] = stats.rankdata(all_scores[i])

    mean_ranks = np.mean(ranks, axis=0)

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p_value),
        "significant_05": bool(p_value < 0.05),
        "significant_01": bool(p_value < 0.01),
        "n_classifiers": n_groups,
        "n_observations": n_obs,
        "mean_ranks": {f"classifier_{i}": float(r) for i, r in enumerate(mean_ranks)},
    }


def bonferroni_correction(pvalues: np.ndarray) -> np.ndarray:
    """
    Bonferroni correction for multiple comparisons.

    Adjusts p-values by multiplying by the number of tests.
    Ensures adjusted values are capped at 1.0.

    Parameters
    ----------
    pvalues : np.ndarray
        Array of unadjusted p-values.

    Returns
    -------
    np.ndarray : Adjusted p-values
    """
    pvalues = np.asarray(pvalues, dtype=float)
    n_tests = len(pvalues)
    adjusted = np.minimum(pvalues * n_tests, 1.0)
    return adjusted


def mcnemar_table(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> str:
    """
    Generate a formatted McNemar contingency table.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels.
    y_pred_a, y_pred_b : np.ndarray
        Predictions from two classifiers.

    Returns
    -------
    str : formatted table
    """
    result = mcnemar_test(y_true, y_pred_a, y_pred_b)

    lines = [
        "McNemar Contingency Table",
        "=" * 50,
        f"{'':>20} {'Predicted B':>25}",
        f"{'':>20} {'Correct':>12} {'Wrong':>12}",
        "-" * 50,
        f"{'Pred A  Correct':>20} {result['n00']:>12} {result['n01']:>12}",
        f"{'Pred A  Wrong':>20} {result['n10']:>12} {result['n11']:>12}",
        "-" * 50,
        f"Chi2 = {result['chi2_statistic']:.4f}, p = {result['p_value']:.6f}",
        f"Significant at alpha=0.05: {result['significant_05']}",
        f"Significant at alpha=0.01: {result['significant_01']}",
        f"Interpretation: {result['interpretation']}",
    ]
    return "\n".join(lines)


def paired_comparison_summary(
    comparison_results: Dict[str, Dict[str, Dict]],
    alpha: float = 0.05,
) -> str:
    """
    Generate a summary table of paired significance tests.

    Parameters
    ----------
    comparison_results : dict
        Nested dict: {comparison_name: {test_name: test_result}}
        e.g., {"LR_vs_RF|DCwiki": {"paired_t": {...}, "wilcoxon": {...}}}
    alpha : float
        Significance level.

    Returns
    -------
    str : formatted summary table
    """
    header = (
        f"{'Comparison':<35} {'Test':<15} {'Statistic':>10} "
        f"{'p-value':>10} {'Sig?':>6}"
    )
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for comp_name, tests in comparison_results.items():
        for test_name, result in tests.items():
            if "error" in result:
                lines.append(f"{comp_name:<35} {test_name:<15} ERROR")
                continue

            stat_key = (
                "paired_t_statistic" if "t" in test_name else
                "wilcoxon_statistic" if "wilcoxon" in test_name else
                "chi2_statistic" if "mcnemar" in test_name else
                list(result.keys())[0]
            )
            pkey = (
                "paired_t_pvalue" if "t" in test_name else
                "wilcoxon_pvalue" if "wilcoxon" in test_name else
                "p_value" if "mcnemar" in test_name else
                list(result.keys())[1]
            )

            stat = result.get(stat_key, 0.0)
            pval = result.get(pkey, 1.0)
            sig = "Yes" if pval < alpha else "No"

            lines.append(
                f"{comp_name:<35} {test_name:<15} {stat:>10.4f} "
                f"{pval:>10.6f} {sig:>6}"
            )

    lines.append(separator)
    return "\n".join(lines)
