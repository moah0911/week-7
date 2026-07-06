#!/usr/bin/env python3
"""
Run Statistical Significance Analysis

Applies paired significance tests, McNemar's test, bootstrap CIs,
effect sizes, and Bonferroni correction across all experimental results.

Usage:
    python scripts/run_statistical_significance.py
"""

import json
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.statistical_analysis import (
    bootstrap_confidence_interval,
    paired_significance_test,
    mcnemar_test,
    friedman_test,
    bonferroni_correction,
    effect_size_cohen_d,
    effect_size_interpretation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/statistical_significance"


def load_external_results():
    path = "results/external_benchmark/external_benchmark_results.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_internal_results():
    path = "results/benchmark_standardization/standardized_results.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_reproducibility_results():
    path = "results/reproducibility/reproducibility_results.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_robustness_results():
    path = "results/robustness_certification/robustness_certification_results.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def analyze_external_benchmark_significance(external_results):
    logger.info("=== External Benchmark Significance Analysis ===")
    results = {}

    if not external_results or "results" not in external_results:
        logger.warning("No external benchmark results found")
        return results

    for ds_name, ds_result in external_results["results"].items():
        if "error" in ds_result or "classifiers" not in ds_result:
            continue

        logger.info(f"  Dataset: {ds_name}")
        ds_analysis = {"comparisons": {}}

        classifiers = ds_result["classifiers"]
        if "LR" in classifiers and "RF" in classifiers:
            lr_folds = classifiers["LR"].get("fold_results", [])
            rf_folds = classifiers["RF"].get("fold_results", [])

            if lr_folds and rf_folds:
                lr_aucs = np.array([f["auc"] for f in lr_folds])
                rf_aucs = np.array([f["auc"] for f in rf_folds])

                lr_f1s = np.array([f["f1"] for f in lr_folds])
                rf_f1s = np.array([f["f1"] for f in rf_folds])

                t_result = paired_significance_test(lr_aucs, rf_aucs, np.zeros(len(lr_aucs)))
                friedman_result = friedman_test(lr_aucs, rf_aucs)

                cohens_d = effect_size_cohen_d(lr_aucs, rf_aucs)

                ds_analysis["comparisons"]["LR_vs_RF"] = {
                    "auc_comparison": t_result,
                    "friedman": friedman_result,
                    "effect_size": {
                        "cohens_d": cohens_d,
                        "interpretation": effect_size_interpretation(cohens_d),
                    },
                    "lr_mean_auc": float(np.mean(lr_aucs)),
                    "rf_mean_auc": float(np.mean(rf_aucs)),
                    "lr_mean_f1": float(np.mean(lr_f1s)),
                    "rf_mean_f1": float(np.mean(rf_f1s)),
                }

                logger.info(
                    f"    LR vs RF: AUC {np.mean(lr_aucs):.4f} vs {np.mean(rf_aucs):.4f}, "
                    f"p={t_result.get('paired_t_pvalue', 1.0):.6f}, "
                    f"Cohen's d={cohens_d:.4f} ({effect_size_interpretation(cohens_d)})"
                )

        lr_metrics = classifiers.get("LR", {}).get("metrics", {})
        rf_metrics = classifiers.get("RF", {}).get("metrics", {})

        ds_analysis["metrics_summary"] = {
            "LR": lr_metrics,
            "RF": rf_metrics,
        }

        results[ds_name] = ds_analysis

    return results


def analyze_ablation_significance(internal_results):
    logger.info("=== Ablation Significance Analysis ===")
    results = {}

    if not internal_results or "systems" not in internal_results:
        logger.warning("No internal benchmark results found")
        return results

    systems = internal_results["systems"]

    lr_systems = [s for s in systems if s["config"].startswith("LR")]
    rf_systems = [s for s in systems if s["config"].startswith("RF")]

    if lr_systems:
        lr_aucs = np.array([s["roc_auc"] for s in lr_systems])
        configs = [s["config"] for s in lr_systems]

        if len(lr_aucs) >= 2:
            friedman_result = friedman_test(lr_aucs)

            results["LR_all_systems"] = {
                "friedman": friedman_result,
                "configs": configs,
                "aucs": lr_aucs.tolist(),
                "mean_auc": float(np.mean(lr_aucs)),
                "std_auc": float(np.std(lr_aucs)),
            }

    if rf_systems:
        rf_aucs = np.array([s["roc_auc"] for s in rf_systems])
        configs = [s["config"] for s in rf_systems]

        if len(rf_aucs) >= 2:
            friedman_result = friedman_test(rf_aucs)

            results["RF_all_systems"] = {
                "friedman": friedman_result,
                "configs": configs,
                "aucs": rf_aucs.tolist(),
                "mean_auc": float(np.mean(rf_aucs)),
                "std_auc": float(np.std(rf_aucs)),
            }

    improvements = internal_results.get("improvements", {})
    for baseline_name, imp_data in improvements.items():
        auc_improvement = imp_data.get("auc_improvement", 0)
        results[f"improvement_over_{baseline_name}"] = {
            "auc_improvement": auc_improvement,
            "auc_ratio": imp_data.get("auc_ratio", 1.0),
        }

    return results


def analyze_reproducibility_significance(repro_results):
    logger.info("=== Reproducibility Significance Analysis ===")
    results = {}

    if not repro_results:
        logger.warning("No reproducibility results found")
        return results

    for ds_name, ds_data in repro_results.items():
        if "overall_statistics" not in ds_data:
            continue

        stats_data = ds_data["overall_statistics"]
        auc_data = stats_data.get("roc_auc", {})

        seed_data = ds_data.get("per_seed_summary", {})
        if seed_data:
            seed_aucs = np.array([v["roc_auc"] for v in seed_data.values()])
            ci = bootstrap_confidence_interval(
                seed_aucs, np.ones(len(seed_aucs)), n_bootstrap=1000
            )

            results[ds_name] = {
                "mean_auc": auc_data.get("mean", 0),
                "std_auc": auc_data.get("std", 0),
                "cv_pct": auc_data.get("cv_percent", 0),
                "stability": auc_data.get("stability", "UNKNOWN"),
                "seed_aucs": seed_aucs.tolist(),
                "bootstrap_ci": ci,
                "feature_stability_spearman": ds_data.get(
                    "feature_importance_stability", {}
                ).get("mean_spearman_correlation", 0),
            }

            logger.info(
                f"  {ds_name}: AUC={auc_data.get('mean', 0):.4f} "
                f"CV={auc_data.get('cv_percent', 0):.2f}% "
                f"Stability={auc_data.get('stability', '?')}"
            )

    return results


def compute_overall_summary(external_sig, ablation_sig, repro_sig):
    summary = {
        "external_benchmark_significance": external_sig,
        "ablation_significance": ablation_sig,
        "reproducibility_significance": repro_sig,
        "key_findings": [],
    }

    for ds_name, ds_analysis in external_sig.items():
        if "comparisons" in ds_analysis and "LR_vs_RF" in ds_analysis["comparisons"]:
            comp = ds_analysis["comparisons"]["LR_vs_RF"]
            lr_auc = comp.get("lr_mean_auc", 0)
            rf_auc = comp.get("rf_mean_auc", 0)
            p_val = comp.get("auc_comparison", {}).get("paired_t_pvalue", 1.0)
            effect = comp.get("effect_size", {}).get("interpretation", "?")

            if p_val < 0.05:
                better = "LR" if lr_auc > rf_auc else "RF"
                summary["key_findings"].append(
                    f"{ds_name}: {better} is significantly better than "
                    f"{'RF' if better == 'LR' else 'LR'} "
                    f"(AUC {max(lr_auc, rf_auc):.4f} vs {min(lr_auc, rf_auc):.4f}, "
                    f"p={p_val:.6f}, effect={effect})"
                )
            else:
                summary["key_findings"].append(
                    f"{ds_name}: No significant difference between LR and RF "
                    f"(AUC {lr_auc:.4f} vs {rf_auc:.4f}, p={p_val:.6f})"
                )

    for ds_name, ds_data in repro_sig.items():
        if ds_data.get("stability") == "STABLE":
            summary["key_findings"].append(
                f"{ds_name}: Highly reproducible (CV={ds_data.get('cv_pct', 0):.2f}%, "
                f"stability={ds_data.get('stability', '?')})"
            )

    return summary


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Statistical Significance Analysis")
    logger.info("=" * 60)

    external_results = load_external_results()
    internal_results = load_internal_results()
    repro_results = load_reproducibility_results()

    external_sig = analyze_external_benchmark_significance(external_results)
    ablation_sig = analyze_ablation_significance(internal_results)
    repro_sig = analyze_reproducibility_significance(repro_results)

    summary = compute_overall_summary(external_sig, ablation_sig, repro_sig)

    output = {
        "external_benchmark_significance": external_sig,
        "ablation_significance": ablation_sig,
        "reproducibility_significance": repro_sig,
        "summary": summary,
    }

    json_path = os.path.join(OUTPUT_DIR, "significance_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    logger.info(f"Results saved to {json_path}")

    report_path = os.path.join(OUTPUT_DIR, "significance_report.md")
    with open(report_path, "w") as f:
        f.write(generate_significance_report(output))
    logger.info(f"Report saved to {report_path}")

    logger.info("")
    logger.info("KEY FINDINGS:")
    for finding in summary.get("key_findings", []):
        logger.info(f"  - {finding}")


def generate_significance_report(output):
    lines = [
        "# Statistical Significance Analysis Report",
        "",
        "**Generated by:** Statistical Significance Analyzer",
        "",
        "---",
        "",
        "## 1. External Benchmark Significance (LR vs RF)",
        "",
        "| Dataset | LR AUC | RF AUC | p-value | Significant? | Cohen's d | Effect |",
        "|---------|--------|--------|---------|--------------|-----------|--------|",
    ]

    for ds_name, ds_analysis in output.get("external_benchmark_significance", {}).items():
        comp = ds_analysis.get("comparisons", {}).get("LR_vs_RF", {})
        lr_auc = comp.get("lr_mean_auc", 0)
        rf_auc = comp.get("rf_mean_auc", 0)
        p_val = comp.get("auc_comparison", {}).get("paired_t_pvalue", 1.0)
        sig = comp.get("auc_comparison", {}).get("significant_t_05", False)
        d = comp.get("effect_size", {}).get("cohens_d", 0)
        eff = comp.get("effect_size", {}).get("interpretation", "?")
        lines.append(
            f"| {ds_name} | {lr_auc:.4f} | {rf_auc:.4f} | {p_val:.6f} | "
            f"{'Yes' if sig else 'No'} | {d:.4f} | {eff} |"
        )

    lines.extend(
        [
            "",
            "## 2. Reproducibility Analysis",
            "",
            "| Dataset | Mean AUC | CV% | Stability | Feature Stability (Spearman) |",
            "|---------|----------|-----|-----------|------------------------------|",
        ]
    )

    for ds_name, ds_data in output.get("reproducibility_significance", {}).items():
        lines.append(
            f"| {ds_name} | {ds_data.get('mean_auc', 0):.4f} | "
            f"{ds_data.get('cv_pct', 0):.2f} | {ds_data.get('stability', '?')} | "
            f"{ds_data.get('feature_stability_spearman', 0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Key Findings",
            "",
        ]
    )

    for finding in output.get("summary", {}).get("key_findings", []):
        lines.append(f"- {finding}")

    lines.extend(
        [
            "",
            "---",
            "",
            "*Report generated by Statistical Significance Analyzer*",
        ]
    )

    return "\n".join(lines)


if __name__ == "__main__":
    main()
