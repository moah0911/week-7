#!/usr/bin/env python3
"""
Build Publication Evidence Package

Assembles all experimental results, tables, and documentation into
a structured publication evidence package.

Usage:
    python scripts/build_publication_package.py
"""

import json
import logging
import os
import shutil
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

PACKAGE_DIR = "publications/evidence_package"


def ensure_dirs():
    for subdir in ["tables", "figures", "results", "docs", "supplementary"]:
        os.makedirs(os.path.join(PACKAGE_DIR, subdir), exist_ok=True)


def copy_file(src, dst_dir, new_name=None):
    if not os.path.exists(src):
        logger.warning(f"  Source not found: {src}")
        return False
    dst_name = new_name or os.path.basename(src)
    dst = os.path.join(dst_dir, dst_name)
    shutil.copy2(src, dst)
    logger.info(f"  Copied: {src} -> {dst}")
    return True


def build_results_summary():
    logger.info("Building results summary...")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "external_benchmarks": {},
        "internal_benchmarks": {},
        "statistical_significance": {},
        "reproducibility": {},
        "robustness": {},
        "literature_comparison": {},
        "architecture_validation": {},
        "final_benchmark": {},
    }

    ext_path = "results/external_benchmark/external_benchmark_results.json"
    if os.path.exists(ext_path):
        with open(ext_path) as f:
            data = json.load(f)
        for ds_name, ds_result in data.get("results", {}).items():
            if "classifiers" in ds_result:
                summary["external_benchmarks"][ds_name] = {}
                for clf_name, clf_result in ds_result["classifiers"].items():
                    summary["external_benchmarks"][ds_name][clf_name] = clf_result.get("metrics", {})

    int_path = "results/benchmark_standardization/standardized_results.json"
    if os.path.exists(int_path):
        with open(int_path) as f:
            data = json.load(f)
        summary["internal_benchmarks"] = {
            "reference_baselines": data.get("reference_baselines", {}),
            "n_systems": len(data.get("systems", [])),
        }

    sig_path = "results/statistical_significance/significance_results.json"
    if os.path.exists(sig_path):
        with open(sig_path) as f:
            data = json.load(f)
        summary["statistical_significance"] = data.get("summary", {})

    repro_path = "results/reproducibility/reproducibility_results.json"
    if os.path.exists(repro_path):
        with open(repro_path) as f:
            data = json.load(f)
        for ds_name, ds_data in data.items():
            summary["reproducibility"][ds_name] = ds_data.get("overall_statistics", {})

    rob_path = "results/robustness_certification/robustness_certification_results.json"
    if os.path.exists(rob_path):
        with open(rob_path) as f:
            data = json.load(f)
        summary["robustness"] = data.get("summary", {})

    lit_path = "results/literature_comparison/literature_comparison_results.json"
    if os.path.exists(lit_path):
        with open(lit_path) as f:
            data = json.load(f)
        summary["literature_comparison"] = data.get("comparisons", {})

    arch_path = "results/architecture_integration/day50_architecture_validation.json"
    if os.path.exists(arch_path):
        with open(arch_path) as f:
            data = json.load(f)
        summary["architecture_validation"] = {
            "modules_validated": data.get("metadata", {}).get("modules_validated", 0),
            "checks_passed": data.get("metadata", {}).get("passed_checks", 0),
            "total_checks": data.get("metadata", {}).get("total_checks", 0),
        }

    bench_path = "results/benchmark_standardization/final_benchmark_results.json"
    if os.path.exists(bench_path):
        with open(bench_path) as f:
            data = json.load(f)
        summary["final_benchmark"] = {
            "module_results": data.get("summary_table", []),
        }

    cert_path = "results/statistical_significance/statistical_certification.json"
    if os.path.exists(cert_path):
        with open(cert_path) as f:
            data = json.load(f)
        repro = data.get("reproducibility", [])
        full_repro = data.get("full_integrated_reproducibility", {})
        summary["statistical_certification"] = {
            "n_pairs_tested": data.get("metadata", {}).get("n_module_pairs", 0),
            "reproducibility": {
                r["model"]: {"mean_auc": r["overall_mean_auc"], "stability": r["stability"]}
                for r in repro
            },
            "full_integrated": {
                "mean_auc": full_repro.get("overall_mean_auc", None),
                "stability": full_repro.get("stability", None),
            },
        }

    output_path = os.path.join(PACKAGE_DIR, "results", "publication_summary.json")
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"  Summary saved to {output_path}")

    return summary


def build_tables():
    logger.info("Building tables...")

    tables_dir = os.path.join(PACKAGE_DIR, "tables")

    copy_file(
        "results/external_benchmark/external_benchmark_report.md",
        tables_dir,
        "external_benchmark_table.md",
    )
    copy_file(
        "results/statistical_significance/significance_report.md",
        tables_dir,
        "significance_table.md",
    )
    copy_file(
        "results/literature_comparison/literature_comparison_report.md",
        tables_dir,
        "literature_comparison_table.md",
    )
    copy_file(
        "results/robustness_certification/certification_report.md",
        tables_dir,
        "robustness_table.md",
    )
    copy_file(
        "results/unified_comparison/unified_comparison_report.txt",
        tables_dir,
        "ablation_table.txt",
    )
    copy_file(
        "results/cross_dataset/generalization_report.txt",
        tables_dir,
        "generalization_table.txt",
    )
    copy_file(
        "results/benchmark_standardization/final_benchmark_report.md",
        tables_dir,
        "final_benchmark_table.md",
    )
    copy_file(
        "results/statistical_significance/statistical_certification_report.md",
        tables_dir,
        "statistical_certification_table.md",
    )
    copy_file(
        "results/architecture_integration/day50_architecture_validation_report.md",
        tables_dir,
        "architecture_validation_table.md",
    )


def build_docs():
    logger.info("Building docs...")

    docs_dir = os.path.join(PACKAGE_DIR, "docs")

    copy_file("docs/benchmark_protocol_v2.md", docs_dir)
    copy_file(
        "results/week7/reviewer_objections_report.md",
        docs_dir,
    )
    copy_file(
        "results/week6_summary/week6_final_summary.md",
        docs_dir,
    )
    copy_file(
        "results/verification_report.md",
        docs_dir,
    )
    copy_file(
        "results/project_checklist.md",
        docs_dir,
    )


def build_supplementary():
    logger.info("Building supplementary...")

    supp_dir = os.path.join(PACKAGE_DIR, "supplementary")

    copy_file(
        "results/failure_analysis/failure_case_report.md",
        supp_dir,
    )
    copy_file(
        "results/reliability/reliability_report.txt",
        supp_dir,
    )
    copy_file(
        "results/reproducibility/reproducibility_report.md",
        supp_dir if os.path.exists("results/reproducibility/reproducibility_report.md") else supp_dir,
    )


def build_manifest():
    logger.info("Building manifest...")

    manifest = {
        "package_name": "Quantum Coherence Modeling - Publication Evidence Package",
        "version": "1.0",
        "generated_at": datetime.now().isoformat(),
        "contents": {
            "tables": [],
            "docs": [],
            "results": [],
            "supplementary": [],
        },
    }

    for subdir in manifest["contents"]:
        dir_path = os.path.join(PACKAGE_DIR, subdir)
        if os.path.exists(dir_path):
            for f in sorted(os.listdir(dir_path)):
                if os.path.isfile(os.path.join(dir_path, f)):
                    manifest["contents"][subdir].append(f)

    manifest_path = os.path.join(PACKAGE_DIR, "MANIFEST.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"  Manifest saved to {manifest_path}")


def build_week8_artifacts():
    logger.info("Building Week 8 artifacts...")

    tables_dir = os.path.join(PACKAGE_DIR, "tables")
    docs_dir = os.path.join(PACKAGE_DIR, "docs")
    supp_dir = os.path.join(PACKAGE_DIR, "supplementary")
    fig_dir = os.path.join(PACKAGE_DIR, "figures")

    copy_file("week-8/day52_explanation_report.pdf", docs_dir)
    copy_file("week-8/day52_explainability_results.csv", supp_dir)
    copy_file("week-8/prediction_summary.json", supp_dir)
    copy_file("week-8/day50_system_report.json", supp_dir, "day50_system_report.json")
    copy_file("week-8/day51_optimization_report.json", supp_dir, "day51_optimization_report.json")
    copy_file("week-8/day50_full_predictions.csv", supp_dir, "day50_full_predictions.csv")
    copy_file("week-8/day51_optimized_predictions.csv", supp_dir, "day51_optimized_predictions.csv")

    copy_file("week-8/shared/final_ablation_summary.csv", tables_dir)
    copy_file("week-8/shared/final_model_comparison.csv", tables_dir)
    copy_file("week-8/shared/final_statistics.csv", supp_dir)
    copy_file("week-8/shared/final_feature_importance.csv", supp_dir)
    copy_file("week-8/shared/final_results_summary.csv", supp_dir)
    copy_file("week-8/shared/explainability_results.csv", supp_dir, "shared_explainability_results.csv")
    copy_file("week-8/shared/attention_analysis.csv", supp_dir)
    copy_file("week-8/shared/propagation_analysis.csv", supp_dir)
    copy_file("week-8/shared/hybrid_prediction_results.csv", supp_dir)
    copy_file("week-8/shared/hybrid_quantum_model.pkl", supp_dir)
    copy_file("week-8/shared/hybrid_scaler.pkl", supp_dir)

    vis_dir = os.path.join(fig_dir, "visualization_images")
    os.makedirs(vis_dir, exist_ok=True)
    for img in ["feature_scores.png", "confusion_matrix.png", "model_performance.png", "shap_bar_top15.png"]:
        copy_file(f"week-8/shared/visualization_images/{img}", vis_dir)

    copy_file("data/features/graph_topology_features.csv", supp_dir)
    copy_file("publications/evidence_package/supplementary/graph_validation_results.csv", supp_dir)
    copy_file("publications/evidence_package/supplementary/community_evolution.csv", supp_dir)


def main():
    logger.info("=" * 60)
    logger.info("Building Publication Evidence Package")
    logger.info("=" * 60)

    ensure_dirs()

    build_results_summary()
    build_tables()
    build_docs()
    build_supplementary()
    build_week8_artifacts()
    build_manifest()

    logger.info("")
    logger.info("Package structure:")
    for root, dirs, files in os.walk(PACKAGE_DIR):
        level = root.replace(PACKAGE_DIR, "").count(os.sep)
        indent = " " * 2 * level
        logger.info(f"{indent}{os.path.basename(root)}/")
        subindent = " " * 2 * (level + 1)
        for file in files:
            logger.info(f"{subindent}{file}")

    logger.info("")
    logger.info(f"Publication evidence package built at: {PACKAGE_DIR}/")


if __name__ == "__main__":
    main()
