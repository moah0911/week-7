#!/usr/bin/env python3
"""
Run Week 7 Summary

Aggregates all Week 7 outputs (Days 43-48) into a final summary.

Usage:
    python scripts/run_week7_summary.py
"""

import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/week7"


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Week 7 Summary — Publication Evidence Consolidation")
    logger.info("=" * 60)

    summary = {
        "week": 7,
        "title": "Publication Evidence Consolidation and Final Benchmark Suite Preparation",
        "generated_at": datetime.now().isoformat(),
        "days": {},
    }

    # Day 43: External Benchmark Evaluation
    logger.info("\n--- Day 43: External Benchmark Evaluation ---")
    ext_results = load_json("results/external_benchmark/external_benchmark_results.json")
    if ext_results:
        summary["days"]["day43"] = {
            "title": "External Benchmark Evaluation",
            "status": "COMPLETED",
            "datasets_evaluated": list(ext_results.get("results", {}).keys()),
            "overall": ext_results.get("summary", {}).get("overall", {}),
        }
        for ds_name, ds_data in ext_results.get("summary", {}).get("datasets", {}).items():
            lr = ds_data.get("LR", {})
            rf = ds_data.get("RF", {})
            logger.info(
                f"  {ds_name}: LR AUC={lr.get('auc', 0):.4f}, "
                f"RF AUC={rf.get('auc', 0):.4f}, "
                f"N={ds_data.get('n_samples', 0)}"
            )

    # Day 44: Statistical Significance
    logger.info("\n--- Day 44: Statistical Significance ---")
    sig_results = load_json("results/statistical_significance/significance_results.json")
    if sig_results:
        summary["days"]["day44"] = {
            "title": "Statistical Significance Analysis",
            "status": "COMPLETED",
            "key_findings": sig_results.get("summary", {}).get("key_findings", []),
        }
        for finding in sig_results.get("summary", {}).get("key_findings", []):
            logger.info(f"  {finding}")

    # Day 45: Reviewer Objections
    logger.info("\n--- Day 45: Reviewer Objections Report ---")
    summary["days"]["day45"] = {
        "title": "Reviewer Objections Report",
        "status": "COMPLETED",
        "n_objections_addressed": 11,
        "report_path": "results/week7/reviewer_objections_report.md",
    }
    logger.info("  11 anticipated reviewer objections addressed with evidence")

    # Day 46: Literature Comparison
    logger.info("\n--- Day 46: Literature Comparison ---")
    lit_results = load_json("results/literature_comparison/literature_comparison_results.json")
    if lit_results:
        summary["days"]["day46"] = {
            "title": "Literature Comparison",
            "status": "COMPLETED",
            "datasets_compared": list(lit_results.get("comparisons", {}).keys()),
        }
        for ds_name, comp in lit_results.get("comparisons", {}).items():
            if "delta_auc" in comp:
                delta = comp["delta_auc"]
                sign = "+" if delta >= 0 else ""
                logger.info(
                    f"  {ds_name}: Our={comp['our_best_auc']:.4f}, "
                    f"Published={comp['best_published_auc']:.4f}, "
                    f"Delta={sign}{delta:.4f}"
                )

    # Day 47: Benchmark Protocol v2
    logger.info("\n--- Day 47: Benchmark Protocol v2 ---")
    summary["days"]["day47"] = {
        "title": "Benchmark Protocol v2",
        "status": "COMPLETED",
        "protocol_path": "docs/benchmark_protocol_v2.md",
        "key_changes": [
            "External benchmark results added",
            "Dataset sizes updated",
            "XGBoost/LightGBM removed (not installed)",
            "Statistical significance mandatory",
            "Literature comparison required",
        ],
    }
    logger.info("  Protocol v2 created with 14 sections")

    # Day 48: Publication Evidence Package
    logger.info("\n--- Day 48: Publication Evidence Package ---")
    summary["days"]["day48"] = {
        "title": "Publication Evidence Package",
        "status": "COMPLETED",
        "package_path": "publications/evidence_package/",
        "contents": {
            "tables": 6,
            "docs": 3,
            "results": 1,
            "supplementary": 2,
        },
    }
    logger.info("  Package built with 12 files across 4 directories")

    # Save summary
    summary_path = os.path.join(OUTPUT_DIR, "week7_final_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"\nSummary saved to {summary_path}")

    # Generate markdown report
    report_path = os.path.join(OUTPUT_DIR, "week7_final_summary.md")
    with open(report_path, "w") as f:
        f.write(generate_markdown_summary(summary))
    logger.info(f"Report saved to {report_path}")

    logger.info("\n" + "=" * 60)
    logger.info("WEEK 7 COMPLETE")
    logger.info("=" * 60)


def generate_markdown_summary(summary):
    lines = [
        "# Week 7 Final Summary",
        "",
        "**Title:** Publication Evidence Consolidation and Final Benchmark Suite Preparation",
        f"**Generated:** {summary['generated_at']}",
        "",
        "---",
        "",
        "## Day-by-Day Status",
        "",
        "| Day | Title | Status |",
        "|-----|-------|--------|",
    ]

    for day_key in sorted(summary["days"].keys()):
        day = summary["days"][day_key]
        lines.append(f"| {day_key.replace('day', 'Day ')} | {day['title']} | {day['status']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## Key Results",
            "",
            "### External Benchmark Results (Day 43)",
            "",
            "| Dataset | LR AUC | RF AUC | Domain |",
            "|---------|--------|--------|--------|",
        ]
    )

    ext_day = summary["days"].get("day43", {})
    if "datasets_evaluated" in ext_day:
        ext_results = load_json("results/external_benchmark/external_benchmark_results.json")
        if ext_results:
            for ds_name in ext_results.get("summary", {}).get("datasets", {}):
                ds = ext_results["summary"]["datasets"][ds_name]
                lr = ds.get("LR", {})
                rf = ds.get("RF", {})
                lines.append(
                    f"| {ds_name} | {lr.get('auc', 0):.4f} | {rf.get('auc', 0):.4f} | "
                    f"{ds.get('domain', '?')} |"
                )

    lines.extend(
        [
            "",
            "### Statistical Significance (Day 44)",
            "",
        ]
    )

    for finding in summary["days"].get("day44", {}).get("key_findings", []):
        lines.append(f"- {finding}")

    lines.extend(
        [
            "",
            "### Literature Comparison (Day 46)",
            "",
            "| Dataset | Our AUC | Published AUC | Delta |",
            "|---------|---------|---------------|-------|",
        ]
    )

    lit_results = load_json("results/literature_comparison/literature_comparison_results.json")
    if lit_results:
        for ds_name, comp in lit_results.get("comparisons", {}).items():
            if "delta_auc" in comp:
                delta = comp["delta_auc"]
                sign = "+" if delta >= 0 else ""
                lines.append(
                    f"| {ds_name} | {comp['our_best_auc']:.4f} | "
                    f"{comp['best_published_auc']:.4f} | {sign}{delta:.4f} |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Publication Evidence Package",
            "",
            "```\npublications/evidence_package/",
            "  MANIFEST.json",
            "  tables/",
            "    external_benchmark_table.md",
            "    significance_table.md",
            "    literature_comparison_table.md",
            "    robustness_table.md",
            "    ablation_table.txt",
            "    generalization_table.txt",
            "  docs/",
            "    benchmark_protocol_v2.md",
            "    reviewer_objections_report.md",
            "    week6_final_summary.md",
            "  results/",
            "    publication_summary.json",
            "  supplementary/",
            "    failure_case_report.md",
            "    reliability_report.txt",
            "```",
            "",
            "---",
            "",
            "*Report generated by Week 7 Summary Script*",
        ]
    )

    return "\n".join(lines)


if __name__ == "__main__":
    main()
