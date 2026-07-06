#!/usr/bin/env python3
"""
Benchmark Standardization Runner - Day 36

Loads reference results from Shubhanshu's files, validates against protocol,
and generates compliance report and standardized results.

Inputs:
- week-6/master_results.json - Full consolidated results
- week-6/day29_fusion_results.csv - Official benchmark results

Outputs:
- results/benchmark_standardization/compliance_report.md
- results/benchmark_standardization/standardized_results.json
"""

import os
import sys
import json
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.benchmark_standardization import BenchmarkStandardization, load_and_validate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/benchmark_standardization"


def main():
    """Run benchmark standardization."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("BENCHMARK STANDARDIZATION - Day 36")
    logger.info("=" * 60)

    t_start = time.time()

    # File paths
    master_json_path = "archive/week-6/master_results.json"
    fusion_csv_path = "archive/week-6/day29_fusion_results.csv"

    # Check files exist
    if not os.path.exists(master_json_path):
        logger.error(f"Master results not found: {master_json_path}")
        return
    if not os.path.exists(fusion_csv_path):
        logger.error(f"Fusion results not found: {fusion_csv_path}")
        return

    logger.info(f"Loading master results from: {master_json_path}")
    logger.info(f"Loading fusion results from: {fusion_csv_path}")

    # Initialize standardizer
    standardizer = BenchmarkStandardization(protocol_version="v1")

    # Load reference results
    logger.info("\nLoading reference results...")
    reference = standardizer.load_reference_results(master_json_path, fusion_csv_path)
    fusion_results = reference["fusion_results"]
    master_results = reference["master_results"]

    logger.info(f"  Loaded {len(fusion_results)} system configurations")
    logger.info(f"  Best AUC: {reference['fusion_summary']['best_auc']:.4f}")
    logger.info(f"  Best F1: {reference['fusion_summary']['best_f1']:.4f}")

    # Validate all systems
    logger.info("\nValidating all systems against protocol...")
    validation_summary = standardizer.validate_all_systems(fusion_results)
    logger.info(f"  Total systems: {validation_summary['n_systems']}")
    logger.info(f"  Compliant systems: {validation_summary['n_compliant']}")
    logger.info(f"  Total warnings: {validation_summary['n_warnings']}")
    logger.info(f"  Total errors: {validation_summary['n_errors']}")

    # Print validation details
    logger.info("\nValidation Details:")
    for config, validation in validation_summary["validations"].items():
        status = "PASS" if validation["compliant"] else "FAIL"
        warnings = len(validation["warnings"])
        errors = len(validation["errors"])
        logger.info(f"  [{status}] {config}: {errors} errors, {warnings} warnings")

        if validation["warnings"]:
            for warning in validation["warnings"]:
                logger.warning(f"    - {warning}")
        if validation["errors"]:
            for error in validation["errors"]:
                logger.error(f"    - {error}")

    # Generate compliance report
    logger.info("\nGenerating compliance report...")
    compliance_report = standardizer.generate_compliance_report(fusion_results, master_results)

    report_path = os.path.join(OUTPUT_DIR, "compliance_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(compliance_report)
    logger.info(f"  Compliance report saved to: {report_path}")

    # Generate standardized JSON
    logger.info("\nGenerating standardized results...")
    standardized = standardizer.generate_standardized_json(fusion_results, master_results)

    json_path = os.path.join(OUTPUT_DIR, "standardized_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(standardized, f, indent=2, default=str)
    logger.info(f"  Standardized results saved to: {json_path}")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)

    best_system = standardized["best_system"]
    logger.info(f"Best System: {best_system['config']}")
    logger.info(f"  ROC-AUC: {best_system['roc_auc']:.4f}")
    logger.info(f"  F1: {best_system['f1_score']:.4f}")
    logger.info(f"  Features: {best_system['n_features']}")

    logger.info("\nImprovements Over Baselines:")
    for name, imp in standardized["improvements"].items():
        logger.info(f"  {name}:")
        logger.info(f"    AUC improvement: {imp['auc_improvement']:+.4f}")
        logger.info(f"    F1 improvement: {imp['f1_improvement']:+.4f}")

    # Print protocol compliance
    logger.info("\nProtocol Compliance:")
    logger.info(f"  Benchmark setup: 1,000 paragraphs, 5-fold CV")
    logger.info(f"  Primary metrics: ROC-AUC, F1-Score")
    logger.info(f"  Entity grid baseline: AUC={standardizer.baselines['entity_grid']['roc_auc']:.4f}")
    logger.info(f"  Full fusion target: AUC=1.0000")

    elapsed = time.time() - t_start
    logger.info(f"\nCompleted in {elapsed:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
