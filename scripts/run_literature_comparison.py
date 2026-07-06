#!/usr/bin/env python3
"""
Run Literature Comparison

Compares project results against published baselines from the literature
on DiscoEval and internal benchmarks.

Usage:
    python scripts/run_literature_comparison.py
"""

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.literature_comparison import LiteratureComparator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/literature_comparison"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Literature Comparison")
    logger.info("=" * 60)

    comparator = LiteratureComparator()

    external_path = "results/external_benchmark/external_benchmark_results.json"
    internal_path = "results/benchmark_standardization/standardized_results.json"

    our_results = {}

    if os.path.exists(external_path):
        logger.info("Loading external benchmark results...")
        external_results = comparator.load_our_results(external_path)
        our_results.update(external_results)
    else:
        logger.warning(f"External results not found: {external_path}")

    if os.path.exists(internal_path):
        logger.info("Loading internal benchmark results...")
        internal_results = comparator.load_our_results(internal_path)
        our_results.update(internal_results)
    else:
        logger.warning(f"Internal results not found: {internal_path}")

    if not our_results:
        logger.error("No results found to compare")
        return

    logger.info(f"Loaded results for datasets: {list(our_results.keys())}")

    report = comparator.generate_full_report(our_results, OUTPUT_DIR)

    logger.info(f"Report saved to {OUTPUT_DIR}/literature_comparison_report.md")
    logger.info(f"Results saved to {OUTPUT_DIR}/literature_comparison_results.json")

    logger.info("")
    logger.info("COMPARISON SUMMARY:")
    for line in report.split("\n"):
        if line.startswith("|") and "Delta" not in line and "----" not in line and "Dataset" not in line:
            logger.info(f"  {line}")


if __name__ == "__main__":
    main()
