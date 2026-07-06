#!/usr/bin/env python3
"""
Run External Benchmark Evaluation

Evaluates coherence prediction on external benchmarks:
- BSOarxiv, BSOwiki, BSOrocstory, DCwiki, DCchat (DiscoEval, raw sentences)
- GCDC (pre-computed features, multi-domain)

Uses 7 baseline features + optional extra features from CSV.

Usage:
    python scripts/run_external_benchmark.py
    python scripts/run_external_benchmark.py --extra-features path/to/features.csv
    python scripts/run_external_benchmark.py --datasets BSOarxiv BSOwiki GCDC
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.external_benchmark_eval import (
    ExternalBenchmarkEvaluator,
    run_external_benchmark,
    generate_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/external_benchmark/run.log"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run external benchmark evaluation on DiscoEval datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to evaluate (default: all). "
        "Options: BSOarxiv, BSOwiki, BSOrocstory, DCwiki, DCchat, GCDC",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=["LR", "RF"],
        help="Classifiers to evaluate (default: LR RF)",
    )
    parser.add_argument(
        "--extra-features",
        type=str,
        default=None,
        help="Path to CSV with additional features to merge",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/external_benchmark",
        help="Output directory (default: results/external_benchmark)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence transformer model (default: all-MiniLM-L6-v2)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("External Benchmark Evaluation")
    logger.info("=" * 60)
    logger.info(f"Datasets: {args.datasets or 'all'}")
    logger.info(f"Classifiers: {args.classifiers}")
    logger.info(f"Split: {args.split}")
    logger.info(f"Extra features: {args.extra_features or 'none'}")
    logger.info(f"Output: {args.output_dir}")
    logger.info("")

    evaluator = ExternalBenchmarkEvaluator(
        model_name=args.model_name,
        random_state=42,
    )

    results = evaluator.evaluate_all(
        dataset_names=args.datasets,
        split=args.split,
        classifier_names=args.classifiers,
        extra_features_csv=args.extra_features,
    )

    json_path = os.path.join(args.output_dir, "external_benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {json_path}")

    report = generate_report(results)
    md_path = os.path.join(args.output_dir, "external_benchmark_report.md")
    with open(md_path, "w") as f:
        f.write(report)
    logger.info(f"Report saved to {md_path}")

    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for ds_name, ds_info in results.get("summary", {}).get("datasets", {}).items():
        if "status" in ds_info:
            logger.info(f"  {ds_name}: {ds_info['status']}")
            continue
        lr = ds_info.get("LR", {})
        rf = ds_info.get("RF", {})
        lr_auc = f"{lr.get('auc', 0):.4f}" if lr else "N/A"
        rf_auc = f"{rf.get('auc', 0):.4f}" if rf else "N/A"
        logger.info(f"  {ds_name}: LR AUC={lr_auc}, RF AUC={rf_auc}")

    logger.info("")
    logger.info("Done.")


if __name__ == "__main__":
    main()
