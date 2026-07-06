"""
Feature Benchmark Runner

Runs comprehensive feature benchmark to evaluate graph features
for coherence prediction. Compares Baseline, Graph-Advanced, and
Graph-Structural feature sets.
"""

import os
import sys
import json
import logging
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.feature_benchmark import FeatureBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/feature_benchmark"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FEATURE BENCHMARK - Day 30")
    logger.info("=" * 60)

    t_start = time.time()

    benchmark = FeatureBenchmark(random_state=42)

    try:
        results = benchmark.run_full_benchmark(
            pipeline_csv="data/features/pipeline_scores_with_entropy.csv",
            graph_advanced_csv="bhaskar_graph_features.csv",
            graph_structural_csv="data/features/graph_scores.csv",
        )

        report = benchmark.generate_report(
            results, output_path=os.path.join(OUTPUT_DIR, "benchmark_summary.txt")
        )
        print(report)

        with open(os.path.join(OUTPUT_DIR, "individual_analysis.json"), "w") as f:
            json.dump(results["individual_analysis"], f, indent=2)

        with open(os.path.join(OUTPUT_DIR, "set_comparison.json"), "w") as f:
            json.dump(results["set_comparison"], f, indent=2)

        with open(os.path.join(OUTPUT_DIR, "ablation_study.json"), "w") as f:
            json.dump(results["ablation_study"], f, indent=2)

        with open(os.path.join(OUTPUT_DIR, "rankings.json"), "w") as f:
            json.dump(
                {
                    "auc_ranking": results["auc_ranking"],
                    "cohens_d_ranking": results["cohens_d_ranking"],
                    "spearman_ranking": results["spearman_ranking"],
                },
                f,
                indent=2,
            )

        with open(os.path.join(OUTPUT_DIR, "benchmark_results.json"), "w") as f:
            json.dump(results["metadata"], f, indent=2)

        logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        raise

    elapsed = time.time() - t_start
    logger.info(f"\nBenchmark completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
