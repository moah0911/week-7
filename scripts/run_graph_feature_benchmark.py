"""
Graph Feature Benchmark Runner

Runs comprehensive graph feature benchmark to evaluate which graph signals
matter for coherence prediction. Uses Bhaskar's integrated feature set:
- graph_coherence_score, spectral_entropy, fiedler_value
- contradiction_score, topic_velocity
- graph_density, pagerank_max
- communities, avg_shortest_path, modularity, fragmentation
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

from src.graph_feature_benchmark import GraphFeatureBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/graph_feature_benchmark"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("GRAPH FEATURE BENCHMARK - Day 30 (Bhaskar's Feature Set)")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        df = pd.read_csv("data/features/bhaskar_graph_features_v2.csv")
        logger.info(f"Loaded {len(df)} examples from data/features/bhaskar_graph_features_v2.csv")

        feature_cols = [
            "graph_coherence_score",
            "spectral_entropy",
            "fiedler_value",
            "contradiction_score",
            "topic_velocity",
            "graph_density",
            "pagerank_max",
            "communities",
            "avg_shortest_path",
            "modularity",
            "fragmentation",
        ]

        benchmark = GraphFeatureBenchmark(random_state=42)

        X = df[feature_cols].values.astype(np.float64)
        y = df["label"].values.astype(np.int64)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        logger.info(f"Feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Features: {feature_cols}")

        category_mapping = {
            "coherence": ["graph_coherence_score"],
            "spectral": ["spectral_entropy", "fiedler_value"],
            "semantic": ["contradiction_score", "topic_velocity"],
            "density": ["graph_density"],
            "centrality": ["pagerank_max"],
            "community": ["communities", "modularity"],
            "structural": ["avg_shortest_path"],
            "fragmentation": ["fragmentation"],
        }

        results = benchmark.run_single_feature_benchmark(X, y, feature_cols)
        category_results = benchmark.run_category_benchmark(X, y, feature_cols, category_mapping)

        report = benchmark.generate_report(
            {
                "metadata": {
                    "n_samples": len(y),
                    "n_coherent": int(y.sum()),
                    "n_incoherent": int((1 - y).sum()),
                    "n_features": len(feature_cols),
                    "feature_names": feature_cols,
                },
                "single_feature_results": results,
                "category_results": category_results,
                "redundant_features": [],
            },
            output_path=os.path.join(OUTPUT_DIR, "benchmark_bhaskar.txt"),
        )
        print(report)

        with open(os.path.join(OUTPUT_DIR, "feature_rankings_bhaskar.json"), "w") as f:
            ranking_data = {
                "auc_ranking": results["auc_ranking"],
                "spearman_ranking": results["spearman_ranking"],
                "final_ranking": results["final_ranking"],
            }
            json.dump(ranking_data, f, indent=2)

        with open(os.path.join(OUTPUT_DIR, "category_results_bhaskar.json"), "w") as f:
            json.dump(category_results, f, indent=2, default=str)

        corr_matrix = benchmark.correlation_analyzer.compute_correlation_matrix(X, feature_cols)
        corr_matrix.to_csv(os.path.join(OUTPUT_DIR, "correlation_matrix_bhaskar.csv"))

        with open(os.path.join(OUTPUT_DIR, "benchmark_bhaskar.json"), "w") as f:
            serializable = {
                "metadata": {
                    "n_samples": len(y),
                    "n_coherent": int(y.sum()),
                    "n_incoherent": int((1 - y).sum()),
                    "n_features": len(feature_cols),
                    "feature_names": feature_cols,
                },
                "category_results": category_results,
            }
            json.dump(serializable, f, indent=2, default=str)

        logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        raise

    elapsed = time.time() - t_start
    logger.info(f"\nBenchmark completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
