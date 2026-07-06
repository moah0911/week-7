"""
Graph Feature Benchmark Runner (Final CSV)
==========================================
Evaluates each of Bhaskar's 11 graph features individually for:
- ROC-AUC (5-fold CV Logistic Regression)
- Cohen's d (effect size)
- Spearman r (rank correlation)

Uses graph_features_with_label_final.csv.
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

GRAPH_FEATURES = [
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

CATEGORY_MAPPING = {
    "coherence": ["graph_coherence_score"],
    "spectral": ["spectral_entropy", "fiedler_value"],
    "semantic": ["contradiction_score", "topic_velocity"],
    "density": ["graph_density"],
    "centrality": ["pagerank_max"],
    "community": ["communities", "modularity"],
    "structural": ["avg_shortest_path"],
    "fragmentation": ["fragmentation"],
}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("GRAPH FEATURE BENCHMARK - Final (graph_features_with_label_final.csv)")
    logger.info("=" * 60)

    t_start = time.time()

    csv_path = "archive/week-5/graph_features_with_label_final.csv"
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} examples from {csv_path}")

    y = df["label"].values.astype(np.int64)
    logger.info(f"Label distribution: coherent={int(y.sum())}, incoherent={int((1-y).sum())}")

    valid_features = [f for f in GRAPH_FEATURES if f in df.columns]
    logger.info(f"Valid features: {len(valid_features)}")
    logger.info(f"Features: {valid_features}")

    X = df[valid_features].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    benchmark = GraphFeatureBenchmark(random_state=42)
    results = benchmark.run_single_feature_benchmark(X, y, valid_features)
    category_results = benchmark.run_category_benchmark(X, y, valid_features, CATEGORY_MAPPING)

    full_results = {
        "metadata": {
            "n_samples": len(y),
            "n_coherent": int(y.sum()),
            "n_incoherent": int((1 - y).sum()),
            "n_features": len(valid_features),
            "feature_names": valid_features,
            "source_csv": csv_path,
            "timestamp": datetime.now().isoformat(),
        },
        "single_feature_results": results,
        "category_results": category_results,
        "redundant_features": [],
    }

    report = benchmark.generate_report(full_results, output_path=os.path.join(OUTPUT_DIR, "benchmark_final.txt"))
    print(report)

    with open(os.path.join(OUTPUT_DIR, "feature_rankings_final.json"), "w") as f:
        ranking_data = {
            "auc_ranking": results["auc_ranking"],
            "spearman_ranking": results["spearman_ranking"],
            "final_ranking": results["final_ranking"],
        }
        json.dump(ranking_data, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "category_results_final.json"), "w") as f:
        json.dump(category_results, f, indent=2, default=str)

    eval_results = results.get("evaluation_results", {})
    individual_summary = []
    for name in valid_features:
        r = eval_results.get(name, {})
        individual_summary.append({
            "feature": name,
            "roc_auc": r.get("roc_auc", 0.5),
            "cohens_d": r.get("cohens_d", 0.0),
            "spearman_r": r.get("spearman", 0.0),
            "f1_score": r.get("f1_score", 0.0),
            "accuracy": r.get("accuracy", 0.5),
        })
    individual_summary.sort(key=lambda x: x["roc_auc"], reverse=True)

    with open(os.path.join(OUTPUT_DIR, "individual_feature_results_final.json"), "w") as f:
        json.dump(individual_summary, f, indent=2)

    corr_matrix = benchmark.correlation_analyzer.compute_correlation_matrix(X, valid_features)
    corr_matrix.to_csv(os.path.join(OUTPUT_DIR, "correlation_matrix_final.csv"))

    logger.info(f"\nAll results saved to {OUTPUT_DIR}/")
    elapsed = time.time() - t_start
    logger.info(f"Benchmark completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
