"""
Unified Feature Comparison Runner
=================================
Compares Baseline vs Graph features for coherence prediction.
Analyzes feature contributions, synergy, and redundancy.

Uses week-5/ data files:
- pipeline_scores_with_entropy.csv (baseline + entropy features)
- graph_features_with_label_final.csv (Bhaskar's graph features)
- day27_final_paper_results.csv (SBERT baseline reference)
- day29_fusion_results.csv (fusion experiment results)
- day29_feature_importance.csv (feature importance rankings)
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

from src.unified_feature_comparison import UnifiedComparisonPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/unified_comparison"

BASELINE_FEATURES = [
    "coherence_score",
    "neighbor_score",
    "von_neumann_entropy",
    "interaction_entropy",
]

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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("UNIFIED FEATURE COMPARISON - Day 34")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        df_pipeline = pd.read_csv("archive/week-5/pipeline_scores_with_entropy.csv")
        df_graph = pd.read_csv("archive/week-5/graph_features_with_label_final.csv")
        logger.info(f"Loaded pipeline: {len(df_pipeline)} rows, graph: {len(df_graph)} rows")

        common_ids = set(df_pipeline["story_id"]) & set(df_graph["story_id"])
        logger.info(f"Common story_ids: {len(common_ids)}")

        if len(common_ids) < 10:
            logger.error("Not enough common story_ids for comparison")
            return

        merged = pd.merge(
            df_pipeline[df_pipeline["story_id"].isin(common_ids)],
            df_graph[df_graph["story_id"].isin(common_ids)],
            on="story_id",
        )
        logger.info(f"Merged dataset: {len(merged)} rows")

        if "label_x" in merged.columns:
            merged["label"] = merged["label_x"]
        elif "label" not in merged.columns:
            logger.error("No label column found after merge")
            return

        valid_baseline = [f for f in BASELINE_FEATURES if f in merged.columns]
        valid_graph = [f for f in GRAPH_FEATURES if f in merged.columns]

        logger.info(f"Baseline features: {valid_baseline}")
        logger.info(f"Graph features: {valid_graph}")

        feature_sets = {
            "Baseline": merged[valid_baseline],
            "Graph": merged[valid_graph],
            "Combined": merged[valid_baseline + valid_graph],
        }
        labels = merged["label"]

        logger.info(f"Labels distribution: {labels.value_counts().to_dict()}")

        pipeline = UnifiedComparisonPipeline(feature_sets, labels)
        logger.info("Running full comparison...")
        results = pipeline.run_full_comparison()

        report = pipeline.generate_report(results)
        print(report)

        report_path = os.path.join(OUTPUT_DIR, "unified_comparison_report.txt")
        with open(report_path, "w") as f:
            f.write(report)
        logger.info(f"Report saved to {report_path}")

        serializable = {
            "metadata": {
                "n_samples": len(labels),
                "n_coherent": int(labels.sum()),
                "n_incoherent": int((1 - labels).sum()),
                "baseline_features": valid_baseline,
                "graph_features": valid_graph,
                "timestamp": datetime.now().isoformat(),
            },
            "benchmark_results": results["benchmark_results"],
            "synergy_results": results["synergy_results"],
            "correlation_summaries": results["correlation_summaries"],
        }
        json_path = os.path.join(OUTPUT_DIR, "unified_comparison_results.json")
        with open(json_path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        logger.info(f"JSON results saved to {json_path}")

        contribution_path = os.path.join(OUTPUT_DIR, "contribution_analyses.json")
        with open(contribution_path, "w") as f:
            json.dump(results["contribution_analyses"], f, indent=2, default=str)
        logger.info(f"Contribution analyses saved to {contribution_path}")

        sbert_path = "archive/week-5/day27_final_paper_results (1).csv"
        if os.path.exists(sbert_path):
            df_sbert = pd.read_csv(sbert_path)
            logger.info(f"SBERT reference rows: {len(df_sbert)}")
            sbert_out = os.path.join(OUTPUT_DIR, "sbert_reference.json")
            df_sbert.to_json(sbert_out, orient="records", indent=2)
            logger.info(f"SBERT reference saved to {sbert_out}")

        fusion_path = "archive/week-5/day29_fusion_results.csv"
        if os.path.exists(fusion_path):
            df_fusion = pd.read_csv(fusion_path)
            logger.info(f"Fusion results rows: {len(df_fusion)}")
            fusion_out = os.path.join(OUTPUT_DIR, "fusion_results.json")
            df_fusion.to_json(fusion_out, orient="records", indent=2)
            logger.info(f"Fusion results saved to {fusion_out}")

        importance_path = "archive/week-5/day29_feature_importance.csv"
        if os.path.exists(importance_path):
            df_importance = pd.read_csv(importance_path)
            logger.info(f"Feature importance rows: {len(df_importance)}")
            importance_out = os.path.join(OUTPUT_DIR, "feature_importance.json")
            df_importance.to_json(importance_out, orient="records", indent=2)
            logger.info(f"Feature importance saved to {importance_out}")

        logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        raise

    elapsed = time.time() - t_start
    logger.info(f"\nComparison completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
