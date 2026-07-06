"""
Prediction Reliability Analysis Runner

Runs reliability analysis on multiple datasets:
- ROCStories
- DCwiki
- DCchat

Outputs:
- results/reliability/reliability_report.txt
- results/reliability/reliability_results.json
"""

import os
import sys
import json
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.feature_extractor import CoherenceFeatureExtractor
from src.cross_dataset_evaluation import CrossDatasetEvaluator
from src.reliability_analysis import ReliabilityBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/reliability"


def load_and_extract_features(
    evaluator: CrossDatasetEvaluator,
    dataset_name: str,
    split: str,
    task: str = None,
    max_examples: int = 500,
):
    examples = evaluator.load_dataset(dataset_name, split, task, max_examples)
    X, y, feature_names = evaluator.extract_features(examples)
    return X, y, feature_names


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PREDICTION RELIABILITY ANALYSIS - Day 32")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        evaluator = CrossDatasetEvaluator(
            model_name="all-MiniLM-L6-v2",
            batch_size=32,
            random_state=42,
        )

        benchmark = ReliabilityBenchmark(n_bins=10, random_state=42)

        max_examples = 500

        datasets = [
            ("rocstories", "test", None, "ROCStories"),
            ("discoeval", "test", "DCwiki", "DCwiki"),
            ("discoeval", "test", "DCchat", "DCchat"),
        ]

        all_results = []
        for ds_name, split, task, display_name in datasets:
            logger.info(f"\nProcessing {display_name}...")
            X, y, feature_names = load_and_extract_features(
                evaluator, ds_name, split, task, max_examples
            )
            logger.info(f"  Loaded {len(y)} examples, {X.shape[1]} features")

            result = benchmark.run_dataset_analysis(
                X, y, feature_names, dataset_name=display_name
            )
            all_results.append(result)

        report = benchmark.generate_report(
            all_results,
            output_path=os.path.join(OUTPUT_DIR, "reliability_report.txt"),
        )
        print(report)

        serializable_results = []
        for result in all_results:
            if "error" in result:
                serializable_results.append({"dataset": result.get("dataset"), "error": result["error"]})
                continue

            serializable = {
                "dataset": result["dataset"],
                "n_samples": result["n_samples"],
                "n_features": result["n_features"],
                "main_classifier": result["main_classifier"],
                "metrics": result["metrics"],
                "consistency": result["consistency"],
            }
            serializable_results.append(serializable)

        with open(os.path.join(OUTPUT_DIR, "reliability_results.json"), "w") as f:
            json.dump(serializable_results, f, indent=2, default=str)

        logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise

    elapsed = time.time() - t_start
    logger.info(f"\nAnalysis completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
