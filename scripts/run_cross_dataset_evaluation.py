"""
Cross-Dataset Generalization Evaluation Runner

Runs cross-dataset experiments as specified in Day 31:
- Train on ROCStories, evaluate on DCwiki, DCchat
- Train on DCwiki, evaluate on ROCStories
- Train on DCchat, evaluate on ROCStories

Outputs:
- results/cross_dataset/generalization_report.txt
- results/cross_dataset/generalization_results.json
"""

import os
import sys
import json
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cross_dataset_evaluation import CrossDatasetBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/cross_dataset"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("CROSS-DATASET GENERALIZATION EVALUATION - Day 31")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        benchmark = CrossDatasetBenchmark(
            model_name="all-MiniLM-L6-v2",
            batch_size=32,
            random_state=42,
        )

        max_examples = 500

        logger.info(f"Max examples per dataset: {max_examples}")
        logger.info("Running cross-dataset experiments...")

        results = benchmark.run_all_experiments(
            max_examples_per_dataset=max_examples,
            classifier_name="logistic_regression",
        )

        report = benchmark.generate_report(
            results,
            output_path=os.path.join(OUTPUT_DIR, "generalization_report.txt"),
        )
        print(report)

        serializable_results = {}
        for name, result in results.items():
            serializable = {
                "source": result["source"],
                "target": result["target"],
                "source_result": {
                    "train_metrics": result["source_result"]["train_metrics"],
                    "test_metrics": result["source_result"]["test_metrics"],
                    "classifier_name": result["source_result"]["classifier_name"],
                },
                "target_result": {
                    "train_metrics": result["target_result"]["train_metrics"],
                    "test_metrics": result["target_result"]["test_metrics"],
                    "classifier_name": result["target_result"]["classifier_name"],
                },
                "generalization_metrics": result["generalization_metrics"],
                "feature_names": result["feature_names"],
                "classifier": result["classifier"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
            serializable_results[name] = serializable

        with open(os.path.join(OUTPUT_DIR, "generalization_results.json"), "w") as f:
            json.dump(serializable_results, f, indent=2, default=str)

        logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise

    elapsed = time.time() - t_start
    logger.info(f"\nEvaluation completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
