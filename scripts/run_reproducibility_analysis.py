#!/usr/bin/env python3
"""
Reproducibility Analysis Runner - Day 37

Runs multi-seed cross-validation experiments to validate reproducibility:
- 10 seeds × 5-fold CV = 50 experiments per dataset
- Variance statistics for AUC, F1, Accuracy
- Feature importance stability across seeds
- Confidence intervals

Outputs:
- results/reproducibility/reproducibility_report.txt
- results/reproducibility/reproducibility_results.json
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
from src.reproducibility_analysis import ReproducibilityAnalyzer, run_reproducibility_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/reproducibility"


def load_and_extract_features(
    evaluator: CrossDatasetEvaluator,
    dataset_name: str,
    split: str,
    task: str = None,
    max_examples: int = 500,
):
    """Load dataset and extract features."""
    examples = evaluator.load_dataset(dataset_name, split, task, max_examples)
    X, y, feature_names = evaluator.extract_features(examples)
    return X, y, feature_names


def main():
    """Run reproducibility analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("REPRODUCIBILITY ANALYSIS - Day 37")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        # Initialize evaluator
        evaluator = CrossDatasetEvaluator(
            model_name="all-MiniLM-L6-v2",
            batch_size=32,
            random_state=42,
        )

        # Analysis parameters
        n_seeds = 10
        k_folds = 5
        max_examples = 500

        # Datasets to analyze
        datasets = [
            ("rocstories", "test", None, "ROCStories"),
            ("discoeval", "test", "DCwiki", "DCwiki"),
            ("discoeval", "test", "DCchat", "DCchat"),
        ]

        all_results = {}

        for ds_name, split, task, display_name in datasets:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"Processing {display_name}...")
            logger.info(f"{'=' * 60}")

            # Load data
            X, y, feature_names = load_and_extract_features(
                evaluator, ds_name, split, task, max_examples
            )
            logger.info(f"  Loaded {len(y)} examples, {X.shape[1]} features")
            logger.info(f"  Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

            # Run reproducibility analysis
            results = run_reproducibility_analysis(
                X, y, feature_names,
                dataset_name=display_name,
                classifier_name="logistic_regression",
                n_seeds=n_seeds,
                k_folds=k_folds,
            )

            all_results[display_name] = results

            # Print summary
            stats = results["overall_statistics"]
            logger.info(f"\n  Results for {display_name}:")
            for metric, stat in stats.items():
                logger.info(f"    {metric}: {stat['mean']:.4f} ± {stat['std']:.4f} (CV={stat['cv_percent']:.2f}%, {stat['stability']})")

            # Print feature stability
            stability = results["feature_importance_stability"]
            logger.info(f"\n  Feature stability:")
            logger.info(f"    Mean Spearman correlation: {stability['mean_spearman_correlation']:.4f}")
            logger.info(f"    Most stable: {stability['most_stable_features']}")
            logger.info(f"    Least stable: {stability['least_stable_features']}")

        # Generate combined report
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING REPORTS")
        logger.info("=" * 60)

        analyzer = ReproducibilityAnalyzer(n_seeds=n_seeds, k_folds=k_folds)

        # Generate text report
        report = analyzer.generate_multi_dataset_report(all_results)
        report_path = os.path.join(OUTPUT_DIR, "reproducibility_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"  Text report saved to: {report_path}")

        # Generate JSON results
        json_results = {}
        for dataset_name, results in all_results.items():
            json_results[dataset_name] = {
                "dataset": dataset_name,
                "n_seeds": results["n_seeds"],
                "k_folds": results["k_folds"],
                "classifier": results["classifier"],
                "n_features": results["n_features"],
                "overall_statistics": results["overall_statistics"],
                "feature_importance_stability": {
                    "mean_spearman_correlation": results["feature_importance_stability"]["mean_spearman_correlation"],
                    "per_feature_stability": results["feature_importance_stability"]["per_feature_stability"],
                    "most_stable_features": results["feature_importance_stability"]["most_stable_features"],
                    "least_stable_features": results["feature_importance_stability"]["least_stable_features"],
                },
                "per_seed_summary": {
                    str(seed): {
                        "roc_auc": data.get("roc_auc", 0),
                        "f1_score": data.get("f1_score", 0),
                        "accuracy": data.get("accuracy", 0),
                    }
                    for seed, data in results["per_seed_results"].items()
                },
            }

        json_path = os.path.join(OUTPUT_DIR, "reproducibility_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_results, f, indent=2, default=str)
        logger.info(f"  JSON results saved to: {json_path}")

        # Print final summary
        logger.info("\n" + "=" * 60)
        logger.info("SUMMARY")
        logger.info("=" * 60)

        for dataset_name, results in all_results.items():
            stats = results["overall_statistics"]
            auc_stat = stats.get("roc_auc", {})
            f1_stat = stats.get("f1_score", {})

            logger.info(f"\n{dataset_name}:")
            logger.info(f"  AUC: {auc_stat.get('mean', 0):.4f} ± {auc_stat.get('std', 0):.4f} ({auc_stat.get('stability', 'N/A')})")
            logger.info(f"  F1:  {f1_stat.get('mean', 0):.4f} ± {f1_stat.get('std', 0):.4f} ({f1_stat.get('stability', 'N/A')})")

        # Key findings
        logger.info("\n" + "=" * 60)
        logger.info("KEY FINDINGS")
        logger.info("=" * 60)

        # Find most stable dataset
        stability_scores = {}
        for dataset_name, results in all_results.items():
            auc_cv = results["overall_statistics"].get("roc_auc", {}).get("cv", 1.0)
            stability_scores[dataset_name] = auc_cv

        most_stable = min(stability_scores, key=stability_scores.get)
        least_stable = max(stability_scores, key=stability_scores.get)

        logger.info(f"\nMost stable dataset: {most_stable} (CV={stability_scores[most_stable]*100:.2f}%)")
        logger.info(f"Least stable dataset: {least_stable} (CV={stability_scores[least_stable]*100:.2f}%)")

        elapsed = time.time() - t_start
        logger.info(f"\nCompleted in {elapsed:.1f}s")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
