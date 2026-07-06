#!/usr/bin/env python3
"""
Quantum Evaluation Preparation Runner - Day 39

Evaluates quantum-inspired coherence models:
- learned_fusion_10 (LR, 10 features)
- rf_fusion_29 (RF, 29 features)

Validates against official numbers from day41_publication_package.json.

Outputs:
- results/quantum_evaluation/quantum_evaluation_report.txt
- results/quantum_evaluation/quantum_evaluation_results.json
"""

import os
import sys
import json
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.quantum_evaluation import QuantumEvaluationFramework

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/quantum_evaluation"


def main():
    """Run quantum evaluation preparation."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("QUANTUM MODEL EVALUATION - Day 39")
    logger.info("=" * 60)

    t_start = time.time()

    try:
        # Initialize framework
        framework = QuantumEvaluationFramework(data_dir="archive/week-6")

        # Load models
        logger.info("\nLoading models...")
        for model_name in QuantumEvaluationFramework.SUPPORTED_MODELS:
            try:
                framework.load_model(model_name)
            except Exception as e:
                logger.warning(f"  Failed to load {model_name}: {e}")

        # Evaluate models
        logger.info("\nEvaluating models...")

        for model_name in framework.models.keys():
            logger.info(f"\nEvaluating {model_name}...")

            # Evaluate on pipeline_1000
            try:
                metrics = framework.evaluate_model(model_name, "pipeline_1000")
                logger.info(f"  pipeline_1000:")
                logger.info(f"    AUC: {metrics['auc']:.4f}")
                logger.info(f"    F1: {metrics['f1']:.4f}")
                logger.info(f"    Accuracy: {metrics['accuracy']:.4f}")
                if 'brier_score' in metrics:
                    logger.info(f"    Brier Score: {metrics['brier_score']:.4f}")
            except Exception as e:
                logger.error(f"  pipeline_1000 failed: {e}")

        # Validate against official numbers
        logger.info("\n" + "=" * 60)
        logger.info("VALIDATION")
        logger.info("=" * 60)

        validation = framework.validate_against_official(framework.results)
        logger.info(f"Status: {validation['status']}")

        for check in validation.get("checks", []):
            status = "PASS" if check["passed"] else "FAIL"
            logger.info(
                f"  [{status}] {check['model']}/{check['dataset']}/{check['metric']}: "
                f"expected={check['expected']}, actual={check['actual']:.4f}"
            )

        # Compare with baselines
        logger.info("\n" + "=" * 60)
        logger.info("BASELINE COMPARISONS")
        logger.info("=" * 60)

        comparisons = framework.compare_with_baselines(framework.results)
        for key, comp in comparisons.items():
            logger.info(f"\n{comp['model']} on {comp['dataset']}:")
            for baseline_name in ["entity_grid", "sbert_classical", "handcrafted_formula"]:
                if baseline_name in comp:
                    b = comp[baseline_name]
                    logger.info(
                        f"  vs {baseline_name}: "
                        f"AUC={b['model_auc']:.4f} vs {b['baseline_auc']:.4f} "
                        f"(improvement: {b['improvement']:+.4f})"
                    )

        # Generate reports
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING REPORTS")
        logger.info("=" * 60)

        # Generate text report
        report = framework.generate_report()
        report_path = os.path.join(OUTPUT_DIR, "quantum_evaluation_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"  Text report saved to: {report_path}")

        # Generate JSON results
        json_results = framework.generate_json_results()
        json_path = os.path.join(OUTPUT_DIR, "quantum_evaluation_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_results, f, indent=2, default=str)
        logger.info(f"  JSON results saved to: {json_path}")

        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("SUMMARY")
        logger.info("=" * 60)

        for model_name, datasets in framework.results.items():
            for dataset_name, metrics in datasets.items():
                logger.info(f"\n{model_name} on {dataset_name}:")
                logger.info(f"  AUC: {metrics.get('auc', 0):.4f}")
                logger.info(f"  F1: {metrics.get('f1', 0):.4f}")
                logger.info(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")

        logger.info(f"\nValidation: {validation['status']}")

        elapsed = time.time() - t_start
        logger.info(f"\nCompleted in {elapsed:.1f}s")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
