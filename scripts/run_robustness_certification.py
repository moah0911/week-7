"""Day 40: Robustness Certification runner.

Stress-tests coherence predictors on four adversarial tiers:
  1. Adversarial corruption (shuffle, swap, distractor, contradiction)
  2. Subtle topic drift (1, 2, 3, 4 sentences)
  3. Long-range disruption (5%, 25%, 50%, 75%)
  4. Discourse disruption (markers + paraphrase perturbation)

Outputs (under results/robustness_certification/):
  - certification_report.md
  - robustness_certification_results.json
  - degradation_curves.csv
"""

import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.robustness_certification import StressTestPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("DAY 40: ROBUSTNESS CERTIFICATION")
    logger.info("=" * 60)

    t_start = time.time()

    pipeline = StressTestPipeline(
        features_csv="data/features/fused_features.csv",
        data_dir="data",
        results_dir="results/robustness_certification",
        random_state=42,
        max_examples=500,
    )

    result = pipeline.run()

    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("CERTIFICATION COMPLETE in %.2f s", elapsed)

    total_points = sum(len(p) for p in result.tier_results.values())
    logger.info("Total degradation points: %d", total_points)
    logger.info("Tiers evaluated: %s", list(result.tier_results.keys()))
    logger.info("=" * 60)


if __name__ == "__main__":
    main()