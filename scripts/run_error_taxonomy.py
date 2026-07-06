#!/usr/bin/env python3
"""
Error Taxonomy Runner - Day 38

Categorizes prediction failures into semantic categories:
- Topic Drift Failures (gradual shift, abrupt change, fragmentation)
- Contradiction Failures (direct, implicit, negation)
- Narrative Failures (temporal, causal, entity)
- Semantic Failures (ambiguity, polysemy, context)
- Temporal Failures (sequence, tense, anachronism)

Outputs:
- results/failure_analysis/error_taxonomy_report.md
- results/failure_analysis/error_taxonomy_results.json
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
from src.error_taxonomy import ErrorTaxonomy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/failure_analysis"


def load_and_extract_features(
    evaluator: CrossDatasetEvaluator,
    dataset_name: str,
    split: str,
    task: str = None,
    max_examples: int = 500,
):
    """Load dataset and extract features."""
    examples = evaluator.load_dataset(dataset_name, split, task, max_examples)

    # Extract sentences and labels
    sentences_list = []
    labels = []
    for ex in examples:
        sentences_list.append(ex.sentences)
        labels.append(ex.label)

    # Get embeddings
    from src.embeddings import get_sentence_transformer, encode_sentences
    model = get_sentence_transformer("all-MiniLM-L6-v2")

    all_embeddings = []
    for sentences in sentences_list:
        embeddings = encode_sentences(model, sentences, batch_size=32)
        all_embeddings.append(embeddings)

    return sentences_list, all_embeddings, np.array(labels)


def main():
    """Run error taxonomy analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("ERROR TAXONOMY ANALYSIS - Day 38")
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
            sentences_list, embeddings_list, labels = load_and_extract_features(
                evaluator, ds_name, split, task, max_examples
            )
            logger.info(f"  Loaded {len(labels)} examples")
            logger.info(f"  Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

            # Train a simple classifier to get predictions
            from src.feature_extractor import CoherenceFeatureExtractor
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            extractor = CoherenceFeatureExtractor()
            features_list = []
            for sentences in sentences_list:
                features = extractor.extract_features_single(sentences)
                features_list.append(features)

            X = np.array(features_list)
            y = labels

            # Train classifier
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_scaled, y)

            # Get predictions and probabilities
            predictions = clf.predict(X_scaled)
            probabilities = clf.predict_proba(X_scaled)[:, 1]

            # Find misclassified examples
            error_mask = predictions != y
            error_indices = np.where(error_mask)[0]

            logger.info(f"  Total errors: {len(error_indices)} ({len(error_indices)/len(y)*100:.1f}%)")

            # Run error taxonomy analysis
            taxonomy = ErrorTaxonomy()

            failures = []
            for idx in error_indices:
                result = taxonomy.classify_failure(
                    sentences_list[idx],
                    embeddings_list[idx],
                    prediction=int(predictions[idx]),
                    true_label=int(y[idx]),
                    probability=float(probabilities[idx])
                )
                failures.append(result)

            # Analyze failures
            analysis = taxonomy.analyze_failure_batch(failures)
            analysis["dataset"] = display_name
            analysis["n_total"] = len(y)
            analysis["n_errors"] = len(error_indices)
            analysis["error_rate"] = len(error_indices) / len(y)

            all_results[display_name] = analysis

            # Print summary
            logger.info(f"\n  Results for {display_name}:")
            logger.info(f"    Dominant category: {analysis['dominant_category']} ({analysis['dominant_percentage']:.1f}%)")

            for category, stats in analysis.get("category_stats", {}).items():
                logger.info(f"    {category}: {stats['count']} ({stats['percentage']:.1f}%)")

        # Generate reports
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING REPORTS")
        logger.info("=" * 60)

        taxonomy = ErrorTaxonomy()

        # Generate combined markdown report
        report_lines = []
        report_lines.append("# Error Taxonomy Report")
        report_lines.append("")
        report_lines.append("**Day 38: Advanced Failure Analysis**")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

        # Summary table
        report_lines.append("## Summary")
        report_lines.append("")
        report_lines.append("| Dataset | Total | Errors | Error Rate | Dominant Category |")
        report_lines.append("|---------|-------|--------|------------|-------------------|")

        for dataset_name, analysis in all_results.items():
            report_lines.append(
                f"| {dataset_name} | {analysis['n_total']} | {analysis['n_errors']} | "
                f"{analysis['error_rate']:.1%} | {analysis['dominant_category']} ({analysis['dominant_percentage']:.1f}%) |"
            )
        report_lines.append("")

        # Category breakdown
        report_lines.append("## Category Breakdown")
        report_lines.append("")
        report_lines.append("| Dataset | Topic Drift | Contradiction | Narrative | Semantic | Temporal | Other |")
        report_lines.append("|---------|-------------|---------------|-----------|----------|----------|-------|")

        for dataset_name, analysis in all_results.items():
            stats = analysis.get("category_stats", {})
            row = [dataset_name]
            for category in ["topic_drift", "contradiction", "narrative", "semantic", "temporal"]:
                if category in stats:
                    row.append(f"{stats[category]['count']} ({stats[category]['percentage']:.1f}%)")
                else:
                    row.append("0 (0.0%)")
            # Count "other"
            other_count = analysis.get("category_counts", {}).get("other", 0)
            other_pct = other_count / max(1, analysis["n_errors"]) * 100
            row.append(f"{other_count} ({other_pct:.1f}%)")
            report_lines.append("| " + " | ".join(row) + " |")
        report_lines.append("")

        # Detailed results for each dataset
        for dataset_name, analysis in all_results.items():
            report_lines.append("---")
            report_lines.append("")
            report_lines.append(f"## {dataset_name}")
            report_lines.append("")
            report_lines.append(f"**Total examples:** {analysis['n_total']}")
            report_lines.append(f"**Total errors:** {analysis['n_errors']} ({analysis['error_rate']:.1%})")
            report_lines.append(f"**Dominant category:** {analysis['dominant_category']} ({analysis['dominant_percentage']:.1f}%)")
            report_lines.append("")

            report_lines.append("### Category Details")
            report_lines.append("")

            for category, stats in analysis.get("category_stats", {}).items():
                report_lines.append(f"**{category.replace('_', ' ').title()}:** {stats['count']} ({stats['percentage']:.1f}%)")
                report_lines.append(f"- Mean score: {stats['mean_score']:.3f}")
                report_lines.append(f"- Mean probability: {stats['mean_probability']:.3f}")
                if stats.get("subtypes"):
                    report_lines.append("- Subtypes:")
                    for subtype, count in stats["subtypes"].items():
                        report_lines.append(f"  - {subtype}: {count}")
                report_lines.append("")

        report_lines.append("---")
        report_lines.append("")
        report_lines.append("*Report generated by ErrorTaxonomy*")

        # Save markdown report
        md_path = os.path.join(OUTPUT_DIR, "error_taxonomy_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))
        logger.info(f"  Markdown report saved to: {md_path}")

        # Save JSON results
        json_results = {}
        for dataset_name, analysis in all_results.items():
            json_results[dataset_name] = {
                "dataset": dataset_name,
                "n_total": analysis["n_total"],
                "n_errors": analysis["n_errors"],
                "error_rate": analysis["error_rate"],
                "dominant_category": analysis["dominant_category"],
                "dominant_percentage": analysis["dominant_percentage"],
                "category_counts": analysis["category_counts"],
                "category_stats": analysis["category_stats"],
            }

        json_path = os.path.join(OUTPUT_DIR, "error_taxonomy_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_results, f, indent=2, default=str)
        logger.info(f"  JSON results saved to: {json_path}")

        # Print final summary
        logger.info("\n" + "=" * 60)
        logger.info("SUMMARY")
        logger.info("=" * 60)

        for dataset_name, analysis in all_results.items():
            logger.info(f"\n{dataset_name}:")
            logger.info(f"  Errors: {analysis['n_errors']}/{analysis['n_total']} ({analysis['error_rate']:.1%})")
            logger.info(f"  Dominant: {analysis['dominant_category']} ({analysis['dominant_percentage']:.1f}%)")

            for category, stats in analysis.get("category_stats", {}).items():
                logger.info(f"  {category}: {stats['count']} ({stats['percentage']:.1f}%)")

        elapsed = time.time() - t_start
        logger.info(f"\nCompleted in {elapsed:.1f}s")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
