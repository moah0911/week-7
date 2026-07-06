"""
Robustness & Corruption Analysis

Evaluates all baselines under 5 corruption types:
- Sentence shuffling
- Adjacent sentence swapping
- Random insertion
- Distractor injection
- Contradictory sentence insertion

Identifies which corruption types cause the greatest degradation.
"""

import os
import sys
import json
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.cleaning import clean_dataset
from src.corruption_generator import CorruptionGenerator
from src.embeddings import get_sentence_transformer, get_bge_m3, encode_sentences
from src.baselines.sbert_cosine import score_dataset as cosine_score_dataset
from src.baselines.entity_continuity import score_dataset as entity_score_dataset
from src.baselines.bge_m3_cosine import score_dataset as bge_m3_score_dataset
from src.baselines.global_coherence import score_dataset as global_score_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/robustness"
MAX_EXAMPLES = 200
CORRUPTION_TYPES = ["shuffle", "swap_adjacent", "random_insertion", "distractor_injection", "contradictory_insertion", "topic_drift"]


def _embedding_fn(model):
    def _fn(sentences):
        return encode_sentences(model, sentences, use_cache=True)
    return _fn


def run_corruption_experiment(
    coherent_examples: list,
    baselines: dict,
    corruption_types: list,
) -> dict:
    """
    Run corruption experiments for all baselines.

    For each corruption type, generates corrupted versions and scores them.
    Also scores uncorrupted originals for baseline comparison.
    Returns mean score per baseline per corruption type + uncorrupted baseline.
    """
    corpus = [ex.sentences for ex in coherent_examples[:200]]
    gen = CorruptionGenerator(source_corpus=corpus, seed=42)
    original_sentences = [ex.sentences for ex in coherent_examples]

    results = {}

    # Score uncorrupted originals for each baseline
    logger.info("\n  Scoring uncorrupted originals...")
    for baseline_name, scoring_fn in baselines.items():
        try:
            scores = scoring_fn(original_sentences)
            key = f"{baseline_name}_uncorrupted"
            results[key] = {
                "mean_score": float(np.mean(scores)),
                "std_score": float(np.std(scores)),
                "min_score": float(np.min(scores)),
                "max_score": float(np.max(scores)),
                "count": len(scores),
            }
            logger.info(f"    {baseline_name}: mean={np.mean(scores):.4f} std={np.std(scores):.4f}")
        except Exception as e:
            logger.error(f"    {baseline_name} failed on uncorrupted: {e}")

    for corruption_type in corruption_types:
        logger.info(f"\n  Corruption: {corruption_type}")

        corrupted_examples = []
        for ex in coherent_examples:
            if corruption_type == "shuffle":
                corr = gen.shuffle_sentences(ex.sentences)
            elif corruption_type == "swap_adjacent":
                corr = gen.swap_adjacent(ex.sentences)
            elif corruption_type == "random_insertion":
                corr = gen.random_insertion(ex.sentences)
            elif corruption_type == "distractor_injection":
                corr = gen.distractor_injection(ex.sentences)
            elif corruption_type == "contradictory_insertion":
                corr = gen.contradictory_insertion(ex.sentences)
            elif corruption_type == "topic_drift":
                corr = gen.topic_drift(ex.sentences)
            else:
                continue
            corrupted_examples.append(corr)

        for baseline_name, scoring_fn in baselines.items():
            try:
                corrupted_sentences = [ex.sentences for ex in corrupted_examples]
                scores = scoring_fn(corrupted_sentences)

                key = f"{baseline_name}_{corruption_type}"
                results[key] = {
                    "mean_score": float(np.mean(scores)),
                    "std_score": float(np.std(scores)),
                    "min_score": float(np.min(scores)),
                    "max_score": float(np.max(scores)),
                    "count": len(scores),
                }

                logger.info(f"    {baseline_name}: mean={np.mean(scores):.4f} std={np.std(scores):.4f}")
            except Exception as e:
                logger.error(f"    {baseline_name} failed: {e}")

    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("ROBUSTNESS & CORRUPTION ANALYSIS")
    logger.info("=" * 60)
    
    # Load dataset
    loader = DatasetLoader(data_dir="data")
    test_examples = loader.load("rocstories", split="test")
    test_examples, _ = clean_dataset(test_examples)
    
    # Use coherent examples only for corruption
    coherent = [ex for ex in test_examples if ex.label == 1][:MAX_EXAMPLES]
    logger.info(f"Using {len(coherent)} coherent examples for corruption analysis")
    
    # Load models
    sbert = get_sentence_transformer("all-MiniLM-L6-v2")
    bge = get_bge_m3()
    
    baselines = {
        "SBERT Cosine": lambda sl: cosine_score_dataset(sl, _embedding_fn(sbert)),
        "Entity Continuity": lambda sl: entity_score_dataset(sl),
        "BGE-M3 Cosine": lambda sl: bge_m3_score_dataset(sl, _embedding_fn(bge)) if bge else np.zeros(len(sl)),
        "Global Coherence": lambda sl: global_score_dataset(sl, _embedding_fn(sbert)),
    }
    
    # Run corruption experiments
    logger.info("\nRunning corruption experiments...")
    t0 = time.time()
    results = run_corruption_experiment(coherent, baselines, CORRUPTION_TYPES)
    elapsed = time.time() - t0
    
    # Analyze degradation
    logger.info("\n" + "=" * 60)
    logger.info("CORRUPTION IMPACT ANALYSIS")
    logger.info("=" * 60)

    # Group by baseline
    baseline_names = list(baselines.keys())
    degradation_summary = {}

    for baseline_name in baseline_names:
        logger.info(f"\n{baseline_name}:")
        uncorr_key = f"{baseline_name}_uncorrupted"
        uncorr_mean = results.get(uncorr_key, {}).get("mean_score", 0.0)

        for corr_type in CORRUPTION_TYPES:
            key = f"{baseline_name}_{corr_type}"
            if key in results:
                r = results[key]
                degradation = uncorr_mean - r["mean_score"]
                results[key]["degradation_from_baseline"] = round(degradation, 6)
                logger.info(
                    f"  {corr_type:<25} mean={r['mean_score']:.4f}  "
                    f"std={r['std_score']:.4f}  degradation={degradation:+.4f}"
                )

        # Identify hardest corruption type (largest degradation)
        scores = {}
        for corr_type in CORRUPTION_TYPES:
            key = f"{baseline_name}_{corr_type}"
            if key in results:
                scores[corr_type] = results[key].get("degradation_from_baseline", 0.0)

        if scores:
            hardest = max(scores, key=scores.get)
            degradation_summary[baseline_name] = {
                "hardest_corruption": hardest,
                "max_degradation": round(scores[hardest], 6),
                "all_degradations": {k: round(v, 6) for k, v in scores.items()},
            }
            logger.info(f"  => Hardest: {hardest} (degradation={scores[hardest]:+.4f})")

    # Save results
    results["metadata"] = {
        "n_examples": len(coherent),
        "corruption_types": CORRUPTION_TYPES,
        "baselines": list(baselines.keys()),
        "elapsed_sec": round(elapsed, 2),
    }
    results["degradation_summary"] = degradation_summary
    
    import json
    with open(os.path.join(OUTPUT_DIR, "robustness_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to {OUTPUT_DIR}/robustness_results.json")


if __name__ == "__main__":
    main()
