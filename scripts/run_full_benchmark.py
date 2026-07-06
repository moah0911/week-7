"""
Full-Scale Benchmark Experiments

Runs all baselines on full ROCStories and all DiscoEval tasks.
Generates complete benchmark tables with runtime statistics.
"""

import os
import sys
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.cleaning import clean_dataset
from src.evaluation import (
    evaluate, format_results_table, save_results,
    evaluate_ranking, evaluate_pairwise_preference,
)
from src.embeddings import get_sentence_transformer, get_bge_m3, encode_sentences
from src.statistical_analysis import bootstrap_confidence_interval, summary_statistics_table, variance_analysis
from src.baselines.sbert_cosine import score_dataset as cosine_score_dataset
from src.baselines.entity_continuity import score_dataset as entity_score_dataset
from src.baselines.bge_m3_cosine import score_dataset as bge_m3_score_dataset
from src.baselines.global_coherence import score_dataset as global_score_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/full_benchmark"
DISCOEVAL_TASKS = ["DCwiki", "DCchat", "BSOrocstory", "BSOwiki", "BSOarxiv"]


def _embedding_fn(model):
    def _fn(sentences):
        return encode_sentences(model, sentences, use_cache=True)
    return _fn


def run_benchmark(
    dataset_name: str,
    task: Optional[str],
    test_examples: List[CoherenceExample],
    val_examples: Optional[List[CoherenceExample]],
    baselines: Dict[str, callable],
) -> Dict:
    """Run all baselines on a single task."""
    display_task = task or dataset_name
    results = {}
    
    for name, scoring_fn in baselines.items():
        logger.info(f"  [{name}] on {display_task} (n={len(test_examples)})")
        t0 = time.time()
        try:
            result = evaluate(scoring_fn, test_examples, val_examples=val_examples)
            elapsed = time.time() - t0
            
            if "metrics" in result:
                result["metrics"]["eval_time_sec"] = round(elapsed, 2)
                m = result["metrics"]
                logger.info(
                    f"    ROC-AUC={m['roc_auc']:.4f} F1={m['f1_score']:.4f} "
                    f"Acc={m['accuracy']:.4f} ({elapsed:.1f}s)"
                )
                results[f"{name}_{display_task}"] = result
            else:
                logger.warning(f"    FAILED: {result.get('error', 'unknown')}")
                results[f"{name}_{display_task}"] = result
        except Exception as e:
            logger.error(f"    ERROR: {e}")
            results[f"{name}_{display_task}"] = {"error": str(e)}
    
    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("FULL-SCALE BENCHMARK EXPERIMENTS")
    logger.info("=" * 60)
    
    t_start = time.time()
    loader = DatasetLoader(data_dir="data")
    
    # Load models
    sbert = get_sentence_transformer("all-MiniLM-L6-v2")
    bge = get_bge_m3()
    
    baselines = {
        "SBERT Cosine": lambda sl: cosine_score_dataset(sl, _embedding_fn(sbert)),
        "Entity Continuity": lambda sl: entity_score_dataset(sl),
        "BGE-M3 Cosine": lambda sl: bge_m3_score_dataset(sl, _embedding_fn(bge)) if bge else np.zeros(len(sl)),
        "Global Coherence": lambda sl: global_score_dataset(sl, _embedding_fn(sbert)),
    }
    
    all_results = {}
    all_summary = {}
    
    # ROCStories
    logger.info("\n--- ROCStories ---")
    t_task = time.time()
    try:
        test = loader.load("rocstories", split="test")
        val = loader.load("rocstories", split="validation")
        clean_test, _ = clean_dataset(test)
        clean_val, _ = clean_dataset(val)
        logger.info(f"  Loaded {len(clean_test)} test, {len(clean_val)} validation examples")
        
        results = run_benchmark("rocstories", None, clean_test, clean_val, baselines)
        all_results.update(results)
        
        for key, result in results.items():
            if "metrics" in result:
                all_summary[key] = {
                    "metrics": {k: v for k, v in result["metrics"].items()
                               if not isinstance(v, (list, np.ndarray))},
                    "scores": result.get("scores"),
                    "labels": result.get("labels"),
                }
        
        # Save intermediate results
        save_results(all_results, os.path.join(OUTPUT_DIR, "intermediate_results.json"))
        save_results(all_summary, os.path.join(OUTPUT_DIR, "intermediate_summary.json"))
    except Exception as e:
        logger.error(f"ROCStories failed: {e}")
    logger.info(f"  ROCStories completed in {time.time() - t_task:.1f}s")
    
    # DiscoEval tasks
    for task in DISCOEVAL_TASKS:
        logger.info(f"\n--- {task} ---")
        t_task = time.time()
        try:
            test = loader.load("discoeval", split="test", task=task)
            val = loader.load("discoeval", split="validation", task=task)
            clean_test, _ = clean_dataset(test)
            clean_val, _ = clean_dataset(val)
            logger.info(f"  Loaded {len(clean_test)} test, {len(clean_val)} validation examples")
            
            results = run_benchmark("discoeval", task, clean_test, clean_val, baselines)
            all_results.update(results)
            
            for key, result in results.items():
                if "metrics" in result:
                    all_summary[key] = {
                        "metrics": {k: v for k, v in result["metrics"].items()
                                   if not isinstance(v, (list, np.ndarray))},
                        "scores": result.get("scores"),
                        "labels": result.get("labels"),
                    }
            
            # Save intermediate results after each task
            save_results(all_results, os.path.join(OUTPUT_DIR, "intermediate_results.json"))
            save_results(all_summary, os.path.join(OUTPUT_DIR, "intermediate_summary.json"))
        except Exception as e:
            logger.error(f"{task} failed: {e}")
        logger.info(f"  {task} completed in {time.time() - t_task:.1f}s")
    
    # Print summary table
    logger.info("\n" + "=" * 60)
    logger.info("FULL BENCHMARK SUMMARY")
    logger.info("=" * 60)
    
    if all_summary:
        table = format_results_table(all_summary)
        logger.info(table)
        
        # Summary with CIs
        summary_table = summary_statistics_table(all_summary)
        logger.info("\n" + summary_table)
        
        # Variance analysis across methods
        var_analysis = variance_analysis(all_summary)
        if var_analysis:
            logger.info("\n--- Variance Analysis ---")
            for metric, stats in var_analysis.items():
                logger.info(
                    f"  {metric}: mean={stats['mean']:.4f} std={stats['std']:.4f} "
                    f"range=[{stats['min']:.4f}, {stats['max']:.4f}] CV={stats['cv']:.4f}"
                )
    
    # Save final results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(all_results, os.path.join(OUTPUT_DIR, f"full_results_{timestamp}.json"))
    save_results(all_summary, os.path.join(OUTPUT_DIR, f"summary_{timestamp}.json"))
    
    total_time = time.time() - t_start
    logger.info(f"\nResults saved to {OUTPUT_DIR}/")
    logger.info(f"Total benchmark time: {total_time:.1f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
