"""Quick targeted experiment run for report metrics."""

import os
import sys
import json
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.dataset_loader import DatasetLoader
from src.cleaning import clean_dataset
from src.evaluation import evaluate
from src.embeddings import get_sentence_transformer, get_bge_m3, encode_sentences
from src.visualization import generate_all_plots
from src.baselines.sbert_cosine import score_dataset as cosine_score_dataset
from src.baselines.entity_continuity import score_dataset as entity_score_dataset
from src.baselines.bge_m3_cosine import score_dataset as bge_m3_score_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_EXAMPLES = 50
OUTPUT_DIR = "results"


def _embedding_fn(model):
    def _fn(sentences):
        return encode_sentences(model, sentences, use_cache=True)
    return _fn


def run_task(task_name, dataset_name, task):
    loader = DatasetLoader("data")
    test = loader.load(dataset_name, split="test", task=task)
    val = loader.load(dataset_name, split="validation", task=task)
    clean_test, _ = clean_dataset(test[:MAX_EXAMPLES])
    clean_val, _ = clean_dataset(val[:MAX_EXAMPLES])

    results = {"task": task_name, "n_test": len(clean_test), "n_val": len(clean_val)}

    # Load models once
    t0 = time.time()
    sbert = get_sentence_transformer("all-MiniLM-L6-v2")
    sbert_load = time.time() - t0

    t0 = time.time()
    bge = get_bge_m3()
    bge_load = time.time() - t0

    results["model_load_time"] = {"sbert_sec": round(sbert_load, 2), "bge_m3_sec": round(bge_load, 2)}

    def sbert_fn(sentences_list):
        return cosine_score_dataset(sentences_list, _embedding_fn(sbert))

    def bge_fn(sentences_list):
        return bge_m3_score_dataset(sentences_list, _embedding_fn(bge))

    def entity_fn(sentences_list):
        return entity_score_dataset(sentences_list)

    for name, fn in [("sbert", sbert_fn), ("bge_m3", bge_fn), ("entity", entity_fn)]:
        if name == "bge_m3" and bge is None:
            results[name] = {"error": "BGE-M3 failed to load"}
            continue

        t0 = time.time()
        res = evaluate(fn, clean_test, val_examples=clean_val)
        elapsed = time.time() - t0

        if "metrics" in res:
            m = res["metrics"]
            results[name] = {
                "accuracy": round(m["accuracy"], 4),
                "f1": round(m["f1_score"], 4),
                "roc_auc": round(m["roc_auc"], 4),
                "kendall_tau": round(m["kendall_tau"], 4),
                "spearman": round(m["spearman"], 4),
                "pairwise_ranking_accuracy": round(m["pairwise_ranking_accuracy"], 4),
                "score_mean": round(m["score_mean"], 4),
                "score_std": round(m["score_std"], 4),
                "score_min": round(m["score_min"], 4),
                "score_max": round(m["score_max"], 4),
                "threshold_used": round(m["threshold_used"], 4),
                "num_examples": m["num_examples"],
                "eval_time_sec": round(elapsed, 2),
            }
        else:
            results[name] = {"error": res.get("error", "unknown")}

    return results


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = {}

    tasks = [
        ("rocstories", "rocstories", None),
        ("dcchat", "discoeval", "DCchat"),
        ("bsoarxiv", "discoeval", "BSOarxiv"),
    ]

    for task_name, ds, task in tasks:
        logger.info(f"Running {task_name}...")
        try:
            res = run_task(task_name, ds, task)
            all_results[task_name] = res
            logger.info(f"  Done: {json.dumps(res, indent=2)}")
        except Exception as e:
            logger.error(f"  Failed: {e}")
            all_results[task_name] = {"error": str(e)}

    out_path = os.path.join(OUTPUT_DIR, "week3_mini_experiment.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Saved to {out_path}")

    # Generate plots
    try:
        eval_results = {}
        for task_name, res in all_results.items():
            if "error" in res:
                continue
            for baseline in ["sbert", "bge_m3", "entity"]:
                if baseline not in res or "error" in res[baseline]:
                    continue
                key = f"{baseline}_{task_name}"
                # Reconstruct minimal result dict for plotting
                eval_results[key] = {
                    "metrics": res[baseline],
                    "scores": [],  # we don't have raw scores here, skip plots for now
                    "labels": [],
                    "predictions": [],
                }
        if eval_results:
            generate_all_plots(eval_results)
    except Exception as e:
        logger.warning(f"Plot generation skipped: {e}")


if __name__ == "__main__":
    main()
