"""Generate plots with full score arrays for report."""

import os
import sys
import json
import time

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

loader = DatasetLoader("data")

def _emb(model):
    def _f(s): return encode_sentences(model, s, use_cache=True)
    return _f

sbert = get_sentence_transformer("all-MiniLM-L6-v2")
bge = get_bge_m3()

results_for_plots = {}

tasks = [
    ("sbert_rocstories", "rocstories", None, lambda sl: cosine_score_dataset(sl, _emb(sbert))),
    ("bge_m3_rocstories", "rocstories", None, lambda sl: bge_m3_score_dataset(sl, _emb(bge))),
    ("entity_rocstories", "rocstories", None, lambda sl: entity_score_dataset(sl)),
    ("sbert_dcchat", "discoeval", "DCchat", lambda sl: cosine_score_dataset(sl, _emb(sbert))),
    ("bge_m3_dcchat", "discoeval", "DCchat", lambda sl: bge_m3_score_dataset(sl, _emb(bge))),
    ("entity_dcchat", "discoeval", "DCchat", lambda sl: entity_score_dataset(sl)),
    ("sbert_bsoarxiv", "discoeval", "BSOarxiv", lambda sl: cosine_score_dataset(sl, _emb(sbert))),
    ("bge_m3_bsoarxiv", "discoeval", "BSOarxiv", lambda sl: bge_m3_score_dataset(sl, _emb(bge))),
    ("entity_bsoarxiv", "discoeval", "BSOarxiv", lambda sl: entity_score_dataset(sl)),
]

for key, ds, task, fn in tasks:
    test = loader.load(ds, split="test", task=task)[:50]
    val = loader.load(ds, split="validation", task=task)[:50]
    clean_test, _ = clean_dataset(test)
    clean_val, _ = clean_dataset(val)
    res = evaluate(fn, clean_test, val_examples=clean_val)
    if "metrics" in res:
        results_for_plots[key] = {
            "metrics": res["metrics"],
            "scores": res["scores"].tolist(),
            "labels": res["labels"].tolist(),
            "predictions": res["predictions"].tolist(),
        }

def _convert(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert(v) for v in obj]
    return obj

with open("results/plot_data.json", "w") as f:
    json.dump(_convert(results_for_plots), f, indent=2)

paths = generate_all_plots(results_for_plots, output_dir="results/figures")
print("Generated plots:")
for p in paths:
    print(f"  {p}")
