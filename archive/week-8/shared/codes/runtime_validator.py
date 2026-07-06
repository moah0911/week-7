"""
runtime_validator.py
Week 8 - Day 53: Runtime Evaluation

Times each pipeline stage (Day 50 -> 51 -> 52) and tracks peak memory via
tracemalloc, so runtime characteristics are documented before publication -
useful for the reproducibility guide and for flagging any stage that scales
badly as the dataset grows (relevant given the N=10 qubit statevectors are
2^10-dimensional per Week 7 Day 43 memory notes).

Output: runtime_report.csv, runtime_report.json
"""

import importlib
import json
import time
import tracemalloc
from pathlib import Path

import pandas as pd

REPORT_CSV = Path("runtime_report.csv")
REPORT_JSON = Path("runtime_report.json")

STAGES = [
    ("Day50_hybrid_quantum_pipeline", "hybrid_quantum_pipeline", "run_hybrid_quantum_pipeline"),
    ("Day51_hybrid_fusion_engine", "hybrid_fusion_engine", "run_hybrid_fusion_engine"),
    ("Day52_quantum_explainability", "quantum_explainability", "run_quantum_explainability"),
]


def time_stage(module_name: str, func_name: str):
    module = importlib.import_module(module_name)
    importlib.reload(module)
    func = getattr(module, func_name)

    tracemalloc.start()
    start = time.perf_counter()
    error = None
    try:
        func()
    except Exception as e:
        error = str(e)
    elapsed = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "elapsed_seconds": round(elapsed, 4),
        "peak_memory_mb": round(peak / (1024 * 1024), 3),
        "current_memory_mb": round(current / (1024 * 1024), 3),
        "error": error,
    }


def run_runtime_validator():
    print("Starting Day 53: Runtime Evaluation...")
    rows = []

    for stage_label, module_name, func_name in STAGES:
        print(f"Timing {stage_label}...")
        try:
            metrics = time_stage(module_name, func_name)
        except Exception as e:
            metrics = {"elapsed_seconds": None, "peak_memory_mb": None,
                       "current_memory_mb": None, "error": str(e)}
        metrics["stage"] = stage_label
        rows.append(metrics)
        status = "OK" if metrics["error"] is None else f"FAILED: {metrics['error']}"
        print(f"  {stage_label}: {metrics['elapsed_seconds']}s, "
              f"peak={metrics['peak_memory_mb']}MB [{status}]")

    df = pd.DataFrame(rows)[["stage", "elapsed_seconds", "peak_memory_mb", "current_memory_mb", "error"]]
    df.to_csv(REPORT_CSV, index=False)

    summary = {
        "total_elapsed_seconds": round(sum(r["elapsed_seconds"] for r in rows if r["elapsed_seconds"]), 4),
        "max_peak_memory_mb": max((r["peak_memory_mb"] for r in rows if r["peak_memory_mb"]), default=None),
        "stages": rows,
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTotal pipeline runtime: {summary['total_elapsed_seconds']}s")
    print(f"Saved -> {REPORT_CSV}, {REPORT_JSON}")

    return df


if __name__ == "__main__":
    run_runtime_validator()
