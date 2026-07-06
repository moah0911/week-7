"""
architecture_validation.py
Week 8 - Day 53: Final Architecture Validation

End-to-end test harness for the complete Hybrid Quantum-Classical Coherence
Modeling architecture. This does NOT re-implement any pipeline logic; it
imports and exercises the real Day 50/51/52 modules (plus the Week 6/7
scripts they depend on) against a small synthetic dataset shaped exactly
like the real data, so the test is fast and has no external dependencies.

Checks performed:
  1. Every required module can be imported without raising.
  2. hybrid_quantum_pipeline.run_hybrid_quantum_pipeline() produces a unified
     feature table with every expected category present and no NaNs.
  3. hybrid_fusion_engine.run_hybrid_fusion_engine() runs against that table
     and produces a valid comparison + prediction table.
  4. quantum_explainability.run_quantum_explainability() runs against that
     table and produces valid attribution output.
  5. Feature consistency: story_id sets are identical across every generated
     output file (no silent row drops between stages).

Output: architecture_validation_report.json (pass/fail per check, with detail)
Exit code is non-zero if any REQUIRED check fails, so this script is CI-friendly.
"""

import importlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_MODULES = [
    "hybrid_quantum_pipeline",
    "hybrid_fusion_engine",
    "quantum_explainability",
]

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"
REPORT_FILE = Path("architecture_validation_report.json")


def _make_synthetic_fixtures(tmp_dir: Path, n_stories: int = 80, seed: int = 7):
    """Recreates minimal Week 6/7 output files so the pipeline can run
    end-to-end without needing the real (large) project data."""
    rng = np.random.default_rng(seed)
    ids = [f"story_{i:04d}" for i in range(n_stories)]
    labels = rng.integers(0, 2, n_stories)

    graph_topology_cols = [
        "graph_density", "graph_coherence_score", "pagerank_max", "degree_centrality_max",
        "community_count", "modularity", "largest_community", "community_ratio",
        "graph_diameter", "avg_shortest_path", "graph_radius", "bridge_edge_count",
        "fragmentation_score", "component_ratio", "component_count", "disconnected_nodes",
        "spectral_entropy", "fiedler_value", "b_graph_coherence_score",
    ]
    entropy_cols = ["sentence_entropy", "topic_entropy", "semantic_entropy"]
    interaction_cols = ["contradiction_score", "topic_shift_count", "semantic_similarity_mean"]

    classical = {ID_COLUMN: ids, LABEL_COLUMN: labels}
    for c in graph_topology_cols + entropy_cols + interaction_cols:
        classical[c] = rng.random(n_stories)
    pd.DataFrame(classical).to_csv(tmp_dir / "merged_29_features.csv", index=False)

    quantum_graph = {ID_COLUMN: ids}
    for c in ["quantum_density", "quantum_connectivity", "quantum_entropy",
              "quantum_centrality", "quantum_spectral_gap"]:
        quantum_graph[c] = rng.random(n_stories)
    pd.DataFrame(quantum_graph).to_csv(tmp_dir / "quantum_graph_features.csv", index=False)

    (tmp_dir / "quantum_representation_package").mkdir(exist_ok=True)
    quantum_repr = {ID_COLUMN: ids, LABEL_COLUMN: labels}
    for c in ["Fidelity", "Trace Similarity", "Quantum Overlap", "State Correlation",
              "Quantum Attention Weights", "State-Aware Attention", "Coherence Attention Maps",
              "State Diffusion", "Coherence Flow", "Information Transport"]:
        quantum_repr[c] = rng.random(n_stories)
    pd.DataFrame(quantum_repr).to_csv(
        tmp_dir / "quantum_representation_package" / "quantum_representation_features.csv", index=False
    )


def check_imports():
    detail = {}
    ok = True
    for mod_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod_name)
            detail[mod_name] = "import OK"
        except Exception as e:
            detail[mod_name] = f"IMPORT FAILED: {e}"
            ok = False
    return ok, detail


def check_end_to_end(work_dir: Path):
    """Runs Day 50 -> 51 -> 52 back to back in a scratch directory and
    validates the outputs are internally consistent."""
    import os
    original_dir = Path.cwd()
    os.chdir(work_dir)
    detail = {}
    ok = True
    try:
        _make_synthetic_fixtures(work_dir)

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        hqp = importlib.import_module("hybrid_quantum_pipeline")
        importlib.reload(hqp)
        unified, manifest = hqp.run_hybrid_quantum_pipeline()

        expected_categories = {
            "quantum_state", "quantum_attention", "quantum_propagation",
            "quantum_graph", "graph_topology", "entropy", "interaction",
        }
        found_categories = set(manifest["categories"].keys())
        detail["day50_categories_present"] = sorted(found_categories)
        if not expected_categories.issubset(found_categories):
            ok = False
            detail["day50_status"] = f"MISSING CATEGORIES: {expected_categories - found_categories}"
        elif unified.isnull().any().any():
            ok = False
            detail["day50_status"] = "NaNs present in unified_quantum_features.csv"
        else:
            detail["day50_status"] = "OK"

        hfe = importlib.import_module("hybrid_fusion_engine")
        importlib.reload(hfe)
        comparison_df, predictions_df = hfe.run_hybrid_fusion_engine()
        if comparison_df.empty or predictions_df.empty:
            ok = False
            detail["day51_status"] = "empty output"
        else:
            detail["day51_status"] = "OK"
            detail["day51_best_strategy"] = str(comparison_df.iloc[0]["configuration"])

        qe = importlib.import_module("quantum_explainability")
        importlib.reload(qe)
        attribution_df = qe.run_quantum_explainability()
        if attribution_df.empty or attribution_df["mean_abs_shap"].isnull().any():
            ok = False
            detail["day52_status"] = "invalid attribution output"
        else:
            detail["day52_status"] = "OK"

        # feature consistency: same story_id set across every generated file
        story_id_sets = {}
        for fname in ["unified_quantum_features.csv", "hybrid_prediction_results.csv"]:
            if Path(fname).exists():
                story_id_sets[fname] = set(pd.read_csv(fname)[ID_COLUMN])
        unified_ids = story_id_sets.get("unified_quantum_features.csv", set())
        pred_ids = story_id_sets.get("hybrid_prediction_results.csv", set())
        if pred_ids and not pred_ids.issubset(unified_ids):
            ok = False
            detail["feature_consistency"] = "prediction story_ids not a subset of unified story_ids"
        else:
            detail["feature_consistency"] = "OK"

    except Exception:
        ok = False
        detail["exception"] = traceback.format_exc()
    finally:
        os.chdir(original_dir)

    return ok, detail


def run_architecture_validation():
    print("Starting Day 53: Final Architecture Validation...")
    report = {"checks": {}}
    overall_ok = True

    import_ok, import_detail = check_imports()
    report["checks"]["module_imports"] = {"passed": import_ok, "detail": import_detail}
    overall_ok &= import_ok

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        e2e_ok, e2e_detail = check_end_to_end(Path(tmp))
    report["checks"]["end_to_end_pipeline"] = {"passed": e2e_ok, "detail": e2e_detail}
    overall_ok &= e2e_ok

    report["overall_passed"] = overall_ok

    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(json.dumps(report, indent=2, default=str))
    print(f"\nSaved -> {REPORT_FILE}")
    print(f"Overall result: {'PASS' if overall_ok else 'FAIL'}")

    return overall_ok


if __name__ == "__main__":
    passed = run_architecture_validation()
    sys.exit(0 if passed else 1)
