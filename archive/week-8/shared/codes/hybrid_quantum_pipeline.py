"""
hybrid_quantum_pipeline.py
Week 8 - Day 50: Unified Quantum Representation Integration

Brings together every feature family produced in Weeks 6-7 into one
standardized hybrid representation for the complete architecture:

  - quantum states        (quantum_representation_package/quantum_representation_features.csv
                            -> Fidelity, Trace Similarity, Quantum Overlap, State Correlation)
  - quantum attention      (same file -> Quantum Attention Weights, State-Aware Attention,
                            Coherence Attention Maps)
  - quantum propagation    (same file -> State Diffusion, Coherence Flow, Information Transport)
  - quantum graph topology (quantum_graph_features.csv -> quantum_density, quantum_connectivity,
                            quantum_entropy, quantum_centrality, quantum_spectral_gap)
  - classical graph/topology (merged_29_features.csv -> graph_*, community_*, spectral_*, etc.)
  - entropy features       (merged_29_features.csv -> any *entropy* column not already claimed)
  - interaction features   (merged_29_features.csv -> everything else: topic/contradiction/
                            semantic-interaction columns from the original entanglement matrices)

Design notes
------------
This module does NOT invent new numbers - it is strictly an integration layer.
Every value in unified_quantum_features.csv traces back to a Week 6 or Week 7
output file. That traceability matters for reproducibility and for the
explainability work in Day 52.

Output:
  unified_quantum_features.csv   - one row per story_id, every feature, single label column
  feature_manifest.json          - which category each column belongs to (used downstream
                                    by hybrid_fusion_engine.py and quantum_explainability.py)
"""

import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

# =============================================================================
# 0. PATHS
# =============================================================================
CLASSICAL_FILE = Path("merged_29_features.csv")
QUANTUM_GRAPH_FILE = Path("quantum_graph_features.csv")
QUANTUM_REPRESENTATION_FILE = Path("quantum_representation_package/quantum_representation_features.csv")

OUTPUT_CSV = Path("unified_quantum_features.csv")
MANIFEST_JSON = Path("feature_manifest.json")

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"

# =============================================================================
# 1. EXPLICIT FEATURE-CATEGORY DEFINITIONS
#    (mirrors the naming conventions already used in Week 6 / Week 7 code)
# =============================================================================
QUANTUM_STATE_FEATURES = [
    "Fidelity", "Trace Similarity", "Quantum Overlap", "State Correlation",
]

QUANTUM_ATTENTION_FEATURES = [
    "Quantum Attention Weights", "State-Aware Attention", "Coherence Attention Maps",
]

QUANTUM_PROPAGATION_FEATURES = [
    "State Diffusion", "Coherence Flow", "Information Transport",
]

QUANTUM_GRAPH_FEATURES = [
    "quantum_density", "quantum_connectivity", "quantum_entropy",
    "quantum_centrality", "quantum_spectral_gap",
]

GRAPH_TOPOLOGY_FEATURES = [
    # core graph (Bhaskar)
    "graph_density", "graph_coherence_score", "pagerank_max", "degree_centrality_max",
    # community (Jayasri)
    "community_count", "modularity", "largest_community", "community_ratio",
    # topology (Jayasri)
    "graph_diameter", "avg_shortest_path", "graph_radius", "bridge_edge_count",
    "fragmentation_score", "component_ratio", "component_count", "disconnected_nodes",
    # spectral (Bhaskar)
    "spectral_entropy", "fiedler_value", "b_graph_coherence_score",
]

CLAIMED = set(
    QUANTUM_STATE_FEATURES + QUANTUM_ATTENTION_FEATURES + QUANTUM_PROPAGATION_FEATURES
    + QUANTUM_GRAPH_FEATURES + GRAPH_TOPOLOGY_FEATURES + [ID_COLUMN, LABEL_COLUMN]
)


def categorize_column(col: str) -> str:
    """Assign every remaining classical column to entropy or interaction."""
    if col in QUANTUM_STATE_FEATURES:
        return "quantum_state"
    if col in QUANTUM_ATTENTION_FEATURES:
        return "quantum_attention"
    if col in QUANTUM_PROPAGATION_FEATURES:
        return "quantum_propagation"
    if col in QUANTUM_GRAPH_FEATURES:
        return "quantum_graph"
    if col in GRAPH_TOPOLOGY_FEATURES:
        return "graph_topology"
    if "entropy" in col.lower():
        return "entropy"
    return "interaction"


# =============================================================================
# 2. LOADING + MERGING
# =============================================================================
def load_sources():
    missing = [p for p in (CLASSICAL_FILE, QUANTUM_GRAPH_FILE, QUANTUM_REPRESENTATION_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required Week 6/7 outputs: "
            + ", ".join(str(m) for m in missing)
            + ". Run the Week 6 and Week 7 pipelines first."
        )

    classical_df = pd.read_csv(CLASSICAL_FILE)
    quantum_graph_df = pd.read_csv(QUANTUM_GRAPH_FILE)
    quantum_repr_df = pd.read_csv(QUANTUM_REPRESENTATION_FILE)

    return classical_df, quantum_graph_df, quantum_repr_df


def merge_all(classical_df, quantum_graph_df, quantum_repr_df):
    """Inner-join all three sources on story_id. Keeps exactly one label column."""
    # quantum_repr_df carries its own 'label' column (from quantum_states.pkl) - drop
    # it before merging so we don't get label_x / label_y duplication.
    quantum_repr_df = quantum_repr_df.drop(columns=[LABEL_COLUMN], errors="ignore")

    merged = classical_df.merge(quantum_graph_df, on=ID_COLUMN, how="inner", validate="one_to_one")
    merged = merged.merge(quantum_repr_df, on=ID_COLUMN, how="inner", validate="one_to_one")

    return merged


# =============================================================================
# 3. MAIN PIPELINE
# =============================================================================
def run_hybrid_quantum_pipeline():
    print("Starting Day 50: Hybrid Quantum Pipeline Integration...")

    classical_df, quantum_graph_df, quantum_repr_df = load_sources()

    classical_ids = set(classical_df[ID_COLUMN])
    qg_ids = set(quantum_graph_df[ID_COLUMN])
    qr_ids = set(quantum_repr_df[ID_COLUMN])
    common_ids = classical_ids & qg_ids & qr_ids

    if len(common_ids) < len(classical_ids):
        print(f"Warning: {len(classical_ids) - len(common_ids)} story_ids dropped "
              f"during integration (not present in all three sources).")

    unified = merge_all(classical_df, quantum_graph_df, quantum_repr_df)

    # Build feature manifest
    feature_cols = [c for c in unified.columns if c not in (ID_COLUMN, LABEL_COLUMN)]
    manifest = {"categories": {}, "column_category": {}}
    for col in feature_cols:
        cat = categorize_column(col)
        manifest["categories"].setdefault(cat, []).append(col)
        manifest["column_category"][col] = cat

    manifest["n_stories"] = len(unified)
    manifest["n_features_total"] = len(feature_cols)
    manifest["category_counts"] = {k: len(v) for k, v in manifest["categories"].items()}

    unified.to_csv(OUTPUT_CSV, index=False)
    with open(MANIFEST_JSON, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Unified representation saved -> {OUTPUT_CSV} ({len(unified)} stories, {len(feature_cols)} features)")
    print("Feature category breakdown:")
    for cat, cols in manifest["categories"].items():
        print(f"  {cat:<20} {len(cols):>3} features")
    print(f"Feature manifest saved -> {MANIFEST_JSON}")

    return unified, manifest


if __name__ == "__main__":
    run_hybrid_quantum_pipeline()
