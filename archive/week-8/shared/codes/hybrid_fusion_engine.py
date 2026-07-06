"""
hybrid_fusion_engine.py
Week 8 - Day 51: Hybrid Quantum-Classical Fusion

Consumes unified_quantum_features.csv (Day 50) + feature_manifest.json and
determines the optimal way to combine the seven feature categories:
  entropy, interaction, graph_topology, quantum_graph,
  quantum_state, quantum_attention, quantum_propagation

Three fusion strategies are implemented and compared, in addition to the
classical-only / quantum-only baselines carried over from Week 6/7:

  1. weighted_fusion   - fixed, human-assigned category weights (expert prior)
  2. learned_fusion    - stacked generalization: an out-of-fold base model per
                          category feeds a logistic-regression meta-learner
  3. adaptive_fusion   - category weights derived from each category's own
                          cross-validated ROC-AUC (softmax-normalized), so the
                          fusion adapts to whichever categories are actually
                          informative for this dataset

All four configurations (classical, quantum, weighted, learned, adaptive) are
evaluated with the same StratifiedKFold splits so the comparison isolates the
effect of the fusion strategy, not incidental data or model differences -
consistent with the evaluation discipline used in Week 6 Day 41 and Week 7 Day 48.

Outputs:
  hybrid_fusion_comparison.csv   - mean/std accuracy, ROC-AUC, ranking quality per strategy
  hybrid_prediction_results.csv  - held-out predictions/probabilities from the best strategy
  hybrid_quantum_model.pkl       - final model trained on all data with the winning strategy
  hybrid_scaler.pkl              - fitted StandardScaler used by the final model
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

UNIFIED_FILE = Path("unified_quantum_features.csv")
MANIFEST_FILE = Path("feature_manifest.json")

COMPARISON_OUTPUT = Path("hybrid_fusion_comparison.csv")
PREDICTIONS_OUTPUT = Path("hybrid_prediction_results.csv")
MODEL_OUTPUT = Path("hybrid_quantum_model.pkl")
SCALER_OUTPUT = Path("hybrid_scaler.pkl")

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"
N_FOLDS = 5
RANDOM_STATE = 42

# Expert-prior weights for weighted_fusion. Quantum representation categories
# are weighted higher because Week 7 Day 48 ablation showed them to be the
# strongest individual contributors; graph_topology and entropy retain solid
# weight because Week 6 established them as a reliable classical baseline.
CATEGORY_WEIGHTS = {
    "quantum_state": 1.4,
    "quantum_attention": 1.3,
    "quantum_propagation": 1.2,
    "quantum_graph": 1.1,
    "graph_topology": 1.0,
    "entropy": 0.9,
    "interaction": 0.8,
}


# =============================================================================
# 1. LOADING
# =============================================================================
def load_unified():
    if not UNIFIED_FILE.exists() or not MANIFEST_FILE.exists():
        raise FileNotFoundError(
            "unified_quantum_features.csv / feature_manifest.json not found. "
            "Run hybrid_quantum_pipeline.py (Day 50) first."
        )
    df = pd.read_csv(UNIFIED_FILE)
    with open(MANIFEST_FILE) as f:
        manifest = json.load(f)
    return df, manifest["categories"]


def classical_quantum_split(categories):
    classical_cats = ["entropy", "interaction", "graph_topology"]
    quantum_cats = ["quantum_graph", "quantum_state", "quantum_attention", "quantum_propagation"]
    classical_cols = sum((categories.get(c, []) for c in classical_cats), [])
    quantum_cols = sum((categories.get(c, []) for c in quantum_cats), [])
    return classical_cols, quantum_cols


# =============================================================================
# 2. FUSION STRATEGIES
# =============================================================================
def build_weighted_features(df, categories, weights=CATEGORY_WEIGHTS):
    """Z-score every feature within its category, then scale by the category
    weight before returning the concatenated feature block. This lets a
    downstream linear-ish model reflect prior confidence in each category
    without discarding any raw signal."""
    scaler = StandardScaler()
    blocks = []
    for cat, cols in categories.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        w = weights.get(cat, 1.0)
        z = scaler.fit_transform(df[cols])
        blocks.append(pd.DataFrame(z * w, columns=cols, index=df.index))
    return pd.concat(blocks, axis=1)


def learned_fusion_features(df, categories, y, n_folds=N_FOLDS, random_state=RANDOM_STATE):
    """Stacked generalization: for each category, train a base LogisticRegression
    with out-of-fold predictions so the meta-features don't leak label information
    from the same rows they'll be used to predict."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    meta = pd.DataFrame(index=df.index)

    for cat, cols in categories.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        oof = np.zeros(len(df))
        for train_idx, test_idx in skf.split(df[cols], y):
            scaler = StandardScaler()
            X_train = scaler.fit_transform(df[cols].iloc[train_idx])
            X_test = scaler.transform(df[cols].iloc[test_idx])
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
            clf.fit(X_train, y.iloc[train_idx])
            oof[test_idx] = clf.predict_proba(X_test)[:, 1]
        meta[f"{cat}_meta_score"] = oof

    return meta


def adaptive_fusion_features(df, categories, y, n_folds=N_FOLDS, random_state=RANDOM_STATE):
    """Weight each category by its own cross-validated ROC-AUC (softmax
    normalized), so categories that are actually predictive on THIS dataset
    dominate the fused representation - the weighting adapts to the data
    instead of relying on a fixed expert prior."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    category_auc = {}

    for cat, cols in categories.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        aucs = []
        for train_idx, test_idx in skf.split(df[cols], y):
            clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
            clf.fit(df[cols].iloc[train_idx], y.iloc[train_idx])
            probs = clf.predict_proba(df[cols].iloc[test_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[test_idx], probs))
        category_auc[cat] = float(np.mean(aucs))

    # softmax normalize AUC scores into adaptive weights
    auc_values = np.array(list(category_auc.values()))
    exp_scores = np.exp((auc_values - auc_values.max()) * 5.0)  # temperature=5 sharpens the weighting
    adaptive_weights = dict(zip(category_auc.keys(), exp_scores / exp_scores.sum()))

    scaler = StandardScaler()
    blocks = []
    for cat, cols in categories.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        w = adaptive_weights[cat]
        z = scaler.fit_transform(df[cols])
        blocks.append(pd.DataFrame(z * w, columns=cols, index=df.index))

    return pd.concat(blocks, axis=1), adaptive_weights, category_auc


# =============================================================================
# 3. EVALUATION
# =============================================================================
def evaluate(X, y, n_folds=N_FOLDS, random_state=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    accs, aucs, aps = [], [], []
    for train_idx, test_idx in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=150, random_state=random_state)
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = clf.predict(X.iloc[test_idx])
        probs = clf.predict_proba(X.iloc[test_idx])[:, 1]
        accs.append(accuracy_score(y.iloc[test_idx], preds))
        aucs.append(roc_auc_score(y.iloc[test_idx], probs))
        aps.append(average_precision_score(y.iloc[test_idx], probs))
    return {
        "accuracy_mean": np.mean(accs), "accuracy_std": np.std(accs),
        "roc_auc_mean": np.mean(aucs), "roc_auc_std": np.std(aucs),
        "ranking_quality_mean": np.mean(aps), "ranking_quality_std": np.std(aps),
    }


# =============================================================================
# 4. MAIN
# =============================================================================
def run_hybrid_fusion_engine():
    print("Starting Day 51: Hybrid Quantum-Classical Fusion...")
    df, categories = load_unified()
    y = df[LABEL_COLUMN]
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes

    classical_cols, quantum_cols = classical_quantum_split(categories)

    results = []
    results.append({"configuration": "classical_only", "n_features": len(classical_cols),
                     **evaluate(df[classical_cols], y)})
    results.append({"configuration": "quantum_only", "n_features": len(quantum_cols),
                     **evaluate(df[quantum_cols], y)})

    weighted_X = build_weighted_features(df, categories)
    results.append({"configuration": "hybrid_weighted_fusion", "n_features": weighted_X.shape[1],
                     **evaluate(weighted_X, y)})

    learned_X = learned_fusion_features(df, categories, y)
    results.append({"configuration": "hybrid_learned_fusion", "n_features": learned_X.shape[1],
                     **evaluate(learned_X, y)})

    adaptive_X, adaptive_weights, category_auc = adaptive_fusion_features(df, categories, y)
    results.append({"configuration": "hybrid_adaptive_fusion", "n_features": adaptive_X.shape[1],
                     **evaluate(adaptive_X, y)})

    # naive full concatenation as a reference point
    all_cols = classical_cols + quantum_cols
    results.append({"configuration": "full_fusion_unweighted", "n_features": len(all_cols),
                     **evaluate(df[all_cols], y)})

    comparison_df = pd.DataFrame(results).sort_values("roc_auc_mean", ascending=False)
    comparison_df.to_csv(COMPARISON_OUTPUT, index=False)
    print(comparison_df.to_string(index=False))
    print(f"Saved -> {COMPARISON_OUTPUT}")

    print("\nAdaptive fusion category weights (softmax of CV ROC-AUC):")
    for cat, w in sorted(adaptive_weights.items(), key=lambda kv: -kv[1]):
        print(f"  {cat:<20} weight={w:.3f}  cv_auc={category_auc[cat]:.3f}")

    # ------------------------------------------------------------------
    # Train the final model using whichever strategy scored best, then
    # persist model + scaler + a held-out prediction table.
    # ------------------------------------------------------------------
    best_strategy = comparison_df.iloc[0]["configuration"]
    print(f"\nBest strategy: {best_strategy}")

    strategy_features = {
        "classical_only": df[classical_cols],
        "quantum_only": df[quantum_cols],
        "hybrid_weighted_fusion": weighted_X,
        "hybrid_learned_fusion": learned_X,
        "hybrid_adaptive_fusion": adaptive_X,
        "full_fusion_unweighted": df[all_cols],
    }
    X_final = strategy_features[best_strategy]

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X_final, y, df[ID_COLUMN], test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    final_model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    final_model.fit(X_train_scaled, y_train)

    test_probs = final_model.predict_proba(X_test_scaled)[:, 1]
    test_preds = final_model.predict(X_test_scaled)

    predictions_df = pd.DataFrame({
        ID_COLUMN: id_test.values,
        "true_label": y_test.values,
        "predicted_label": test_preds,
        "predicted_probability": test_probs,
        "fusion_strategy": best_strategy,
    })
    predictions_df.to_csv(PREDICTIONS_OUTPUT, index=False)
    print(f"Saved -> {PREDICTIONS_OUTPUT}")

    with open(MODEL_OUTPUT, "wb") as f:
        pickle.dump({"model": final_model, "strategy": best_strategy, "feature_columns": list(X_final.columns)}, f)
    with open(SCALER_OUTPUT, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Saved -> {MODEL_OUTPUT}, {SCALER_OUTPUT}")

    test_auc = roc_auc_score(y_test, test_probs)
    print(f"Held-out test ROC-AUC ({best_strategy}): {test_auc:.4f}")

    return comparison_df, predictions_df


if __name__ == "__main__":
    run_hybrid_fusion_engine()
