"""
quantum_explainability.py
Week 8 - Day 52: Explainability Framework

Publication-quality interpretability for the complete hybrid model. Builds on
the SHAP workflow already used in Week 6 (XGBoost + shap.TreeExplainer) but
extends it in three directions requested for the final architecture:

  1. SHAP explanations + global feature attribution   -> explainability_results.csv
  2. Attention visualization (Week 7 attention block)  -> attention_analysis.csv
  3. Propagation visualization (Week 7 propagation)    -> propagation_analysis.csv
  4. Quantum importance ranking (SHAP restricted to
     quantum-only categories, so quantum contribution
     can be reported independently of classical features)

Uses matplotlib's non-interactive "Agg" backend so it can run headlessly in a
pipeline/CI context; PNG figures are only produced if a display-capable run
wants them (guarded so the script never crashes in a headless environment).
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

UNIFIED_FILE = Path("unified_quantum_features.csv")
MANIFEST_FILE = Path("feature_manifest.json")

EXPLAINABILITY_OUTPUT = Path("explainability_results.csv")
ATTENTION_OUTPUT = Path("attention_analysis.csv")
PROPAGATION_OUTPUT = Path("propagation_analysis.csv")
QUANTUM_RANKING_OUTPUT = Path("quantum_importance_ranking.csv")
SHAP_SUMMARY_FIG = Path("shap_summary_plot.png")

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"
RANDOM_STATE = 42

QUANTUM_CATEGORIES = ["quantum_graph", "quantum_state", "quantum_attention", "quantum_propagation"]


# =============================================================================
# 1. LOAD
# =============================================================================
def load_unified():
    if not UNIFIED_FILE.exists() or not MANIFEST_FILE.exists():
        raise FileNotFoundError("Run hybrid_quantum_pipeline.py (Day 50) first.")
    df = pd.read_csv(UNIFIED_FILE)
    with open(MANIFEST_FILE) as f:
        manifest = json.load(f)
    return df, manifest["categories"]


# =============================================================================
# 2. SHAP EXPLANATIONS + GLOBAL ATTRIBUTION
# =============================================================================
def compute_shap_explanations(df, feature_cols, category_lookup):
    X = df[feature_cols]
    y = df[LABEL_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=5,
                               random_state=RANDOM_STATE, eval_metric="logloss")
    model.fit(X_train, y_train)

    if not SHAP_AVAILABLE:
        print("Warning: shap not installed - falling back to XGBoost gain importance.")
        importances = model.feature_importances_
        mean_abs_shap = importances / (importances.sum() + 1e-12)
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        try:
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
            plt.title("Hybrid Model - Global Feature Importance (SHAP)")
            plt.tight_layout()
            plt.savefig(SHAP_SUMMARY_FIG, dpi=150)
            plt.close()
        except Exception as e:
            print(f"Could not render SHAP summary figure: {e}")

    attribution_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
        "category": [category_lookup.get(c, "unknown") for c in feature_cols],
    }).sort_values("mean_abs_shap", ascending=False)

    attribution_df.to_csv(EXPLAINABILITY_OUTPUT, index=False)
    print(f"Saved -> {EXPLAINABILITY_OUTPUT}")

    return attribution_df, model


# =============================================================================
# 3. QUANTUM IMPORTANCE RANKING
# =============================================================================
def quantum_importance_ranking(attribution_df):
    quantum_df = attribution_df[attribution_df["category"].isin(QUANTUM_CATEGORIES)].copy()
    quantum_df["share_of_quantum_importance"] = (
        quantum_df["mean_abs_shap"] / (quantum_df["mean_abs_shap"].sum() + 1e-12)
    )
    quantum_df = quantum_df.sort_values("mean_abs_shap", ascending=False)
    quantum_df.to_csv(QUANTUM_RANKING_OUTPUT, index=False)
    print(f"Saved -> {QUANTUM_RANKING_OUTPUT}")

    category_totals = attribution_df.groupby("category")["mean_abs_shap"].sum().sort_values(ascending=False)
    print("\nTotal SHAP attribution by category:")
    for cat, total in category_totals.items():
        marker = " (quantum)" if cat in QUANTUM_CATEGORIES else ""
        print(f"  {cat:<20} {total:.4f}{marker}")

    return quantum_df


# =============================================================================
# 4. ATTENTION VISUALIZATION / ANALYSIS
# =============================================================================
def analyze_attention(df, categories):
    cols = [c for c in categories.get("quantum_attention", []) if c in df.columns]
    if not cols:
        print("No quantum_attention columns found - skipping attention analysis.")
        return None

    grouped = df.groupby(LABEL_COLUMN)[cols].agg(["mean", "std", "min", "max"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    grouped = grouped.reset_index()
    grouped.to_csv(ATTENTION_OUTPUT, index=False)
    print(f"Saved -> {ATTENTION_OUTPUT}")

    try:
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4))
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            for label_val in sorted(df[LABEL_COLUMN].unique()):
                subset = df[df[LABEL_COLUMN] == label_val][col]
                ax.hist(subset, bins=20, alpha=0.6, label=f"label={label_val}")
            ax.set_title(col)
            ax.legend()
        plt.tight_layout()
        plt.savefig("attention_distributions.png", dpi=150)
        plt.close()
    except Exception as e:
        print(f"Could not render attention distribution figure: {e}")

    return grouped


# =============================================================================
# 5. PROPAGATION VISUALIZATION / ANALYSIS
# =============================================================================
def analyze_propagation(df, categories):
    cols = [c for c in categories.get("quantum_propagation", []) if c in df.columns]
    if not cols:
        print("No quantum_propagation columns found - skipping propagation analysis.")
        return None

    grouped = df.groupby(LABEL_COLUMN)[cols].agg(["mean", "std", "min", "max"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    grouped = grouped.reset_index()
    grouped.to_csv(PROPAGATION_OUTPUT, index=False)
    print(f"Saved -> {PROPAGATION_OUTPUT}")

    try:
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4))
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            for label_val in sorted(df[LABEL_COLUMN].unique()):
                subset = df[df[LABEL_COLUMN] == label_val][col]
                ax.hist(subset, bins=20, alpha=0.6, label=f"label={label_val}")
            ax.set_title(col)
            ax.legend()
        plt.tight_layout()
        plt.savefig("propagation_distributions.png", dpi=150)
        plt.close()
    except Exception as e:
        print(f"Could not render propagation distribution figure: {e}")

    return grouped


# =============================================================================
# 6. MAIN
# =============================================================================
def run_quantum_explainability():
    print("Starting Day 52: Quantum Explainability Framework...")
    df, categories = load_unified()

    feature_cols = [c for c in df.columns if c not in (ID_COLUMN, LABEL_COLUMN)]
    category_lookup = {col: cat for cat, cols in categories.items() for col in cols}

    attribution_df, model = compute_shap_explanations(df, feature_cols, category_lookup)
    quantum_importance_ranking(attribution_df)
    analyze_attention(df, categories)
    analyze_propagation(df, categories)

    print("\nTop 10 most important features overall:")
    print(attribution_df.head(10).to_string(index=False))

    return attribution_df


if __name__ == "__main__":
    run_quantum_explainability()
