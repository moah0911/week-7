"""
final_quantum_results.py
Week 8 - Day 55: Final Experimental Consolidation

Consolidates every experimental result produced across Weeks 6, 7 and 8 into
one unified experimental repository. This script does not re-run any
experiments; it aggregates whatever result files are present on disk so
running it after a full pipeline execution (Weeks 6 -> 8) produces the final
publication-ready result tables.

Source files consulted (only files that exist are used; missing files are
reported, not fatal):
  Week 6  : comparison_results.csv, ablation_results.csv,
            full_fusion_feature_importance.csv
  Week 7  : ablation_study_results.csv (Day 48 granular ablation)
  Week 8  : hybrid_fusion_comparison.csv (Day 51), explainability_results.csv,
            quantum_importance_ranking.csv (Day 52), unified_quantum_features.csv,
            architecture_validation_report.json, integration_report.json,
            runtime_report.csv (Day 53)

Outputs:
  final_results_summary.csv      - one row per experiment/configuration across all weeks
  final_ablation_summary.csv     - every ablation study run, normalized to one schema
  final_feature_importance.csv   - every feature-importance / SHAP result, normalized
  final_statistics.csv           - descriptive statistics of the unified feature set
  final_model_comparison.csv     - every model/configuration comparison in one table
"""

import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

# Week 6 sources
COMPARISON_RESULTS = Path("comparison_results.csv")
ABLATION_RESULTS_W6 = Path("ablation_results.csv")
FEATURE_IMPORTANCE_W6 = Path("full_fusion_feature_importance.csv")

# Week 7 sources
ABLATION_STUDY_W7 = Path("ablation_study_results.csv")

# Week 8 sources
HYBRID_FUSION_COMPARISON = Path("hybrid_fusion_comparison.csv")
EXPLAINABILITY_RESULTS = Path("explainability_results.csv")
QUANTUM_IMPORTANCE_RANKING = Path("quantum_importance_ranking.csv")
UNIFIED_FEATURES = Path("unified_quantum_features.csv")
ARCH_VALIDATION_REPORT = Path("architecture_validation_report.json")
INTEGRATION_REPORT = Path("integration_report.json")
RUNTIME_REPORT = Path("runtime_report.csv")

# Outputs
FINAL_RESULTS_SUMMARY = Path("final_results_summary.csv")
FINAL_ABLATION_SUMMARY = Path("final_ablation_summary.csv")
FINAL_FEATURE_IMPORTANCE = Path("final_feature_importance.csv")
FINAL_STATISTICS = Path("final_statistics.csv")
FINAL_MODEL_COMPARISON = Path("final_model_comparison.csv")

ID_COLUMN = "story_id"
LABEL_COLUMN = "label"


def _safe_read_csv(path: Path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"Warning: could not read {path}: {e}")
    else:
        print(f"Note: {path} not found - skipped.")
    return None


# =============================================================================
# 1. FINAL RESULTS SUMMARY - every experiment across all three weeks, one schema
# =============================================================================
def build_final_results_summary():
    rows = []

    df = _safe_read_csv(COMPARISON_RESULTS)
    if df is not None:
        for _, r in df.iterrows():
            rows.append({"week": 6, "stage": "classical_vs_quantum_graph", "experiment": r.get("feature_set"),
                         "accuracy": r.get("accuracy_mean"), "roc_auc": r.get("roc_auc_mean"),
                         "ranking_quality": r.get("ranking_quality_mean")})

    df = _safe_read_csv(ABLATION_RESULTS_W6)
    if df is not None:
        for _, r in df.iterrows():
            rows.append({"week": 6, "stage": "quantum_ablation", "experiment": r.get("configuration"),
                         "accuracy": r.get("accuracy_mean"), "roc_auc": r.get("roc_auc_mean"),
                         "ranking_quality": r.get("ranking_quality_mean")})

    df = _safe_read_csv(ABLATION_STUDY_W7)
    if df is not None:
        for _, r in df.iterrows():
            rows.append({"week": 7, "stage": "integration_ablation", "experiment": r.get("Configuration"),
                         "accuracy": r.get("Mean Accuracy"), "roc_auc": None, "ranking_quality": None})

    df = _safe_read_csv(HYBRID_FUSION_COMPARISON)
    if df is not None:
        for _, r in df.iterrows():
            rows.append({"week": 8, "stage": "hybrid_fusion", "experiment": r.get("configuration"),
                         "accuracy": r.get("accuracy_mean"), "roc_auc": r.get("roc_auc_mean"),
                         "ranking_quality": r.get("ranking_quality_mean")})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(FINAL_RESULTS_SUMMARY, index=False)
    print(f"Saved -> {FINAL_RESULTS_SUMMARY} ({len(summary_df)} experiment rows across weeks 6-8)")
    return summary_df


# =============================================================================
# 2. FINAL ABLATION SUMMARY
# =============================================================================
def build_final_ablation_summary():
    frames = []

    df = _safe_read_csv(ABLATION_RESULTS_W6)
    if df is not None:
        df = df.rename(columns={"configuration": "configuration"})
        df["source"] = "week6_quantum_ablation_study"
        frames.append(df)

    df = _safe_read_csv(ABLATION_STUDY_W7)
    if df is not None:
        df = df.rename(columns={"Configuration": "configuration", "Mean Accuracy": "accuracy_mean"})
        df["source"] = "week7_integration_ablation_study"
        frames.append(df)

    df = _safe_read_csv(HYBRID_FUSION_COMPARISON)
    if df is not None:
        df = df.copy()
        df["source"] = "week8_hybrid_fusion_comparison"
        frames.append(df)

    if not frames:
        print("No ablation source files found - final_ablation_summary.csv not written.")
        return None

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.to_csv(FINAL_ABLATION_SUMMARY, index=False)
    print(f"Saved -> {FINAL_ABLATION_SUMMARY} ({len(combined)} rows from {len(frames)} sources)")
    return combined


# =============================================================================
# 3. FINAL FEATURE IMPORTANCE
# =============================================================================
def build_final_feature_importance():
    frames = []

    df = _safe_read_csv(FEATURE_IMPORTANCE_W6)
    if df is not None:
        df = df.rename(columns={"importance": "score"})
        df["metric"] = "random_forest_gini_importance"
        df["source"] = "week6_full_fusion_feature_importance"
        frames.append(df[["feature", "score", "metric", "source"]])

    df = _safe_read_csv(EXPLAINABILITY_RESULTS)
    if df is not None:
        df = df.rename(columns={"mean_abs_shap": "score"})
        df["metric"] = "mean_abs_shap"
        df["source"] = "week8_quantum_explainability"
        keep_cols = [c for c in ["feature", "score", "metric", "source", "category"] if c in df.columns]
        frames.append(df[keep_cols])

    if not frames:
        print("No feature-importance source files found - final_feature_importance.csv not written.")
        return None

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values("score", ascending=False)
    combined.to_csv(FINAL_FEATURE_IMPORTANCE, index=False)
    print(f"Saved -> {FINAL_FEATURE_IMPORTANCE} ({len(combined)} rows from {len(frames)} sources)")
    return combined


# =============================================================================
# 4. FINAL STATISTICS - descriptive stats of the unified feature set
# =============================================================================
def build_final_statistics():
    df = _safe_read_csv(UNIFIED_FEATURES)
    if df is None:
        print("unified_quantum_features.csv not found - final_statistics.csv not written.")
        return None

    feature_cols = [c for c in df.columns if c not in (ID_COLUMN, LABEL_COLUMN)]
    stats = df[feature_cols].describe().T.reset_index().rename(columns={"index": "feature"})

    if LABEL_COLUMN in df.columns:
        by_label_mean = df.groupby(LABEL_COLUMN)[feature_cols].mean().T
        by_label_mean.columns = [f"mean_label_{c}" for c in by_label_mean.columns]
        stats = stats.merge(by_label_mean.reset_index().rename(columns={"index": "feature"}),
                             on="feature", how="left")

    stats.to_csv(FINAL_STATISTICS, index=False)
    print(f"Saved -> {FINAL_STATISTICS} ({len(stats)} features described)")
    return stats


# =============================================================================
# 5. FINAL MODEL COMPARISON
# =============================================================================
def build_final_model_comparison():
    frames = []

    df = _safe_read_csv(COMPARISON_RESULTS)
    if df is not None:
        df = df.rename(columns={"feature_set": "configuration"})
        df["stage"] = "week6_classical_vs_quantum"
        frames.append(df)

    df = _safe_read_csv(HYBRID_FUSION_COMPARISON)
    if df is not None:
        df = df.copy()
        df["stage"] = "week8_hybrid_fusion"
        frames.append(df)

    if not frames:
        print("No model comparison source files found - final_model_comparison.csv not written.")
        return None

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.sort_values("roc_auc_mean", ascending=False, na_position="last")
    combined.to_csv(FINAL_MODEL_COMPARISON, index=False)
    print(f"Saved -> {FINAL_MODEL_COMPARISON} ({len(combined)} rows)")
    return combined


# =============================================================================
# 6. VALIDATION / RUNTIME ROLLUP (printed only - informs publication_summary.md)
# =============================================================================
def print_validation_rollup():
    for path, label in [(ARCH_VALIDATION_REPORT, "Architecture validation"),
                         (INTEGRATION_REPORT, "Integration check")]:
        if path.exists():
            with open(path) as f:
                report = json.load(f)
            status = "PASS" if report.get("overall_passed") else "FAIL"
            print(f"{label}: {status} (see {path})")
        else:
            print(f"{label}: report not found ({path})")

    df = _safe_read_csv(RUNTIME_REPORT)
    if df is not None:
        total = df["elapsed_seconds"].sum()
        print(f"Total measured pipeline runtime: {total:.2f}s (see {RUNTIME_REPORT})")


# =============================================================================
# MAIN
# =============================================================================
def run_final_consolidation():
    print("Starting Day 55: Final Experimental Consolidation...")
    build_final_results_summary()
    build_final_ablation_summary()
    build_final_feature_importance()
    build_final_statistics()
    build_final_model_comparison()
    print()
    print_validation_rollup()
    print("\nDay 55 consolidation complete.")


if __name__ == "__main__":
    run_final_consolidation()
