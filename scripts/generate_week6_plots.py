"""Generate all plots for the Week 6 LaTeX report.

Reads result JSONs and produces PNG figures under report/figures/.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "report/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_reproducibility_variance():
    """Grouped bar chart: AUC mean +/- std for 3 datasets."""
    data = load_json("results/reproducibility/reproducibility_results.json")
    datasets = ["ROCStories", "DCwiki", "DCchat"]
    auc_means = [data[d]["overall_statistics"]["roc_auc"]["mean"] for d in datasets]
    auc_stds = [data[d]["overall_statistics"]["roc_auc"]["std"] for d in datasets]
    f1_means = [data[d]["overall_statistics"]["f1_score"]["mean"] for d in datasets]
    f1_stds = [data[d]["overall_statistics"]["f1_score"]["std"] for d in datasets]

    x = np.arange(len(datasets))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, auc_means, width, yerr=auc_stds,
                   label="ROC-AUC", color="#2196F3", capsize=4)
    bars2 = ax.bar(x + width / 2, f1_means, width, yerr=f1_stds,
                   label="F1 Score", color="#FF9800", capsize=4)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Reproducibility: Metric Variance Across 10 Seeds (5-Fold CV)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/reproducibility_variance.png", dpi=150)
    plt.close()
    print(f"  Saved {FIG_DIR}/reproducibility_variance.png")


def plot_failure_taxonomy_pie():
    """Pie chart: failure category distribution per dataset."""
    data = load_json("results/failure_analysis/error_taxonomy_results.json")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#E53935", "#1E88E5", "#43A047", "#FB8C00", "#8E24AA", "#757575"]
    for ax, ds in zip(axes, ["ROCStories", "DCwiki", "DCchat"]):
        block = data[ds]
        counts = block["category_counts"]
        labels = list(counts.keys())
        sizes = list(counts.values())
        wedges, texts, autotexts = ax.pie(
            sizes, labels=None, autopct="%1.1f%%",
            colors=colors[: len(labels)], startangle=90,
            textprops={"fontsize": 9}
        )
        ax.set_title(f"{ds}\n({block['n_errors']} errors)", fontsize=11)
        ax.legend(labels, loc="lower left", fontsize=8, framealpha=0.8)
    fig.suptitle("Error Taxonomy: Failure Category Distribution", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/failure_taxonomy_pie.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {FIG_DIR}/failure_taxonomy_pie.png")


def plot_robustness_degradation():
    """Grouped bar chart: mean AUC drop per tier (RF vs LR)."""
    data = load_json("results/robustness_certification/robustness_certification_results.json")
    tiers = list(data["tiers"].keys())
    rf_means = []
    lr_means = []
    for tier in tiers:
        results = data["tiers"][tier]["results"]
        rf_degs = [r["auc_degradation"] for r in results if r["classifier"] == "RandomForest"]
        lr_degs = [r["auc_degradation"] for r in results if r["classifier"] == "LogisticRegression"]
        rf_means.append(np.mean(rf_degs) if rf_degs else 0)
        lr_means.append(np.mean(lr_degs) if lr_degs else 0)

    x = np.arange(len(tiers))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, rf_means, width, label="Random Forest", color="#4CAF50")
    ax.bar(x + width / 2, lr_means, width, label="Logistic Regression", color="#2196F3")
    ax.set_ylabel("Mean AUC Degradation", fontsize=12)
    ax.set_title("Robustness Certification: Degradation by Corruption Tier", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ").title() for t in tiers], fontsize=10)
    ax.legend(fontsize=11)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)
    for i, (rf, lr) in enumerate(zip(rf_means, lr_means)):
        ax.text(i - width / 2, rf + 0.0003, f"{rf:+.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, lr + 0.0003, f"{lr:+.4f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/robustness_degradation.png", dpi=150)
    plt.close()
    print(f"  Saved {FIG_DIR}/robustness_degradation.png")


def plot_feature_importance():
    """Horizontal bar chart: top-5 features by importance."""
    data = load_json("archive/week-6/day41_publication_package.json")
    top_features = data["main_results"]["feature_importance"]["top_features"]
    names = [f["feature"] for f in top_features[:5]][::-1]
    importances = [f["importance"] for f in top_features[:5]][::-1]
    groups = [f["group"] for f in top_features[:5]][::-1]
    group_colors = {
        "Graph-B": "#4CAF50", "Entropy": "#2196F3",
        "Classical": "#FF9800", "Graph-J": "#9C27B0",
    }
    colors = [group_colors.get(g, "#757575") for g in groups]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, importances, color=colors)
    ax.set_xlabel("Importance (RF Mean Decrease Impurity)", fontsize=11)
    ax.set_title("Top 5 Feature Importance (Day 41 Publication Package)", fontsize=13)
    for bar, imp, grp in zip(bars, importances, groups):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{imp:.4f} ({grp})", va="center", fontsize=9)
    ax.set_xlim(0, max(importances) * 1.35)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150)
    plt.close()
    print(f"  Saved {FIG_DIR}/feature_importance.png")


def plot_quantum_validation():
    """Bar chart: model AUC vs baseline AUC."""
    data = load_json("results/quantum_evaluation/quantum_evaluation_results.json")
    comparisons = data.get("comparisons", {})
    models = []
    model_aucs = []
    baseline_aucs = []
    baseline_names = []
    for key, info in comparisons.items():
        if not isinstance(info, dict):
            continue
        model_name = info.get("model", key.split("_pipeline")[0])
        for bl_name, bl_info in info.items():
            if isinstance(bl_info, dict) and "baseline_auc" in bl_info:
                models.append(model_name)
                model_aucs.append(bl_info["model_auc"])
                baseline_aucs.append(bl_info["baseline_auc"])
                baseline_names.append(bl_name.replace("_", " ").title())

    if not models:
        print("  Skipping quantum_validation plot: no comparison data")
        return

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, baseline_aucs, width, label="Baseline AUC", color="#BDBDBD")
    ax.bar(x + width / 2, model_aucs, width, label="Model AUC", color="#E53935")
    ax.set_ylabel("ROC-AUC", fontsize=12)
    ax.set_title("Quantum Model Validation vs Baselines (Day 39)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\nvs {b}" for m, b in zip(models, baseline_names)],
                       fontsize=8, rotation=0)
    ax.legend(fontsize=11)
    ax.set_ylim(0.7, 1.05)
    ax.grid(axis="y", alpha=0.3)
    for i, (m, b) in enumerate(zip(model_aucs, baseline_aucs)):
        ax.text(i + width / 2, m + 0.005, f"{m:.4f}", ha="center", fontsize=9)
        ax.text(i - width / 2, b + 0.005, f"{b:.4f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/quantum_validation.png", dpi=150)
    plt.close()
    print(f"  Saved {FIG_DIR}/quantum_validation.png")


if __name__ == "__main__":
    print("Generating Week 6 plots...")
    plot_reproducibility_variance()
    plot_failure_taxonomy_pie()
    plot_robustness_degradation()
    plot_feature_importance()
    plot_quantum_validation()
    print("All plots generated.")
