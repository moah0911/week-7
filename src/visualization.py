import logging
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

FIGURES_DIR = "results/figures"


def _ensure_figures_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)


def plot_score_distribution(
    scores: np.ndarray,
    labels: np.ndarray,
    title: str = "Score Distribution",
    save_path: Optional[str] = None,
) -> str:
    _ensure_figures_dir()
    save_path = save_path or os.path.join(FIGURES_DIR, "score_distribution.png")

    import pandas as pd
    df = pd.DataFrame({"score": scores, "label": labels})
    df["category"] = df["label"].map({1: "Coherent", 0: "Incoherent"})

    plt.figure(figsize=(8, 5))
    ax = sns.histplot(
        data=df, x="score", hue="category", bins=15, alpha=0.7,
        palette={"Coherent": "blue", "Incoherent": "red"},
        multiple="dodge", edgecolor="black", linewidth=0.5,
    )
    plt.xlabel("Coherence Score")
    plt.ylabel("Frequency")
    plt.title(title)
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Score distribution plot saved to {save_path}")
    return save_path


def plot_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> str:
    _ensure_figures_dir()
    save_path = save_path or os.path.join(FIGURES_DIR, "confusion_matrix.png")

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Incoherent", "Coherent"],
        yticklabels=["Incoherent", "Coherent"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")
    return save_path


def plot_histogram_analysis(
    scores: np.ndarray,
    labels: np.ndarray,
    title: str = "Coherence Score Histogram",
    save_path: Optional[str] = None,
) -> str:
    _ensure_figures_dir()
    save_path = save_path or os.path.join(FIGURES_DIR, "histogram_analysis.png")

    coh_scores = scores[labels == 1]
    incoh_scores = scores[labels == 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, data, label, color in [
        (axes[0], coh_scores, "Coherent", "blue"),
        (axes[1], incoh_scores, "Incoherent", "red"),
    ]:
        if len(data) > 0:
            ax.hist(data, bins=30, alpha=0.7, color=color, edgecolor="black")
            mean_val = np.mean(data)
            ax.axvline(mean_val, color="black", linestyle="--", label=f"Mean={mean_val:.3f}")
            ax.legend()
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        ax.set_title(f"{label} (n={len(data)})")

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Histogram analysis saved to {save_path}")
    return save_path


def plot_coherence_score_plot(
    scores: np.ndarray,
    labels: np.ndarray,
    title: str = "Coherence Scores by Example",
    save_path: Optional[str] = None,
) -> str:
    _ensure_figures_dir()
    save_path = save_path or os.path.join(FIGURES_DIR, "coherence_scores.png")

    plt.figure(figsize=(10, 5))
    indices = np.arange(len(scores))
    colors = ["blue" if l == 1 else "red" for l in labels]
    plt.scatter(indices, scores, c=colors, alpha=0.6, edgecolors="none", s=20)
    plt.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Threshold=0.5")
    plt.xlabel("Example Index")
    plt.ylabel("Coherence Score")
    plt.title(title)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="blue", alpha=0.6, label="Coherent"),
        Patch(facecolor="red", alpha=0.6, label="Incoherent"),
    ]
    plt.legend(handles=legend_elements)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Coherence score plot saved to {save_path}")
    return save_path


def plot_baseline_comparison(
    results_dict: Dict[str, Dict],
    metric: str = "f1_score",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> str:
    _ensure_figures_dir()
    save_path = save_path or os.path.join(FIGURES_DIR, f"baseline_comparison_{metric}.png")

    baselines = {}
    for key, result in results_dict.items():
        if "metrics" not in result or metric not in result["metrics"]:
            continue
        # Handle baseline names that contain underscores (e.g., bge_m3)
        baseline = None
        dataset_task = key
        for prefix in ["sbert", "bge_m3", "entity"]:
            if key.startswith(prefix + "_"):
                baseline = prefix
                dataset_task = key[len(prefix) + 1 :]
                break
        if baseline is None:
            parts = key.split("_", 1)
            baseline = parts[0] if len(parts) > 0 else "unknown"
            dataset_task = parts[1] if len(parts) > 1 else key
        if baseline not in baselines:
            baselines[baseline] = {}
        baselines[baseline][dataset_task] = result["metrics"][metric]

    all_tasks = sorted({t for b in baselines.values() for t in b})
    all_baselines = sorted(baselines.keys())

    if not all_tasks or not all_baselines:
        logger.warning("No data for baseline comparison plot")
        return ""

    x = np.arange(len(all_tasks))
    width = 0.8 / len(all_baselines)

    plt.figure(figsize=(max(8, len(all_tasks) * 2), 5))
    for i, baseline in enumerate(all_baselines):
        values = [baselines[baseline].get(task, 0) for task in all_tasks]
        offset = (i - len(all_baselines) / 2 + 0.5) * width
        bars = plt.bar(x + offset, values, width, label=baseline)
        for bar, val in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.xlabel("Dataset / Task")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(title or f"Baseline Comparison — {metric.replace('_', ' ').title()}")
    plt.xticks(x, all_tasks, rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Baseline comparison plot saved to {save_path}")
    return save_path


def generate_all_plots(
    results_dict: Dict[str, Dict],
    output_dir: str = FIGURES_DIR,
) -> List[str]:
    _ensure_figures_dir()
    saved_paths = []

    for key, result in results_dict.items():
        if "metrics" not in result:
            continue
        if "scores" not in result or "labels" not in result or "predictions" not in result:
            continue

        scores = np.array(result["scores"])
        labels = np.array(result["labels"])
        predictions = np.array(result["predictions"])

        safe_key = key.replace("/", "_").replace(" ", "_")

        path = plot_score_distribution(
            scores, labels,
            title=f"Score Distribution — {key}",
            save_path=os.path.join(output_dir, f"{safe_key}_scores.png"),
        )
        saved_paths.append(path)

        path = plot_confusion_matrix(
            labels, predictions,
            title=f"Confusion Matrix — {key}",
            save_path=os.path.join(output_dir, f"{safe_key}_cm.png"),
        )
        saved_paths.append(path)

        path = plot_histogram_analysis(
            scores, labels,
            title=f"Score Histogram — {key}",
            save_path=os.path.join(output_dir, f"{safe_key}_hist.png"),
        )
        saved_paths.append(path)

        path = plot_coherence_score_plot(
            scores, labels,
            title=f"Coherence Scores — {key}",
            save_path=os.path.join(output_dir, f"{safe_key}_scatter.png"),
        )
        saved_paths.append(path)

    path = plot_baseline_comparison(
        results_dict,
        metric="f1_score",
        save_path=os.path.join(output_dir, "comparison_f1.png"),
    )
    if path:
        saved_paths.append(path)

    path = plot_baseline_comparison(
        results_dict,
        metric="roc_auc",
        save_path=os.path.join(output_dir, "comparison_roc_auc.png"),
    )
    if path:
        saved_paths.append(path)

    logger.info(f"Generated {len(saved_paths)} plots in {output_dir}")
    return saved_paths
