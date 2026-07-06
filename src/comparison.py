import logging
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics.

    Parameters
    ----------
    y_true : ground truth labels
    y_pred : predicted labels (0/1)
    y_scores : continuous scores for ROC-AUC (optional)

    Returns
    -------
    dict of metric name -> value
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_samples": len(y_true),
        "n_coherent": int(y_true.sum()),
        "n_incoherent": int((1 - y_true).sum()),
    }

    if y_scores is not None and len(np.unique(y_true)) >= 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    else:
        metrics["roc_auc"] = 0.0

    return metrics


def plot_roc_curve(
    y_true: np.ndarray,
    scores_dict: Dict[str, np.ndarray],
    title: str = "ROC Curve Comparison",
    output_path: Optional[str] = None,
    figsize: tuple = (8, 6),
) -> None:
    """
    Plot ROC curves for multiple methods on the same figure.

    Parameters
    ----------
    y_true : ground truth labels
    scores_dict : dict of {method_name: scores_array}
    title : plot title
    output_path : if provided, save figure to this path
    figsize : figure size
    """
    plt.figure(figsize=figsize)
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]

    for i, (name, scores) in enumerate(scores_dict.items()):
        if len(np.unique(y_true)) < 2:
            logger.warning(f"Skipping ROC for {name}: only one class in y_true")
            continue

        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        color = colors[i % len(colors)]
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"ROC curve saved to {output_path}")

    plt.close()


def plot_confusion_matrices(
    y_true: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
    title: str = "Confusion Matrices",
    output_path: Optional[str] = None,
    figsize: tuple = (15, 4),
) -> None:
    """Plot confusion matrices for multiple methods side by side."""
    n_methods = len(predictions_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=figsize)
    if n_methods == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions_dict.items()):
        cm = confusion_matrix(y_true, y_pred)
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(name, fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax)

        classes = ["Incoherent", "Coherent"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontsize=9)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_ylabel("True label", fontsize=10)
        ax.set_xlabel("Predicted label", fontsize=10)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrices saved to {output_path}")

    plt.close()


def build_comparison_table(results: Dict[str, Dict[str, float]]) -> str:
    """
    Build an ASCII comparison table from multiple method results.

    Parameters
    ----------
    results : dict of {method_name: metrics_dict}

    Returns
    -------
    formatted table string
    """
    header = (
        f"{'Method':<30} {'Accuracy':>10} {'Precision':>10} "
        f"{'Recall':>10} {'F1':>10} {'ROC-AUC':>10}"
    )
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for method_name, m in results.items():
        lines.append(
            f"{method_name:<30} "
            f"{m['accuracy']:>10.4f} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} "
            f"{m['roc_auc']:>10.4f}"
        )

    lines.append(separator)
    return "\n".join(lines)


def compare_methods(
    y_true: np.ndarray,
    scores_dict: Dict[str, np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """
    Compare multiple scoring methods.

    Parameters
    ----------
    y_true : ground truth labels
    scores_dict : dict of {method_name: scores_array}
    threshold : classification threshold

    Returns
    -------
    dict of {method_name: metrics_dict}
    """
    results = {}
    for name, scores in scores_dict.items():
        y_pred = (np.asarray(scores) >= threshold).astype(int)
        results[name] = compute_metrics(y_true, y_pred, scores)
    return results
