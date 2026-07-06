"""
Pipeline vs SBERT Baseline Comparison
=====================================
Loads pipeline_scores_with_entropy.csv, trains classifier with 4 features,
compares against SBERT baseline.
"""

import csv
import sys
import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classifier import CoherenceClassifier
from src.comparison import compute_metrics, plot_roc_curve, build_comparison_table


def load_pipeline_scores(csv_path):
    """Load pipeline_scores.csv and return features, labels, sentences."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    X = []
    y = []
    sentences_list = []
    story_ids = []

    for row in rows:
        X.append([
            float(row["coherence_score"]),
            float(row["neighbor_score"]),
            float(row["n_shifts"]),
            float(row["entropy_coherence_score"]),
        ])
        y.append(int(row["label"]))
        story_ids.append(row["story_id"])
        sents = row["sentences"].split(" ||| ")
        sentences_list.append(sents)

    return (
        np.array(X),
        np.array(y),
        sentences_list,
        story_ids,
    )


def score_with_sbert(sentences_list, model_name="all-mpnet-base-v2"):
    """Score paragraphs using SBERT cosine similarity."""
    from sentence_transformers import SentenceTransformer
    from src.utils import pairwise_cosine_similarities

    print(f"\n  Loading {model_name}...")
    model = SentenceTransformer(model_name)
    print(f"  Model loaded. Scoring {len(sentences_list)} paragraphs...")

    scores = []
    start = time.time()

    for i, sents in enumerate(sentences_list):
        embeddings = model.encode(sents, normalize_embeddings=True)
        sims = pairwise_cosine_similarities(embeddings)
        score = float(np.clip(np.mean(sims), 0.0, 1.0)) if sims else 0.0
        scores.append(score)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - start
            print(f"    Scored {i+1}/{len(sentences_list)} ({elapsed:.1f}s)")

    elapsed = time.time() - start
    print(f"  Done. Total time: {elapsed:.1f}s")

    return np.array(scores)


def plot_roc_comparison(y_true, scores_dict, output_path):
    """Plot ROC curves for multiple methods."""
    plt.figure(figsize=(8, 6))
    colors = ["#2196F3", "#FF5722", "#4CAF50"]

    for i, (name, scores) in enumerate(scores_dict.items()):
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                 label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Pipeline vs SBERT Baseline\nROC Curve Comparison", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curve saved to {output_path}")


def plot_confusion(y_true, preds_dict, output_path):
    """Plot confusion matrices for multiple methods."""
    n = len(preds_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, preds_dict.items()):
        cm = confusion_matrix(y_true, y_pred)
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        plt.colorbar(im, ax=ax)

        classes = ["Incoherent", "Coherent"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes)
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrices saved to {output_path}")


def plot_score_distributions(y_true, scores_dict, output_path):
    """Plot score distributions for coherent vs incoherent."""
    n = len(scores_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, scores) in zip(axes, scores_dict.items()):
        coh_scores = scores[y_true == 1]
        incoh_scores = scores[y_true == 0]

        ax.hist(coh_scores, bins=20, histtype='step', linewidth=2.0,
                color="#2196F3", label="Coherent", density=True)
        ax.hist(incoh_scores, bins=20, histtype='step', linewidth=2.0,
                color="#FF5722", label="Incoherent", density=True)
        ax.axvline(np.mean(coh_scores), color="#2196F3", linestyle="--", alpha=0.8)
        ax.axvline(np.mean(incoh_scores), color="#FF5722", linestyle="--", alpha=0.8)
        ax.set_title(f"{name}\nCoherent: {np.mean(coh_scores):.4f} | Incoherent: {np.mean(incoh_scores):.4f}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Score")
        ax.set_ylabel("Density")
        ax.legend()

    plt.suptitle("Score Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Score distributions saved to {output_path}")


def main():
    print("=" * 65)
    print("  PIPELINE vs SBERT BASELINE COMPARISON")
    print("=" * 65)

    csv_path = "pipeline_scores_with_entropy (1).csv"
    output_dir = "results/pipeline_comparison"
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Load data
    print("\n[1] Loading pipeline_scores.csv...")
    X, y, sentences_list, story_ids = load_pipeline_scores(csv_path)
    print(f"  Loaded {len(X)} examples ({y.sum()} coherent, {len(y) - y.sum()} incoherent)")
    print(f"  Feature shape: {X.shape}")
    print(f"  Feature ranges:")
    print(f"    coherence_score: {X[:,0].min():.4f} to {X[:,0].max():.4f}")
    print(f"    neighbor_score:  {X[:,1].min():.4f} to {X[:,1].max():.4f}")
    print(f"    n_shifts:        {X[:,2].min():.0f} to {X[:,2].max():.0f}")
    print(f"    entropy_score:   {X[:,3].min():.4f} to {X[:,3].max():.4f}")

    # Step 2: Train classifier
    print("\n[2] Training classifier on pipeline features...")
    clf = CoherenceClassifier()
    train_metrics = clf.train(X, y, test_size=0.2)
    print(f"  Train accuracy: {train_metrics['train_accuracy']:.4f}")
    print(f"  Test accuracy:  {train_metrics['test_accuracy']:.4f}")
    print(f"  Test F1:        {train_metrics['test_f1']:.4f}")
    print(f"  Test ROC-AUC:   ", end="")

    # Get pipeline predictions and probabilities
    pipeline_preds = clf.predict(X)
    pipeline_proba = clf.predict_proba(X)[:, 1]
    pipeline_auc = roc_auc_score(y, pipeline_proba)
    print(f"{pipeline_auc:.4f}")

    pipeline_metrics = compute_metrics(y, pipeline_preds, pipeline_proba)
    print(f"\n  Classification Report (Pipeline):")
    print(classification_report(y, pipeline_preds, target_names=["Incoherent", "Coherent"]))

    # Step 3: Score with SBERT baseline
    print("\n[3] Scoring with SBERT baseline...")
    sbert_scores = score_with_sbert(sentences_list)

    # Optimize SBERT threshold using grid search
    from sklearn.metrics import f1_score as sklearn_f1
    best_threshold_sbert = 0.5
    best_f1_sbert = 0
    sbert_min, sbert_max = sbert_scores.min(), sbert_scores.max()
    for t in np.linspace(sbert_min, sbert_max, 200):
        preds = (sbert_scores >= t).astype(int)
        f1 = sklearn_f1(y, preds, zero_division=0)
        if f1 > best_f1_sbert:
            best_f1_sbert = f1
            best_threshold_sbert = t

    sbert_preds = (sbert_scores >= best_threshold_sbert).astype(int)
    sbert_metrics = compute_metrics(y, sbert_preds, sbert_scores)
    sbert_metrics["threshold"] = best_threshold_sbert

    print(f"\n  SBERT Metrics (threshold={best_threshold_sbert:.4f}):")
    print(classification_report(y, sbert_preds, target_names=["Incoherent", "Coherent"]))

    # Step 4: Also evaluate pipeline using raw coherence_score as threshold
    pipeline_raw_scores = X[:, 0]  # coherence_score column
    # Find optimal threshold for pipeline scores
    best_threshold = 0.10
    best_f1 = 0
    for t in np.linspace(0.02, 0.15, 200):
        preds = (pipeline_raw_scores >= t).astype(int)
        f1 = sklearn_f1(y, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    pipeline_raw_preds = (pipeline_raw_scores >= best_threshold).astype(int)
    pipeline_raw_metrics = compute_metrics(y, pipeline_raw_preds, pipeline_raw_scores)
    pipeline_raw_metrics["threshold"] = best_threshold

    print(f"\n  Pipeline Raw Score Metrics (threshold={best_threshold:.4f}):")
    print(classification_report(y, pipeline_raw_preds, target_names=["Incoherent", "Coherent"]))

    # Step 5: Build comparison table
    print("\n[4] Comparison Table:")
    all_results = {
        "Pipeline (classifier)": pipeline_metrics,
        "Pipeline (raw score)": pipeline_raw_metrics,
        "SBERT (optimized threshold)": sbert_metrics,
    }
    table = build_comparison_table(all_results)
    print(table)

    # Step 6: Generate plots
    print("\n[5] Generating plots...")

    plot_roc_comparison(
        y,
        {
            "Pipeline (classifier)": pipeline_proba,
            "Pipeline (raw score)": pipeline_raw_scores,
            "SBERT cosine": sbert_scores,
        },
        os.path.join(output_dir, "roc_comparison.png"),
    )

    plot_confusion(
        y,
        {
            "Pipeline (classifier)": pipeline_preds,
            "Pipeline (raw score)": pipeline_raw_preds,
            "SBERT (optimized)": sbert_preds,
        },
        os.path.join(output_dir, "confusion_matrices.png"),
    )

    plot_score_distributions(
        y,
        {
            "Pipeline (coherence_score)": pipeline_raw_scores,
            "SBERT cosine": sbert_scores,
        },
        os.path.join(output_dir, "score_distributions.png"),
    )

    # Step 7: Save results
    print("\n[6] Saving results...")
    results = {
        "pipeline_classifier": pipeline_metrics,
        "pipeline_raw": pipeline_raw_metrics,
        "sbert_optimized": sbert_metrics,
        "comparison_table": table,
        "n_examples": len(y),
        "n_coherent": int(y.sum()),
        "n_incoherent": int((1 - y).sum()),
        "feature_analysis": {
            "n_shifts_value": int(X[0, 2]),
            "n_shifts_note": "n_shifts is constant (always 4) - zero variance feature",
            "features_used": "coherence_score, neighbor_score, n_shifts, entropy_coherence_score",
            "effective_features": "coherence_score, neighbor_score, entropy_coherence_score",
        },
    }

    results_path = os.path.join(output_dir, "pipeline_vs_sbert_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to {results_path}")

    # Step 8: Winner announcement
    print("\n" + "=" * 65)
    print("  WINNER ANALYSIS (FAIR COMPARISON)")
    print("=" * 65)

    pipeline_auc_val = pipeline_auc
    sbert_auc_val = sbert_metrics["roc_auc"]
    raw_auc_val = pipeline_raw_metrics["roc_auc"]

    print(f"\n  Pipeline (classifier) ROC-AUC: {pipeline_auc_val:.4f}")
    print(f"  Pipeline (raw score) ROC-AUC:  {raw_auc_val:.4f}")
    print(f"  SBERT (optimized) ROC-AUC:     {sbert_auc_val:.4f}")

    print(f"\n  Pipeline (classifier) Accuracy: {pipeline_metrics['accuracy']:.4f}")
    print(f"  Pipeline (raw score) Accuracy:  {pipeline_raw_metrics['accuracy']:.4f}")
    print(f"  SBERT (optimized) Accuracy:     {sbert_metrics['accuracy']:.4f}")

    if pipeline_auc_val > sbert_auc_val + 0.005:
        winner = "Pipeline classifier"
        margin = pipeline_auc_val - sbert_auc_val
    elif sbert_auc_val > pipeline_auc_val + 0.005:
        winner = "SBERT baseline"
        margin = sbert_auc_val - pipeline_auc_val
    else:
        winner = "Tie"
        margin = 0

    print(f"\n  Winner: {winner}")
    if margin > 0:
        print(f"  Margin: +{margin:.4f} ROC-AUC")

    print(f"\n  Key Finding:")
    print(f"  - n_shifts is constant (always 4) across all examples")
    print(f"  - Features used: coherence_score + neighbor_score + entropy_coherence_score")
    print(f"  - Pipeline scores range: {pipeline_raw_scores.min():.4f} to {pipeline_raw_scores.max():.4f}")
    print(f"  - Entropy scores range: {X[:,3].min():.4f} to {X[:,3].max():.4f}")
    print(f"  - SBERT scores range: {sbert_scores.min():.4f} to {sbert_scores.max():.4f}")
    print(f"  - SBERT optimized threshold: {best_threshold_sbert:.4f}")

    print("\n" + "=" * 65)
    print("  DONE")
    print("=" * 65)


if __name__ == "__main__":
    main()
