"""
Entropy Feature Integration Analysis

Compares classifier performance with and without entropy features.
Ablation study: 3-feature vs 4-feature classifier.
"""

import os
import sys
import csv
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import roc_auc_score, classification_report

from src.classifier import CoherenceClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/entropy_analysis"


def load_pipeline_scores(csv_path: str):
    """Load pipeline scores with entropy features."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    X_full = []
    X_no_entropy = []
    y = []
    
    for row in rows:
        features_full = [
            float(row["coherence_score"]),
            float(row["neighbor_score"]),
            float(row["n_shifts"]),
            float(row["entropy_coherence_score"]),
        ]
        features_no_entropy = [
            float(row["coherence_score"]),
            float(row["neighbor_score"]),
            float(row["n_shifts"]),
        ]
        
        X_full.append(features_full)
        X_no_entropy.append(features_no_entropy)
        y.append(int(row["label"]))
    
    return np.array(X_full), np.array(X_no_entropy), np.array(y)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("ENTROPY FEATURE ANALYSIS")
    logger.info("=" * 60)
    
    # Load data
    csv_path = "pipeline_scores_with_entropy (1).csv"
    if not os.path.exists(csv_path):
        csv_path = "data/features/pipeline_scores.csv"
    
    if not os.path.exists(csv_path):
        logger.error(f"No pipeline scores CSV found. Looked for: pipeline_scores_with_entropy (1).csv, pipeline_scores.csv")
        return
    
    X_full, X_no_entropy, y = load_pipeline_scores(csv_path)
    logger.info(f"Loaded {len(y)} examples ({y.sum()} coherent, {len(y) - y.sum()} incoherent)")
    
    # Train with full features (4 features)
    logger.info("\n--- Training with 4 features (coherence_score + neighbor_score + n_shifts + entropy) ---")
    clf_full = CoherenceClassifier()
    metrics_full = clf_full.train(X_full, y, test_size=0.2)
    
    logger.info(f"  Train accuracy: {metrics_full['train_accuracy']:.4f}")
    logger.info(f"  Test accuracy:  {metrics_full['test_accuracy']:.4f}")
    logger.info(f"  Test F1:        {metrics_full['test_f1']:.4f}")
    
    proba_full = clf_full.predict_proba(X_full)[:, 1]
    auc_full = roc_auc_score(y, proba_full)
    logger.info(f"  Full ROC-AUC:   {auc_full:.4f}")
    
    logger.info(f"  Feature importance:")
    for feat, imp in metrics_full["feature_importance"].items():
        logger.info(f"    {feat}: {imp:.4f}")
    
    # Train without entropy (3 features)
    logger.info("\n--- Training with 3 features (coherence_score + neighbor_score + n_shifts) ---")
    clf_no_entropy = CoherenceClassifier()
    metrics_no_entropy = clf_no_entropy.train(X_no_entropy, y, test_size=0.2)
    
    logger.info(f"  Train accuracy: {metrics_no_entropy['train_accuracy']:.4f}")
    logger.info(f"  Test accuracy:  {metrics_no_entropy['test_accuracy']:.4f}")
    logger.info(f"  Test F1:        {metrics_no_entropy['test_f1']:.4f}")
    
    proba_no_entropy = clf_no_entropy.predict_proba(X_no_entropy)[:, 1]
    auc_no_entropy = roc_auc_score(y, proba_no_entropy)
    logger.info(f"  No-entropy ROC-AUC: {auc_no_entropy:.4f}")
    
    # Compare
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  With entropy    - ROC-AUC: {auc_full:.4f}, F1: {metrics_full['test_f1']:.4f}")
    logger.info(f"  Without entropy - ROC-AUC: {auc_no_entropy:.4f}, F1: {metrics_no_entropy['test_f1']:.4f}")
    
    delta_auc = auc_full - auc_no_entropy
    delta_f1 = metrics_full["test_f1"] - metrics_no_entropy["test_f1"]
    
    logger.info(f"  Delta ROC-AUC: {delta_auc:+.4f}")
    logger.info(f"  Delta F1:      {delta_f1:+.4f}")
    
    if delta_auc > 0.01:
        logger.info("  => Entropy features IMPROVE performance")
    elif delta_auc < -0.01:
        logger.info("  => Entropy features HURT performance")
    else:
        logger.info("  => Entropy features have NEGLIGIBLE impact")
    
    # Save results
    results = {
        "with_entropy": {
            "train_accuracy": metrics_full["train_accuracy"],
            "test_accuracy": metrics_full["test_accuracy"],
            "test_f1": metrics_full["test_f1"],
            "roc_auc": float(auc_full),
            "feature_importance": metrics_full["feature_importance"],
        },
        "without_entropy": {
            "train_accuracy": metrics_no_entropy["train_accuracy"],
            "test_accuracy": metrics_no_entropy["test_accuracy"],
            "test_f1": metrics_no_entropy["test_f1"],
            "roc_auc": float(auc_no_entropy),
        },
        "delta": {
            "roc_auc": float(delta_auc),
            "f1": float(delta_f1),
        },
        "n_examples": len(y),
        "n_coherent": int(y.sum()),
        "n_incoherent": int((1 - y).sum()),
    }
    
    results_path = os.path.join(OUTPUT_DIR, "entropy_analysis_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
