"""
Entity Grid Baseline Runner
===========================
Evaluates entity continuity as a baseline for coherence prediction.
Uses spaCy NER + noun-chunk Jaccard similarity for entity overlap scoring.
Applies 5-fold CV Logistic Regression on single feature for binary classification.
"""

import os
import sys
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load final_dataset.csv."""
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} examples from {csv_path}")
    return df


def parse_sentences(sentences_str: str) -> list:
    """Split sentences by ||| delimiter."""
    return [s.strip() for s in sentences_str.split("|||") if s.strip()]


def main():
    csv_path = "archive/week-5/final_dataset.csv"
    t_start = time.time()

    logger.info("=" * 60)
    logger.info("ENTITY GRID BASELINE")
    logger.info("=" * 60)

    df = load_dataset(csv_path)
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")

    examples_sentences = [parse_sentences(s) for s in df["sentences"]]
    n_examples = len(examples_sentences)
    n_sentences = sum(len(ex) for ex in examples_sentences)
    logger.info(f"Total examples: {n_examples}, Total sentences: {n_sentences}")

    from src.baselines.entity_continuity import score_dataset
    scores = score_dataset(examples_sentences, batch_size=128)
    logger.info(f"Entity scores computed: min={scores.min():.4f}, max={scores.max():.4f}, mean={scores.mean():.4f}")

    y = df["label"].values.astype(np.int64)

    X = scores.reshape(-1, 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced")
    y_proba = cross_val_predict(clf, X_scaled, y, cv=5, method="predict_proba")[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y, y_proba))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    acc = float(accuracy_score(y, y_pred))

    print("\nEntity Grid Baseline")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"Accuracy : {acc:.4f}")

    elapsed = time.time() - t_start
    logger.info(f"\nCompleted in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
