"""
Prediction Benchmark Runner

Runs comprehensive prediction benchmark using existing pipeline scores
and graph features. Evaluates classifiers, cross-validation, and
confidence analysis.
"""

import os
import sys
import json
import logging
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

from src.prediction_evaluation import PredictionBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/prediction_benchmark"


def load_pipeline_scores(csv_path: str = "data/features/pipeline_scores.csv") -> pd.DataFrame:
    """Load pipeline scores from CSV."""
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} examples from {csv_path}")
    return df


def load_graph_scores(json_path: str = "graph_scores.json") -> list:
    """Load graph scores from JSON."""
    with open(json_path, "r") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} graph scores from {json_path}")
    return data


def prepare_features(
    df: pd.DataFrame,
    graph_data: list,
    feature_set: str = "baseline",
) -> tuple:
    """
    Prepare feature matrix and labels.

    Parameters
    ----------
    df : pipeline scores DataFrame
    graph_data : list of graph score dicts
    feature_set : 'baseline', 'graph', or 'combined'

    Returns
    -------
    X : np.ndarray of features
    y : np.ndarray of labels
    feature_names : list of feature names
    """
    df = df.copy()
    df["label"] = df["label"].astype(int)

    if feature_set == "baseline":
        feature_cols = [
            "coherence_score",
            "neighbor_score",
            "n_shifts",
        ]
        if "entropy_coherence_score" in df.columns:
            has_entropy = df["entropy_coherence_score"].notna()
            if has_entropy.sum() > 0:
                df["entropy_coherence_score"] = df["entropy_coherence_score"].fillna(0)
                feature_cols.append("entropy_coherence_score")

        X = df[feature_cols].values.astype(np.float64)
        y = df["label"].values.astype(np.int64)
        return X, y, feature_cols

    elif feature_set == "graph":
        graph_cols = ["density", "centrality", "average_edge_weight", "coherence_score"]
        graph_df = pd.DataFrame(graph_data)

        for col in graph_cols:
            if col not in graph_df.columns:
                graph_df[col] = 0.0

        X = graph_df[graph_cols].values.astype(np.float64)
        min_len = min(len(X), len(df))
        X = X[:min_len]
        y = df["label"].values[:min_len].astype(np.int64)
        return X, y, graph_cols

    elif feature_set == "combined":
        feature_cols = [
            "coherence_score",
            "neighbor_score",
            "n_shifts",
        ]
        if "entropy_coherence_score" in df.columns:
            df["entropy_coherence_score"] = df["entropy_coherence_score"].fillna(0)
            feature_cols.append("entropy_coherence_score")

        baseline_X = df[feature_cols].values.astype(np.float64)

        graph_cols = ["density", "centrality", "average_edge_weight", "coherence_score"]
        graph_df = pd.DataFrame(graph_data)
        for col in graph_cols:
            if col not in graph_df.columns:
                graph_df[col] = 0.0
        graph_X = graph_df[graph_cols].values.astype(np.float64)

        min_len = min(len(baseline_X), len(graph_X))
        X = np.hstack([baseline_X[:min_len], graph_X[:min_len]])
        y = df["label"].values[:min_len].astype(np.int64)
        all_names = feature_cols + graph_cols
        return X, y, all_names

    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PREDICTION BENCHMARK - Day 29")
    logger.info("=" * 60)

    t_start = time.time()

    df = load_pipeline_scores("data/features/pipeline_scores.csv")
    graph_data = load_graph_scores("graph_scores.json")

    feature_sets = ["baseline", "graph", "combined"]
    all_results = {}

    for feature_set in feature_sets:
        logger.info(f"\n--- Feature Set: {feature_set} ---")

        X, y, feature_names = prepare_features(df, graph_data, feature_set)
        logger.info(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        logger.info(f"Feature names: {feature_names}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        classifiers = {
            "LogisticRegression": LogisticRegression(
                random_state=42, max_iter=1000, class_weight="balanced"
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100, random_state=42, class_weight="balanced"
            ),
            "SVM": SVC(
                kernel="rbf", probability=True, random_state=42, class_weight="balanced"
            ),
        }

        benchmark = PredictionBenchmark(random_state=42)
        results = benchmark.run_full_benchmark(
            classifiers_dict=classifiers,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
        )

        all_results[feature_set] = results

        report_path = os.path.join(OUTPUT_DIR, f"report_{feature_set}.txt")
        report = benchmark.generate_report(results, output_path=report_path)
        print(report)

    combined_report_path = os.path.join(OUTPUT_DIR, "benchmark_summary.txt")
    with open(combined_report_path, "w", encoding="utf-8") as f:
        f.write("PREDICTION BENCHMARK SUMMARY\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        for fs, res in all_results.items():
            f.write(f"\n{'=' * 70}\n")
            f.write(f"FEATURE SET: {fs.upper()}\n")
            f.write(f"{'=' * 70}\n\n")

            meta = res.get("metadata", {})
            f.write(f"Samples: {meta.get('n_train', 0)} train, {meta.get('n_test', 0)} test\n")
            f.write(f"Features: {meta.get('n_features', 0)}\n\n")

            f.write("Classifier Results:\n")
            f.write(f"{'Classifier':<25} {'Acc':>8} {'F1':>8} {'AUC':>8}\n")
            f.write("-" * 55 + "\n")

            for name, cres in res.get("classifier_evaluation", {}).items():
                if cres.get("status") == "success":
                    tm = cres.get("test_metrics", {})
                    f.write(
                        f"{name:<25} "
                        f"{tm.get('accuracy', 0):>8.4f} "
                        f"{tm.get('f1_score', 0):>8.4f} "
                        f"{tm.get('roc_auc', 0):>8.4f}\n"
                    )

            cv = res.get("cross_validation", {})
            if "mean_metrics" in cv:
                mm = cv["mean_metrics"]
                f.write(f"\n5-fold CV ROC-AUC: {mm.get('roc_auc', 0):.4f}\n")

            f.write("\n")

    logger.info(f"\nAll results saved to {OUTPUT_DIR}/")

    json_results = {}
    for fs, res in all_results.items():
        json_results[fs] = {
            "metadata": res.get("metadata", {}),
            "classifier_evaluation": {},
            "cross_validation": res.get("cross_validation", {}),
        }
        for name, cres in res.get("classifier_evaluation", {}).items():
            if cres.get("status") == "success":
                json_results[fs]["classifier_evaluation"][name] = {
                    "test_metrics": cres.get("test_metrics", {}),
                    "feature_importance": cres.get("feature_importance", {}),
                }

    json_path = os.path.join(OUTPUT_DIR, "benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2, default=str)

    elapsed = time.time() - t_start
    logger.info(f"\nBenchmark completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
