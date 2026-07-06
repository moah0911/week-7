import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import (
    compute_accuracy,
    compute_precision,
    compute_recall,
    compute_f1,
    compute_kendall_tau,
    compute_all_metrics,
    evaluate,
    format_results_table,
    evaluate_ranking,
    evaluate_pairwise_preference,
)
from src.dataset_loader import CoherenceExample


class TestClassificationMetrics:
    def test_perfect_accuracy(self):
        preds = np.array([1, 0, 1, 0])
        labels = np.array([1, 0, 1, 0])
        assert compute_accuracy(preds, labels) == 1.0

    def test_zero_accuracy(self):
        preds = np.array([1, 0, 1, 0])
        labels = np.array([0, 1, 0, 1])
        assert compute_accuracy(preds, labels) == 0.0

    def test_perfect_precision(self):
        preds = np.array([1, 1, 0, 0])
        labels = np.array([1, 1, 0, 0])
        assert compute_precision(preds, labels) == 1.0

    def test_perfect_recall(self):
        preds = np.array([1, 1, 0, 0])
        labels = np.array([1, 1, 0, 0])
        assert compute_recall(preds, labels) == 1.0

    def test_perfect_f1(self):
        preds = np.array([1, 1, 0, 0])
        labels = np.array([1, 1, 0, 0])
        assert compute_f1(preds, labels) == 1.0

    def test_zero_division_precision(self):
        preds = np.array([0, 0, 0, 0])
        labels = np.array([1, 1, 0, 0])
        precision = compute_precision(preds, labels)
        assert precision == 0.0


class TestRankingMetrics:
    def test_perfect_kendall_tau(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 1, 0, 0])
        tau = compute_kendall_tau(scores, labels)
        assert tau > 0.5

    def test_anti_correlated(self):
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([1, 1, 0, 0])
        tau = compute_kendall_tau(scores, labels)
        assert tau < -0.5


class TestComputeAllMetrics:
    def test_all_metrics_present(self):
        scores = np.array([0.9, 0.3, 0.8, 0.2])
        labels = np.array([1, 0, 1, 0])
        metrics = compute_all_metrics(scores, labels)

        required_keys = [
            "accuracy", "precision", "recall", "f1_score",
            "kendall_tau",
            "threshold_used", "num_examples", "num_coherent", "num_incoherent",
            "score_mean", "score_std", "score_min", "score_max",
        ]
        for key in required_keys:
            assert key in metrics

    def test_custom_threshold(self):
        scores = np.array([0.9, 0.3, 0.8, 0.2])
        labels = np.array([1, 0, 1, 0])
        metrics = compute_all_metrics(scores, labels, threshold=0.7)
        assert metrics["threshold_used"] == 0.7


class TestEvaluate:
    def test_basic_evaluation(self):
        examples = [
            CoherenceExample(
                sentences=["Alice went to the store.", "She bought apples."],
                label=1,
                task="test",
                split="test",
            ),
            CoherenceExample(
                sentences=["Alice went to the store.", "The sky is blue."],
                label=0,
                task="test",
                split="test",
            ),
        ]

        def scoring_fn(sentences_list):
            return np.array([0.8, 0.2])

        result = evaluate(scoring_fn, examples)
        assert "metrics" in result
        assert "error" not in result
        assert result["metrics"]["accuracy"] == 1.0

    def test_evaluation_error_handling(self):
        examples = [
            CoherenceExample(
                sentences=["Test."],
                label=1,
                task="test",
                split="test",
            ),
        ]

        def failing_fn(sentences_list):
            raise RuntimeError("scoring failed")

        result = evaluate(failing_fn, examples)
        assert "error" in result

    def test_score_label_mismatch(self):
        examples = [
            CoherenceExample(
                sentences=["Test."],
                label=1,
                task="test",
                split="test",
            ),
        ]

        def wrong_count_fn(sentences_list):
            return np.array([0.8, 0.2])

        result = evaluate(wrong_count_fn, examples)
        assert "error" in result


class TestRankingEvaluation:
    def test_evaluate_ranking_basic(self):
        examples = [
            CoherenceExample(
                sentences=["A", "B", "C", "D"],
                label=1,
                task="test",
                split="test",
            ),
        ]

        def scoring_fn(variants):
            # First variant (original) scores highest
            scores = np.array([0.9] + [0.5] * (len(variants) - 1))
            return scores

        result = evaluate_ranking(scoring_fn, examples, num_variants=3)
        assert "error" not in result
        assert result["mrr"] == 1.0
        assert result["top1_accuracy"] == 1.0
        assert isinstance(result["spearman_mean"], float)

    def test_evaluate_pairwise_basic(self):
        examples = [
            CoherenceExample(
                sentences=["Alice went to the store.", "She bought apples."],
                label=1,
                task="test",
                split="test",
            ),
            CoherenceExample(
                sentences=["The sky is blue.", "It is sunny."],
                label=1,
                task="test",
                split="test",
            ),
        ]

        def scoring_fn(pairs):
            # Correct order scores higher
            scores = []
            for p in pairs:
                if p[0].startswith("Alice") or p[0].startswith("The sky"):
                    scores.append(0.8)
                else:
                    scores.append(0.2)
            return np.array(scores)

        result = evaluate_pairwise_preference(scoring_fn, examples)
        assert "error" not in result
        assert result["pairwise_ranking_accuracy"] == 1.0


class TestFormatResultsTable:
    def test_basic_table(self):
        results = {
            "baseline_a": {
                "metrics": {
                    "accuracy": 0.8,
                    "precision": 0.75,
                    "recall": 0.85,
                    "f1_score": 0.80,
                    "kendall_tau": 0.6,
                    "spearman": 0.65,
                    "roc_auc": 0.82,
                    "pairwise_ranking_accuracy": 0.78,
                }
            },
            "baseline_b": {
                "metrics": {
                    "accuracy": 0.7,
                    "precision": 0.65,
                    "recall": 0.75,
                    "f1_score": 0.70,
                    "kendall_tau": 0.5,
                    "spearman": 0.55,
                    "roc_auc": 0.72,
                    "pairwise_ranking_accuracy": 0.68,
                }
            },
        }

        table = format_results_table(results)
        assert "baseline_a" in table
        assert "baseline_b" in table
        assert "Accuracy" in table
        assert "Spearman" in table
        assert "ROC-AUC" in table
        assert "PairAcc" in table

    def test_error_in_results(self):
        results = {
            "failed_method": {"error": "something went wrong"},
        }
        table = format_results_table(results)
        assert "ERROR" in table
