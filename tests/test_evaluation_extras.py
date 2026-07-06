import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np

from src.evaluation import (
    find_optimal_threshold,
    prepare_interaction_matrix,
    evaluate_ranking,
    ndcg_at_k,
    mean_reciprocal_rank,
    validate_graph_output,
    evaluate_graph_scores,
    compare_graph_to_baseline,
    EXPECTED_GRAPH_KEYS,
)
from src.dataset_loader import CoherenceExample


class TestFindOptimalThreshold:
    def test_perfect_separation(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 1, 0, 0])
        threshold, value, hit = find_optimal_threshold(scores, labels, metric="f1")
        assert 0.2 < threshold < 0.8
        assert value == pytest.approx(1.0)
        assert not bool(hit)

    def test_all_same_label(self):
        scores = np.array([0.1, 0.2, 0.3])
        labels = np.array([1, 1, 1])
        threshold, value, hit = find_optimal_threshold(scores, labels, metric="accuracy")
        # When all labels are identical, any threshold yields perfect accuracy.
        # The function searches within the score range, so threshold is near the scores.
        assert 0.0 <= threshold <= 1.0
        assert value == pytest.approx(1.0)

    def test_empty_scores(self):
        threshold, value, hit = find_optimal_threshold(np.array([]), np.array([]))
        assert threshold == 0.5
        assert value == 0.0
        assert not bool(hit)

    def test_boundary_hit(self):
        # Scores concentrated near 0 -> optimal threshold at boundary
        scores = np.array([0.01, 0.02, 0.03, 0.04])
        labels = np.array([1, 0, 1, 0])
        threshold, value, hit = find_optimal_threshold(scores, labels, metric="f1")
        assert bool(hit)


class TestNDCG:
    def test_perfect_ranking(self):
        relevances = np.array([1.0, 0.0, 0.0, 0.0])
        assert ndcg_at_k(relevances, k=4) == pytest.approx(1.0)

    def test_worst_ranking(self):
        relevances = np.array([0.0, 0.0, 0.0, 1.0])
        assert ndcg_at_k(relevances, k=4) < 1.0

    def test_empty(self):
        assert ndcg_at_k(np.array([]), k=5) == 0.0


class TestMRR:
    def test_rank_zero(self):
        assert mean_reciprocal_rank([0, 0]) == 1.0

    def test_rank_one(self):
        assert mean_reciprocal_rank([1, 1]) == pytest.approx(0.5)

    def test_mixed(self):
        assert mean_reciprocal_rank([0, 1, 2]) == pytest.approx((1.0 + 0.5 + 1/3) / 3)


class TestPrepareInteractionMatrix:
    def test_basic(self):
        def mock_embed(sentences):
            # Return identity-like embeddings
            n = len(sentences)
            return np.eye(n)[:n]

        sentences = ["a", "b", "c"]
        matrix = prepare_interaction_matrix(sentences, mock_embed)
        assert matrix.shape == (3, 3)
        assert matrix[0, 0] == pytest.approx(1.0)
        assert matrix[0, 1] == pytest.approx(0.0)
        assert matrix[1, 1] == pytest.approx(1.0)

    def test_empty(self):
        matrix = prepare_interaction_matrix([], lambda s: np.array([]))
        assert matrix.size == 0


class TestEvaluateRankingTies:
    def test_detects_all_identical_scores(self):
        """When all variants have the same score, tie_fraction should be 1.0."""
        ex = CoherenceExample(
            sentences=["A", "B", "C"],
            label=1, task="test", split="test",
        )

        def constant_scoring_fn(variants):
            return np.array([0.5] * len(variants))

        result = evaluate_ranking(constant_scoring_fn, [ex], num_variants=3)
        assert result["num_ties"] == 1
        assert result["tie_fraction"] == 1.0
        assert result["spearman_mean"] == 0.0

    def test_no_ties(self):
        ex = CoherenceExample(
            sentences=["A", "B", "C"],
            label=1, task="test", split="test",
        )

        def perfect_scoring_fn(variants):
            # First variant (original) scores highest
            scores = np.array([1.0] + [0.1] * (len(variants) - 1))
            return scores

        result = evaluate_ranking(perfect_scoring_fn, [ex], num_variants=3)
        assert result["num_ties"] == 0
        assert result["tie_fraction"] == 0.0
        assert result["mrr"] == 1.0

    def test_partial_ties(self):
        ex1 = CoherenceExample(
            sentences=["A", "B"],
            label=1, task="test", split="test",
        )
        ex2 = CoherenceExample(
            sentences=["C", "D", "E"],
            label=1, task="test", split="test",
        )

        def mixed_scoring_fn(variants):
            n = len(variants)
            if n == 2:
                return np.array([0.5, 0.5])  # tie
            # Return descending scores (original first)
            return np.array([1.0] + [0.1] * (n - 1))

        result = evaluate_ranking(mixed_scoring_fn, [ex1, ex2], num_variants=3)
        assert result["num_ties"] == 1
        assert result["tie_fraction"] == 0.5


class TestValidateGraphOutput:
    def test_valid_output(self):
        output = {"density": 0.15, "centrality": 0.23, "average_edge_weight": 0.45, "coherence_score": 0.12}
        assert validate_graph_output(output) is True

    def test_missing_key(self):
        output = {"density": 0.15, "centrality": 0.23, "average_edge_weight": 0.45}
        assert validate_graph_output(output) is False

    def test_non_numeric_value(self):
        output = {"density": 0.15, "centrality": "high", "average_edge_weight": 0.45, "coherence_score": 0.12}
        assert validate_graph_output(output) is False

    def test_expected_keys_defined(self):
        assert EXPECTED_GRAPH_KEYS == {"density", "centrality", "average_edge_weight", "coherence_score"}


class TestEvaluateGraphScores:
    def _make_examples(self, labels):
        return [
            CoherenceExample(sentences=["A", "B"], label=l, task="test", split="test")
            for l in labels
        ]

    def test_basic_evaluation(self):
        examples = self._make_examples([1, 1, 0, 0])
        graph_outputs = [
            {"density": 0.2, "centrality": 0.3, "average_edge_weight": 0.5, "coherence_score": 0.8},
            {"density": 0.1, "centrality": 0.2, "average_edge_weight": 0.4, "coherence_score": 0.7},
            {"density": 0.05, "centrality": 0.1, "average_edge_weight": 0.2, "coherence_score": 0.3},
            {"density": 0.02, "centrality": 0.05, "average_edge_weight": 0.1, "coherence_score": 0.1},
        ]
        result = evaluate_graph_scores(graph_outputs, examples)
        assert "metrics" in result
        assert result["metrics"]["roc_auc"] > 0.9
        assert len(result["scores"]) == 4
        assert len(result["labels"]) == 4

    def test_count_mismatch(self):
        examples = self._make_examples([1, 0])
        graph_outputs = [{"density": 0.1, "centrality": 0.2, "average_edge_weight": 0.3, "coherence_score": 0.5}]
        result = evaluate_graph_scores(graph_outputs, examples)
        assert "error" in result

    def test_invalid_outputs_filtered(self):
        examples = self._make_examples([1, 0])
        graph_outputs = [
            {"density": 0.2, "centrality": 0.3, "average_edge_weight": 0.5, "coherence_score": 0.9},
            {"bad_key": 0.1},
        ]
        result = evaluate_graph_scores(graph_outputs, examples)
        assert "metrics" in result
        assert result["metrics"]["invalid_graph_outputs"] == 1

    def test_all_invalid(self):
        examples = self._make_examples([1, 0])
        graph_outputs = [{"bad": 1}, {"bad": 2}]
        result = evaluate_graph_scores(graph_outputs, examples)
        assert "error" in result


class TestCompareGraphToBaseline:
    def _make_result(self, scores, labels):
        from src.evaluation import compute_all_metrics, find_optimal_threshold
        scores = np.array(scores, dtype=np.float64)
        labels = np.array(labels, dtype=int)
        threshold, _, _ = find_optimal_threshold(scores, labels, metric="f1")
        metrics = compute_all_metrics(scores, labels, threshold)
        return {"metrics": metrics, "scores": scores, "labels": labels}

    def test_graph_wins(self):
        # Graph has clear separation, baseline has overlap
        graph = self._make_result([0.95, 0.9, 0.1, 0.05] * 5, [1, 1, 0, 0] * 5)
        baseline = self._make_result([0.6, 0.4, 0.5, 0.3] * 5, [1, 1, 0, 0] * 5)
        comp = compare_graph_to_baseline(graph, baseline)
        assert "error" not in comp
        assert comp["winner"] == "graph"
        assert comp["roc_auc_delta"] > 0

    def test_baseline_wins(self):
        graph = self._make_result([0.3, 0.25, 0.75, 0.8] * 5, [1, 1, 0, 0] * 5)
        baseline = self._make_result([0.95, 0.9, 0.1, 0.05] * 5, [1, 1, 0, 0] * 5)
        comp = compare_graph_to_baseline(graph, baseline)
        assert comp["winner"] == "baseline"

    def test_tie(self):
        scores = [0.9, 0.8, 0.2, 0.1] * 5
        labels = [1, 1, 0, 0] * 5
        graph = self._make_result(scores, labels)
        baseline = self._make_result(scores, labels)
        comp = compare_graph_to_baseline(graph, baseline)
        assert comp["winner"] == "tie"

    def test_error_handling(self):
        comp = compare_graph_to_baseline({"error": "bad"}, {"error": "bad"})
        assert "error" in comp
