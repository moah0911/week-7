import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.global_coherence import (
    _mean_all_pairwise_similarity,
    _centroid_coherence,
    _first_last_similarity,
    _topic_progression_smoothness,
    score_paragraph,
    score_dataset,
)


class TestMeanAllPairwiseSimilarity:
    def test_identical_embeddings(self):
        emb = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        score = _mean_all_pairwise_similarity(emb)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_orthogonal_embeddings(self):
        emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        score = _mean_all_pairwise_similarity(emb)
        assert score == pytest.approx(0.0, abs=0.01)

    def test_single_sentence(self):
        emb = np.array([[1.0, 0.0, 0.0]])
        score = _mean_all_pairwise_similarity(emb)
        assert score == 0.0

    def test_three_sentences(self):
        emb = np.array([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
        ])
        score = _mean_all_pairwise_similarity(emb)
        assert 0.0 < score < 1.0


class TestCentroidCoherence:
    def test_identical_embeddings(self):
        emb = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        score = _centroid_coherence(emb)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_single_sentence(self):
        emb = np.array([[1.0, 0.0, 0.0]])
        score = _centroid_coherence(emb)
        assert score == 0.0


class TestFirstLastSimilarity:
    def test_identical_first_last(self):
        emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        score = _first_last_similarity(emb)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_orthogonal_first_last(self):
        emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        score = _first_last_similarity(emb)
        assert score == pytest.approx(0.0, abs=0.01)

    def test_single_sentence(self):
        emb = np.array([[1.0, 0.0, 0.0]])
        score = _first_last_similarity(emb)
        assert score == 0.0


class TestTopicProgressionSmoothness:
    def test_smooth_progression(self):
        emb = np.array([
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.9, 0.1, 0.0],
        ])
        score = _topic_progression_smoothness(emb)
        assert score > 0.5

    def test_single_sentence(self):
        emb = np.array([[1.0, 0.0, 0.0]])
        score = _topic_progression_smoothness(emb)
        assert score == 0.0


class TestScoreParagraph:
    def test_returns_float(self):
        sentences = ["Hello world.", "This is a test."]
        mock_embeddings = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])

        def mock_encoder(s):
            return mock_embeddings[:len(s)]

        score = score_paragraph(sentences, mock_encoder)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_single_sentence_returns_zero(self):
        score = score_paragraph(["Only one."], lambda s: np.array([[1.0]]))
        assert score == 0.0

    def test_empty_returns_zero(self):
        score = score_paragraph([], lambda s: np.array([]))
        assert score == 0.0

    def test_embedding_failure_returns_zero(self):
        def failing_encoder(s):
            raise RuntimeError("embedding failed")
        score = score_paragraph(["A.", "B."], failing_encoder)
        assert score == 0.0


class TestScoreDataset:
    def test_returns_array(self):
        examples = [["Hello.", "World."], ["Test.", "Sentence."]]
        mock_emb = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])

        def mock_encoder(s):
            return mock_emb[:len(s)]

        scores = score_dataset(examples, mock_encoder)
        assert isinstance(scores, np.ndarray)
        assert len(scores) == 2
        assert all(0.0 <= s <= 1.0 for s in scores)
