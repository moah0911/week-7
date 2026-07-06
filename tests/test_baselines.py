import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.sbert_cosine import (
    cosine_similarity,
    pairwise_cosine_similarities,
    score_paragraph as cosine_score_paragraph,
    classify_coherence,
)
from src.baselines.entity_continuity import (
    jaccard_similarity,
    entity_overlap_score,
    score_paragraph as entity_score_paragraph,
)
from src.baselines.bge_m3_cosine import (
    score_paragraph as bge_m3_score_paragraph,
    score_dataset as bge_m3_score_dataset,
    classify_coherence as bge_m3_classify_coherence,
)
from src.baselines.global_coherence import (
    score_paragraph as global_score_paragraph,
    score_dataset as global_score_dataset,
    classify_coherence as global_classify_coherence,
    _mean_all_pairwise_similarity,
    _centroid_coherence,
    _first_last_similarity,
    _topic_progression_smoothness,
)


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0])
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert cosine_similarity(v1, v2) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert cosine_similarity(v1, v2) == pytest.approx(-1.0)

    def test_zero_vector(self):
        v1 = np.array([0.0, 0.0])
        v2 = np.array([1.0, 0.0])
        assert cosine_similarity(v1, v2) == 0.0


class TestPairwiseCosineSimilarities:
    def test_basic(self):
        embeddings = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])
        sims = pairwise_cosine_similarities(embeddings)
        assert len(sims) == 2
        assert sims[0] == pytest.approx(1.0)
        assert sims[1] == pytest.approx(0.0)

    def test_single_embedding(self):
        embeddings = np.array([[1.0, 0.0]])
        sims = pairwise_cosine_similarities(embeddings)
        assert sims == []


class TestCosineScoreParagraph:
    def test_mock_embeddings(self):
        def mock_embed(sentences):
            n = len(sentences)
            return np.eye(n)[:n]

        score = cosine_score_paragraph(["a", "b", "c"], mock_embed)
        assert 0.0 <= score <= 1.0

    def test_single_sentence(self):
        score = cosine_score_paragraph(["only one"], lambda x: np.array([[1.0]]))
        assert score == 0.0

    def test_embedding_failure(self):
        def fail_embed(sentences):
            raise RuntimeError("embedding failed")

        score = cosine_score_paragraph(["a", "b"], fail_embed)
        assert score == 0.0

    def test_negative_cosine_clipped_to_zero(self):
        def mock_embed(sentences):
            return np.array([
                [1.0, 0.0],
                [-1.0, 0.0],
            ])

        score = cosine_score_paragraph(["a", "b"], mock_embed)
        assert score == 0.0


class TestClassifyCoherence:
    def test_basic(self):
        scores = np.array([0.8, 0.3, 0.6, 0.1])
        predictions = classify_coherence(scores, threshold=0.5)
        assert predictions.tolist() == [1, 0, 1, 0]

    def test_custom_threshold(self):
        scores = np.array([0.8, 0.3, 0.6, 0.1])
        predictions = classify_coherence(scores, threshold=0.7)
        assert predictions.tolist() == [1, 0, 0, 0]


class TestJaccardSimilarity:
    def test_identical_sets(self):
        assert jaccard_similarity({"a", "b"}, {"a", "b"}) == 1.0

    def test_disjoint_sets(self):
        assert jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        sim = jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"})
        assert sim == pytest.approx(2 / 4)

    def test_empty_sets(self):
        # Both empty implies consistent absence (coherent by lack of entities)
        assert jaccard_similarity(set(), set()) == 1.0

    def test_one_empty(self):
        assert jaccard_similarity({"a"}, set()) == 0.0


class TestEntityOverlapScore:
    def test_single_sentence(self):
        score = entity_overlap_score(["Alice went to the store."])
        assert score == 0.0

    def test_repeated_sentence(self):
        score = entity_overlap_score(
            ["Alice went to the store.", "Alice went to the store."]
        )
        assert score == 1.0

    def test_no_entity_overlap(self):
        score = entity_overlap_score(
            ["Alice went to the store.", "Bob played in the park."]
        )
        assert score == 0.0


class TestEntityScoreParagraph:
    def test_single_sentence(self):
        score = entity_score_paragraph(["Only one sentence here."])
        assert score == 0.0

    def test_coherent_paragraph_scores_higher(self):
        coherent = [
            "Alice went to the store.",
            "Alice bought some apples.",
            "She paid for them at the counter.",
        ]
        incoherent = [
            "Alice went to the store.",
            "The moon is made of cheese.",
            "Quantum physics is difficult.",
        ]
        score_coherent = entity_score_paragraph(coherent)
        score_incoherent = entity_score_paragraph(incoherent)
        assert score_coherent >= score_incoherent


class TestBGE3CosineScoreParagraph:
    def test_mock_embeddings(self):
        def mock_embed(sentences):
            n = len(sentences)
            return np.eye(n)[:n]

        score = bge_m3_score_paragraph(["a", "b", "c"], mock_embed)
        assert 0.0 <= score <= 1.0

    def test_single_sentence(self):
        score = bge_m3_score_paragraph(["only one"], lambda x: np.array([[1.0]]))
        assert score == 0.0

    def test_embedding_failure(self):
        def fail_embed(sentences):
            raise RuntimeError("embedding failed")

        score = bge_m3_score_paragraph(["a", "b"], fail_embed)
        assert score == 0.0


class TestBGE3ClassifyCoherence:
    def test_basic(self):
        scores = np.array([0.8, 0.3, 0.6, 0.1])
        predictions = bge_m3_classify_coherence(scores, threshold=0.5)
        assert predictions.tolist() == [1, 0, 1, 0]


class TestGlobalCoherenceSubSignals:
    def test_mean_all_pairwise(self):
        embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        score = _mean_all_pairwise_similarity(embeddings)
        assert 0.0 <= score <= 1.0

    def test_centroid_coherence(self):
        embeddings = np.array([[1.0, 0.0], [1.0, 0.0]])
        score = _centroid_coherence(embeddings)
        assert score == pytest.approx(1.0)

    def test_first_last_same(self):
        embeddings = np.array([[1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
        score = _first_last_similarity(embeddings)
        assert score == pytest.approx(1.0)

    def test_topic_progression_smooth(self):
        embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]])
        score = _topic_progression_smoothness(embeddings)
        assert 0.0 <= score <= 1.0

    def test_single_sentence(self):
        assert _mean_all_pairwise_similarity(np.array([[1.0]])) == 0.0
        assert _centroid_coherence(np.array([[1.0]])) == 0.0
        assert _first_last_similarity(np.array([[1.0]])) == 0.0
        assert _topic_progression_smoothness(np.array([[1.0]])) == 0.0


class TestGlobalCoherenceScoreParagraph:
    def test_mock_embeddings(self):
        def mock_embed(sentences):
            n = len(sentences)
            return np.eye(n)[:n]

        score = global_score_paragraph(["a", "b", "c"], mock_embed)
        assert 0.0 <= score <= 1.0

    def test_single_sentence(self):
        score = global_score_paragraph(["only one"], lambda x: np.array([[1.0]]))
        assert score == 0.0

    def test_embedding_failure(self):
        def fail_embed(sentences):
            raise RuntimeError("failed")

        score = global_score_paragraph(["a", "b"], fail_embed)
        assert score == 0.0


class TestGlobalCoherenceClassify:
    def test_basic(self):
        scores = np.array([0.8, 0.3, 0.6, 0.1])
        predictions = global_classify_coherence(scores, threshold=0.5)
        assert predictions.tolist() == [1, 0, 1, 0]
