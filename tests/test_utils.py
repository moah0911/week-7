import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np

from src.utils import cosine_similarity, pairwise_cosine_similarities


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

    def test_45_degrees(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([1.0, 1.0])
        assert cosine_similarity(v1, v2) == pytest.approx(1.0 / np.sqrt(2))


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

    def test_negative_similarity(self):
        embeddings = np.array([
            [1.0, 0.0],
            [-1.0, 0.0],
        ])
        sims = pairwise_cosine_similarities(embeddings)
        assert len(sims) == 1
        assert sims[0] == pytest.approx(-1.0)
