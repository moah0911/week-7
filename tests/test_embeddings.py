import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import tempfile

from src import embedding_cache as ec
from src.embeddings import _get_model_name


class TestEmbeddingCache:
    def test_hash_sentences(self):
        hashes = ec._hash_sentences(["hello", "world"])
        assert len(hashes) == 2
        assert hashes[0] != hashes[1]
        # Same sentence -> same hash
        hashes2 = ec._hash_sentences(["hello"])
        assert hashes[0] == hashes2[0]

    def test_get_cached_empty(self):
        arr, hits, misses = ec.get_cached("test_model", [])
        assert arr.size == 0
        assert hits == []
        assert misses == []

    def test_set_and_get_cached(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cache.db")
            sentences = ["hello world", "foo bar"]
            embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

            ec.set_cached("m1", sentences, embeddings, cache_path=db_path)
            arr, hits, misses = ec.get_cached("m1", sentences, cache_path=db_path)

            assert len(hits) == 2
            assert misses == []
            np.testing.assert_array_almost_equal(arr, embeddings)

    def test_model_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cache.db")
            sentences = ["shared sentence"]
            emb_a = np.array([[1.0, 2.0]], dtype=np.float32)
            emb_b = np.array([[3.0, 4.0]], dtype=np.float32)

            ec.set_cached("model_a", sentences, emb_a, cache_path=db_path)
            ec.set_cached("model_b", sentences, emb_b, cache_path=db_path)

            arr_a, _, _ = ec.get_cached("model_a", sentences, cache_path=db_path)
            arr_b, _, _ = ec.get_cached("model_b", sentences, cache_path=db_path)

            np.testing.assert_array_almost_equal(arr_a, emb_a)
            np.testing.assert_array_almost_equal(arr_b, emb_b)


class TestGetModelName:
    def test_model_name_or_path(self):
        class MockModel:
            model_name_or_path = "test/model"
        assert _get_model_name(MockModel()) == "test/model"

    def test_model_card_data(self):
        class MockCard:
            model_id = "card/model"
        class MockModel:
            model_card_data = MockCard()
        assert _get_model_name(MockModel()) == "card/model"

    def test_fallback(self):
        class MockModel:
            pass
        name = _get_model_name(MockModel())
        assert "MockModel" in name
