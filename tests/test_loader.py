import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset_loader import CoherenceExample, DatasetLoader


class TestCoherenceExample:
    def test_valid_example(self):
        ex = CoherenceExample(
            sentences=["Hello.", "World."],
            label=1,
            task="test",
            split="test",
        )
        assert len(ex.sentences) == 2
        assert ex.label == 1

    def test_empty_sentences_raises(self):
        with pytest.raises(ValueError):
            CoherenceExample(
                sentences=[],
                label=1,
                task="test",
                split="test",
            )

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError):
            CoherenceExample(
                sentences=["Test."],
                label=2,
                task="test",
                split="test",
            )

    def test_metadata_default(self):
        ex = CoherenceExample(
            sentences=["Test."],
            label=0,
            task="test",
            split="test",
        )
        assert ex.metadata == {}


class TestDatasetLoader:
    @pytest.fixture
    def loader(self):
        return DatasetLoader(data_dir="data")

    @pytest.fixture
    def mock_examples(self):
        return [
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

    def test_format_paragraphs(self, loader, mock_examples):
        paragraphs = loader.format_paragraphs(mock_examples)
        assert len(paragraphs) == 2
        assert "Alice went to the store. She bought apples." == paragraphs[0]

    def test_extract_sentences(self, loader, mock_examples):
        sentences = loader.extract_sentences(mock_examples)
        assert len(sentences) == 2
        assert len(sentences[0]) == 2

    def test_get_labels(self, loader, mock_examples):
        labels = loader.get_labels(mock_examples)
        assert isinstance(labels, np.ndarray)
        assert labels.tolist() == [1, 0]

    def test_get_statistics(self, loader, mock_examples):
        stats = loader.get_statistics(mock_examples)
        assert stats["num_examples"] == 2
        assert stats["num_coherent"] == 1
        assert stats["num_incoherent"] == 1
        assert stats["coherence_ratio"] == 0.5

    def test_get_statistics_empty(self, loader):
        stats = loader.get_statistics([])
        assert stats == {}

    def test_get_splits(self, loader, mock_examples, monkeypatch):
        def mock_load(self, name, split=None, task=None):
            return mock_examples

        monkeypatch.setattr(DatasetLoader, "load", mock_load)
        train, val, test = loader.get_splits("rocstories")
        assert len(train) == 2
        assert len(val) == 2
        assert len(test) == 2

    def test_load_unknown_dataset(self, loader):
        with pytest.raises(ValueError):
            loader.load("unknown_dataset")
