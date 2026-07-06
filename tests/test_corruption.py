import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.corruption_generator import CorruptionGenerator
from src.baselines.sbert_cosine import score_paragraph, cosine_similarity


def mock_embed(sentences):
    n = len(sentences)
    return np.eye(n)[:n]

import numpy as np


class TestCorruptionGenerator:
    def setup_method(self):
        self.generator = CorruptionGenerator(
            source_corpus=[["This is from another story.", "It has different context."]],
            seed=42,
        )
        self.paragraph = [
            "Alice went to the store.",
            "She bought some apples.",
            "She paid at the counter.",
            "Then she walked home.",
        ]

    def test_shuffle_produces_label_zero(self):
        result = self.generator.shuffle_sentences(self.paragraph)
        assert result.label == 0
        assert result.metadata["corruption_type"] == "shuffle"

    def test_shuffle_changes_order(self):
        result = self.generator.shuffle_sentences(self.paragraph)
        assert result.sentences != self.paragraph

    def test_shuffle_preserves_sentences(self):
        result = self.generator.shuffle_sentences(self.paragraph)
        assert sorted(result.sentences) == sorted(self.paragraph)

    def test_swap_adjacent_label_zero(self):
        result = self.generator.swap_adjacent(self.paragraph, position=1)
        assert result.label == 0
        assert result.metadata["corruption_type"] == "swap_adjacent"

    def test_swap_adjacent_swaps_at_position(self):
        result = self.generator.swap_adjacent(self.paragraph, position=1)
        assert result.sentences[1] == self.paragraph[2]
        assert result.sentences[2] == self.paragraph[1]
        assert result.sentences[0] == self.paragraph[0]

    def test_random_insertion_uses_source_corpus(self):
        result = self.generator.random_insertion(self.paragraph)
        assert result.label == 0
        assert len(result.sentences) == len(self.paragraph) + 1
        assert result.metadata["corruption_type"] == "random_insertion"

    def test_random_insertion_with_explicit_sentence(self):
        result = self.generator.random_insertion(self.paragraph, sentence="INSERTED.", position=0)
        assert result.sentences[0] == "INSERTED."
        assert len(result.sentences) == len(self.paragraph) + 1

    def test_distractor_injection_label_zero(self):
        result = self.generator.distractor_injection(self.paragraph)
        assert result.label == 0
        assert result.metadata["corruption_type"] == "distractor_injection"

    def test_contradictory_insertion_label_zero(self):
        result = self.generator.contradictory_insertion(self.paragraph)
        assert result.label == 0
        assert result.metadata["corruption_type"] == "contradictory_insertion"

    def test_contradictory_insertion_adds_sentence(self):
        result = self.generator.contradictory_insertion(self.paragraph)
        assert len(result.sentences) == len(self.paragraph) + 1

    def test_contradictory_insertion_with_custom_fn(self):
        def negate(s):
            return "NOT: " + s
        result = self.generator.contradictory_insertion(self.paragraph, contradiction_fn=negate, position=2)
        assert result.sentences[3].startswith("NOT:")

    def test_generate_all_returns_all_strategies(self):
        results = self.generator.generate_all(self.paragraph)
        types = [r.metadata["corruption_type"] for r in results]
        assert len(results) == 6
        assert set(types) == {"swap_adjacent", "shuffle", "topic_drift", "random_insertion", "distractor_injection", "contradictory_insertion"}

    def test_short_paragraph_handling(self):
        short = ["Only one sentence."]
        result = self.generator.swap_adjacent(short)
        assert result.label == 0
        assert result.metadata["corruption_type"] == "swap_adjacent"

    def test_no_source_corpus_fallback(self):
        gen = CorruptionGenerator(seed=42)
        result = gen.random_insertion(self.paragraph)
        assert result.label == 0
        assert "error" in result.metadata

    def test_reproducible_seed(self):
        gen1 = CorruptionGenerator(seed=123)
        gen2 = CorruptionGenerator(seed=123)
        r1 = gen1.shuffle_sentences(self.paragraph)
        r2 = gen2.shuffle_sentences(self.paragraph)
        assert r1.sentences == r2.sentences


class TestCorruptionScoreImpact:
    def setup_method(self):
        self.generator = CorruptionGenerator(seed=42)
        self.paragraph = [
            "Alice went to the store.",
            "She bought some apples.",
            "She paid at the counter.",
            "Then she walked home.",
        ]

    def test_shuffled_scores_lower_than_original(self):
        def mock_embed(sentences):
            n = len(sentences)
            return np.eye(n)[:n]
        original_score = score_paragraph(self.paragraph, mock_embed)
        corrupted = self.generator.shuffle_sentences(self.paragraph)
        corrupted_score = score_paragraph(corrupted.sentences, mock_embed)
        assert corrupted_score <= original_score
