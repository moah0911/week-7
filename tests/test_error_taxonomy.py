"""Unit tests for error_taxonomy.py module.

Tests the ErrorTaxonomy class and its detectors for categorizing prediction failures.
"""

import numpy as np
import pytest
from src.error_taxonomy import (
    ErrorTaxonomy,
    TopicDriftDetector,
    ContradictionDetector,
    NarrativeFailureDetector,
    TemporalFailureDetector,
    SemanticFailureDetector,
)


@pytest.fixture
def sample_embeddings():
    """Create sample embeddings for testing."""
    np.random.seed(42)
    # Create coherent embeddings (similar)
    coherent = np.random.randn(5, 10)
    coherent = coherent / np.linalg.norm(coherent, axis=1, keepdims=True)
    return coherent


@pytest.fixture
def drift_embeddings():
    """Create embeddings with topic drift."""
    np.random.seed(42)
    # First 3 similar, last 2 different
    base = np.random.randn(1, 10)
    coherent = base + np.random.randn(3, 10) * 0.1
    different = np.random.randn(2, 10) * 2
    embeddings = np.vstack([coherent, different])
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings


@pytest.fixture
def sample_sentences():
    """Create sample sentences for testing."""
    return [
        "The cat sat on the mat.",
        "The dog played in the yard.",
        "The bird flew over the house.",
        "The fish swam in the pond.",
        "The rabbit hopped through the field."
    ]


@pytest.fixture
def contradiction_sentences():
    """Create sentences with contradictions."""
    return [
        "The weather is good today.",
        "The weather is not good today.",
        "It is sunny outside.",
        "It is not sunny outside."
    ]


@pytest.fixture
def temporal_sentences():
    """Create sentences with temporal markers."""
    return [
        "Yesterday I went to the store.",
        "Today I am working from home.",
        "Tomorrow I will visit my friend."
    ]


class TestTopicDriftDetector:
    """Test TopicDriftDetector."""

    def test_init(self):
        """Test initialization."""
        detector = TopicDriftDetector()
        assert detector.similarity_threshold == 0.3
        assert detector.gradual_threshold == 0.15

    def test_detect_coherent(self, sample_embeddings):
        """Test detection with coherent embeddings."""
        detector = TopicDriftDetector()
        result = detector.detect(sample_embeddings)

        assert "type" in result
        assert "score" in result
        assert "mean_similarity" in result
        assert result["type"] in ["none", "gradual_shift", "abrupt_change", "fragmentation", "mixed"]

    def test_detect_drift(self, drift_embeddings):
        """Test detection with drifting embeddings."""
        detector = TopicDriftDetector()
        result = detector.detect(drift_embeddings)

        assert "type" in result
        assert "score" in result
        # Drift embeddings should have lower similarity
        assert result["mean_similarity"] < 0.8

    def test_detect_single_sentence(self):
        """Test detection with single sentence."""
        detector = TopicDriftDetector()
        embeddings = np.random.randn(1, 10)
        result = detector.detect(embeddings)

        assert result["type"] == "none"
        assert result["score"] == 0.0

    def test_cosine_similarity(self):
        """Test cosine similarity computation."""
        detector = TopicDriftDetector()
        a = np.array([1, 0, 0])
        b = np.array([0, 1, 0])
        c = np.array([1, 0, 0])

        assert detector._cosine_similarity(a, b) == pytest.approx(0.0, abs=0.001)
        assert detector._cosine_similarity(a, c) == pytest.approx(1.0, abs=0.001)


class TestContradictionDetector:
    """Test ContradictionDetector."""

    def test_init(self):
        """Test initialization."""
        detector = ContradictionDetector()
        assert detector.similarity_threshold == 0.2

    def test_detect_no_contradiction(self, sample_sentences, sample_embeddings):
        """Test detection with no contradictions."""
        detector = ContradictionDetector()
        result = detector.detect(sample_sentences, sample_embeddings)

        assert "type" in result
        assert "score" in result
        assert result["type"] in ["none", "negation", "implicit", "semantic"]

    def test_detect_negation(self, contradiction_sentences):
        """Test negation detection."""
        detector = ContradictionDetector()
        embeddings = np.random.randn(len(contradiction_sentences), 10)
        result = detector.detect(contradiction_sentences, embeddings)

        # Should detect negation words
        assert "details" in result

    def test_detect_antonyms(self):
        """Test antonym detection."""
        detector = ContradictionDetector()
        sentences = ["The weather is hot.", "The weather is cold."]
        embeddings = np.random.randn(2, 10)

        result = detector.detect(sentences, embeddings)
        assert "details" in result

    def test_negation_words(self):
        """Test negation word set."""
        detector = ContradictionDetector()
        assert "not" in detector.NEGATION_WORDS
        assert "never" in detector.NEGATION_WORDS
        assert "no" in detector.NEGATION_WORDS

    def test_antonym_pairs(self):
        """Test antonym pairs."""
        detector = ContradictionDetector()
        assert ("good", "bad") in detector.ANTONYM_PAIRS
        assert ("hot", "cold") in detector.ANTONYM_PAIRS


class TestNarrativeFailureDetector:
    """Test NarrativeFailureDetector."""

    def test_init(self):
        """Test initialization."""
        detector = NarrativeFailureDetector()
        assert detector.entity_overlap_threshold == 0.1

    def test_detect_coherent(self, sample_sentences, sample_embeddings):
        """Test detection with coherent narrative."""
        detector = NarrativeFailureDetector()
        result = detector.detect(sample_sentences, sample_embeddings)

        assert "type" in result
        assert "score" in result
        assert result["type"] in ["none", "entity", "causal", "narrative_flow"]

    def test_detect_low_entity_overlap(self):
        """Test detection with low entity overlap."""
        detector = NarrativeFailureDetector()
        sentences = [
            "The cat sat on the mat.",
            "Quantum physics is fascinating.",
            "Cooking requires patience."
        ]
        embeddings = np.random.randn(3, 10)

        result = detector.detect(sentences, embeddings)
        assert "details" in result

    def test_causal_connectives(self):
        """Test causal connective detection."""
        detector = NarrativeFailureDetector()
        assert "because" in detector.CAUSAL_CONNECTIVES
        assert "therefore" in detector.CAUSAL_CONNECTIVES

    def test_sequence_markers(self):
        """Test sequence marker detection."""
        detector = NarrativeFailureDetector()
        assert "first" in detector.SEQUENCE_MARKERS
        assert "then" in detector.SEQUENCE_MARKERS
        assert "finally" in detector.SEQUENCE_MARKERS


class TestTemporalFailureDetector:
    """Test TemporalFailureDetector."""

    def test_init(self):
        """Test initialization."""
        detector = TemporalFailureDetector()

    def test_detect_coherent(self, sample_sentences):
        """Test detection with coherent temporal flow."""
        detector = TemporalFailureDetector()
        result = detector.detect(sample_sentences)

        assert "type" in result
        assert "score" in result
        assert result["type"] in ["none", "tense", "sequence", "temporal_marker"]

    def test_detect_temporal_markers(self, temporal_sentences):
        """Test detection with temporal markers."""
        detector = TemporalFailureDetector()
        result = detector.detect(temporal_sentences)

        assert "details" in result

    def test_temporal_markers_set(self):
        """Test temporal markers set."""
        detector = TemporalFailureDetector()
        assert "yesterday" in detector.TEMPORAL_MARKERS
        assert "today" in detector.TEMPORAL_MARKERS
        assert "tomorrow" in detector.TEMPORAL_MARKERS

    def test_tense_indicators(self):
        """Test tense indicators."""
        detector = TemporalFailureDetector()
        assert "was" in detector.TENSE_INDICATORS["past"]
        assert "is" in detector.TENSE_INDICATORS["present"]
        assert "will" in detector.TENSE_INDICATORS["future"]


class TestSemanticFailureDetector:
    """Test SemanticFailureDetector."""

    def test_init(self):
        """Test initialization."""
        detector = SemanticFailureDetector()
        assert detector.coherence_threshold == 0.3

    def test_detect_coherent(self, sample_sentences, sample_embeddings):
        """Test detection with coherent semantics."""
        detector = SemanticFailureDetector()
        result = detector.detect(sample_sentences, sample_embeddings)

        assert "type" in result
        assert "score" in result
        assert result["type"] in ["none", "context"]

    def test_detect_low_coherence(self):
        """Test detection with low coherence."""
        detector = SemanticFailureDetector()
        sentences = ["Topic A", "Topic B", "Topic C"]
        embeddings = np.random.randn(3, 10) * 5  # Spread out embeddings

        result = detector.detect(sentences, embeddings)
        assert "details" in result

    def test_single_sentence(self):
        """Test with single sentence."""
        detector = SemanticFailureDetector()
        sentences = ["Single sentence."]
        embeddings = np.random.randn(1, 10)

        result = detector.detect(sentences, embeddings)
        assert result["score"] == 0.0


class TestErrorTaxonomy:
    """Test ErrorTaxonomy class."""

    def test_init(self):
        """Test initialization."""
        taxonomy = ErrorTaxonomy()
        assert taxonomy.CATEGORIES is not None
        assert len(taxonomy.CATEGORIES) == 5

    def test_classify_failure(self, sample_sentences, sample_embeddings):
        """Test failure classification."""
        taxonomy = ErrorTaxonomy()
        result = taxonomy.classify_failure(
            sample_sentences, sample_embeddings,
            prediction=0, true_label=1, probability=0.3
        )

        assert "primary_category" in result
        assert "primary_score" in result
        assert "subtype" in result
        assert "all_scores" in result
        assert "details" in result
        assert result["primary_category"] in list(taxonomy.CATEGORIES.keys()) + ["other"]

    def test_classify_failure_correct(self, sample_sentences, sample_embeddings):
        """Test classification of correct prediction."""
        taxonomy = ErrorTaxonomy()
        result = taxonomy.classify_failure(
            sample_sentences, sample_embeddings,
            prediction=1, true_label=1, probability=0.9
        )

        assert result["is_correct"] is True

    def test_analyze_failure_batch(self, sample_sentences, sample_embeddings):
        """Test batch analysis."""
        taxonomy = ErrorTaxonomy()

        # Create multiple failures
        failures = []
        for i in range(5):
            result = taxonomy.classify_failure(
                sample_sentences, sample_embeddings,
                prediction=0, true_label=1, probability=0.3
            )
            failures.append(result)

        analysis = taxonomy.analyze_failure_batch(failures)

        assert "total_failures" in analysis
        assert "category_counts" in analysis
        assert "category_stats" in analysis
        assert "dominant_category" in analysis
        assert analysis["total_failures"] == 5

    def test_analyze_empty_batch(self):
        """Test batch analysis with empty list."""
        taxonomy = ErrorTaxonomy()
        analysis = taxonomy.analyze_failure_batch([])
        assert "error" in analysis

    def test_generate_taxonomy_report(self, sample_sentences, sample_embeddings):
        """Test taxonomy report generation."""
        taxonomy = ErrorTaxonomy()

        failures = []
        for i in range(3):
            result = taxonomy.classify_failure(
                sample_sentences, sample_embeddings,
                prediction=0, true_label=1, probability=0.3
            )
            failures.append(result)

        analysis = taxonomy.analyze_failure_batch(failures)
        report = taxonomy.generate_taxonomy_report(analysis)

        assert isinstance(report, str)
        assert "ERROR TAXONOMY REPORT" in report
        assert "SUMMARY" in report

    def test_generate_markdown_report(self, sample_sentences, sample_embeddings):
        """Test markdown report generation."""
        taxonomy = ErrorTaxonomy()

        failures = []
        for i in range(3):
            result = taxonomy.classify_failure(
                sample_sentences, sample_embeddings,
                prediction=0, true_label=1, probability=0.3
            )
            failures.append(result)

        analysis = taxonomy.analyze_failure_batch(failures)
        report = taxonomy.generate_markdown_report(analysis, dataset_name="test_dataset")

        assert isinstance(report, str)
        assert "Error Taxonomy Report" in report
        assert "test_dataset" in report

    def test_categories_structure(self):
        """Test categories structure."""
        taxonomy = ErrorTaxonomy()
        for category, info in taxonomy.CATEGORIES.items():
            assert "description" in info
            assert "subtypes" in info
            assert isinstance(info["subtypes"], list)
