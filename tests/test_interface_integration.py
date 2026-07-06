import pytest
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.features.interface.interface_for_gowtham import score_paragraph, feature_vector


class TestScoreParagraph:
    def test_coherent_paragraph(self):
        sentences = [
            "Quantum computers use qubits.",
            "Qubits exist in superposition.",
            "This enables parallel computation.",
        ]
        result = score_paragraph(sentences)
        assert "coherence_score" in result
        assert "neighbor_score" in result
        assert "n_shifts" in result
        assert "grade" in result
        assert "label" in result
        assert isinstance(result["coherence_score"], float)
        assert isinstance(result["neighbor_score"], float)
        assert isinstance(result["n_shifts"], int)

    def test_incoherent_paragraph(self):
        sentences = [
            "I had pasta for lunch today.",
            "Quantum entanglement links distant particles instantaneously.",
            "The football match ended in a penalty shootout.",
        ]
        result = score_paragraph(sentences)
        assert result["coherence_score"] >= 0.0
        assert result["label"] in [0, 1]

    def test_single_sentence_returns_low(self):
        result = score_paragraph(["Only one sentence here."])
        assert result["coherence_score"] == 0.0
        assert result["neighbor_score"] == 0.0
        assert result["grade"] == "LOW"
        assert result["label"] == 0

    def test_empty_list_returns_low(self):
        result = score_paragraph([])
        assert result["coherence_score"] == 0.0
        assert result["label"] == 0

    def test_returns_all_expected_keys(self):
        result = score_paragraph(["Sentence one.", "Sentence two."])
        expected_keys = {"coherence_score", "neighbor_score", "n_shifts", "grade", "label"}
        assert expected_keys.issubset(set(result.keys()))


class TestFeatureVector:
    def test_returns_list_of_four(self):
        sentences = [
            "Natural language processing enables computers to understand text.",
            "Transformers replaced recurrent networks as the dominant architecture.",
        ]
        vec = feature_vector(sentences)
        assert isinstance(vec, list)
        assert len(vec) == 4

    def test_feature_order(self):
        sentences = [
            "Quantum computing exploits quantum mechanical phenomena.",
            "Superposition allows qubits to encode multiple states.",
        ]
        vec = feature_vector(sentences)
        assert vec[0] == pytest.approx(0.0, abs=1.0)
        assert vec[1] == pytest.approx(0.0, abs=1.0)
        assert isinstance(vec[2], int)
        assert isinstance(vec[3], float)

    def test_coherent_higher_than_incoherent(self):
        coherent = [
            "Quantum computers exploit superposition for parallel computation.",
            "Qubits can represent 0 and 1 simultaneously unlike classical bits.",
            "This enables exponential speedup for certain problem classes.",
        ]
        incoherent = [
            "I had pasta for lunch today.",
            "Quantum entanglement links distant particles instantaneously.",
            "The football match ended in a penalty shootout.",
        ]
        vec_coh = feature_vector(coherent)
        vec_incoh = feature_vector(incoherent)
        assert vec_coh[0] > vec_incoh[0]

    def test_features_for_classifier(self):
        sentences = [
            "Quantum computers exploit superposition for parallel computation.",
            "Qubits can represent 0 and 1 simultaneously unlike classical bits.",
        ]
        vec = feature_vector(sentences)
        X = vec[:3]
        assert len(X) == 3
        assert isinstance(X[0], float)
        assert isinstance(X[1], float)
        assert isinstance(X[2], int)


class TestDay20Exports:
    def test_coherent_quantum_scores(self):
        with open("data/features/interface/day20_exports/coherent_quantum.json") as f:
            data = json.load(f)
        assert data["coherence_score"] == pytest.approx(0.146, abs=0.01)
        assert data["neighbor_score"] == pytest.approx(0.2879, abs=0.01)

    def test_incoherent_para_scores(self):
        with open("data/features/interface/day20_exports/incoherent_para.json") as f:
            data = json.load(f)
        assert data["coherence_score"] == pytest.approx(0.0281, abs=0.01)
        assert data["neighbor_score"] == pytest.approx(0.0291, abs=0.01)

    def test_topic_shift_para_scores(self):
        with open("data/features/interface/day20_exports/topic_shift_para.json") as f:
            data = json.load(f)
        assert data["coherence_score"] == pytest.approx(0.0892, abs=0.01)
        assert data["neighbor_score"] == pytest.approx(0.145, abs=0.01)
