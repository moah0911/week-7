"""
Error Taxonomy Module

Categorizes prediction failures into semantic categories:
- Topic Drift Failures (gradual shift, abrupt change, fragmentation)
- Contradiction Failures (direct, implicit, negation)
- Narrative Failures (temporal, causal, entity)
- Semantic Failures (ambiguity, polysemy, context)
- Temporal Failures (sequence, tense, anachronism)

Day 38: Advanced Failure Analysis
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

import numpy as np

logger = logging.getLogger(__name__)


class TopicDriftDetector:
    """Detects topic drift in sentence sequences."""

    def __init__(self, similarity_threshold: float = 0.3, gradual_threshold: float = 0.15):
        """
        Initialize TopicDriftDetector.

        Parameters
        ----------
        similarity_threshold : float
            Threshold for abrupt topic change detection.
        gradual_threshold : float
            Threshold for gradual drift detection.
        """
        self.similarity_threshold = similarity_threshold
        self.gradual_threshold = gradual_threshold

    def detect(self, embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Detect topic drift in a sequence of sentence embeddings.

        Parameters
        ----------
        embeddings : np.ndarray of shape (n_sentences, embedding_dim)
            Sentence embeddings.

        Returns
        -------
        dict with drift type, scores, and details
        """
        n_sentences = len(embeddings)
        if n_sentences < 2:
            return {"type": "none", "score": 0.0, "details": []}

        # Compute pairwise similarities
        similarities = []
        for i in range(n_sentences - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)

        similarities = np.array(similarities)
        mean_sim = float(np.mean(similarities))
        min_sim = float(np.min(similarities))

        # Detect drift types
        details = []
        drift_type = "none"
        drift_score = 0.0

        # Check for abrupt change (large drop in similarity)
        abrupt_changes = []
        for i, sim in enumerate(similarities):
            if sim < self.similarity_threshold:
                abrupt_changes.append({
                    "position": i,
                    "similarity": float(sim),
                    "description": f"Low similarity ({sim:.3f}) between sentences {i+1} and {i+2}"
                })

        if abrupt_changes:
            drift_type = "abrupt_change"
            drift_score = 1.0 - min_sim
            details.extend(abrupt_changes)

        # Check for gradual drift (declining similarity trend)
        if n_sentences >= 3:
            first_half_mean = float(np.mean(similarities[:len(similarities)//2]))
            second_half_mean = float(np.mean(similarities[len(similarities)//2:]))
            drift_magnitude = first_half_mean - second_half_mean

            if drift_magnitude > self.gradual_threshold:
                if drift_type == "none":
                    drift_type = "gradual_shift"
                else:
                    drift_type = "mixed"
                drift_score = max(drift_score, drift_magnitude)
                details.append({
                    "position": "global",
                    "drift_magnitude": float(drift_magnitude),
                    "description": f"Gradual topic shift: first-half sim={first_half_mean:.3f}, second-half sim={second_half_mean:.3f}"
                })

        # Check for fragmentation (all similarities low)
        if mean_sim < self.similarity_threshold * 1.5:
            if drift_type == "none":
                drift_type = "fragmentation"
            drift_score = max(drift_score, 1.0 - mean_sim)
            details.append({
                "position": "global",
                "mean_similarity": float(mean_sim),
                "description": f"Topic fragmentation: mean similarity={mean_sim:.3f}"
            })

        return {
            "type": drift_type,
            "score": float(drift_score),
            "mean_similarity": mean_sim,
            "min_similarity": min_sim,
            "details": details
        }

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class ContradictionDetector:
    """Detects contradictions in sentence sequences."""

    NEGATION_WORDS = {
        "not", "no", "never", "neither", "nobody", "nothing",
        "nowhere", "nor", "cannot", "can't", "won't", "don't",
        "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
        "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't",
        "couldn't", "mustn't", "impossible", "unable"
    }

    ANTONYM_PAIRS = [
        ("good", "bad"), ("hot", "cold"), ("big", "small"),
        ("fast", "slow"), ("happy", "sad"), ("true", "false"),
        ("right", "wrong"), ("up", "down"), ("in", "out"),
        ("before", "after"), ("start", "end"), ("begin", "finish"),
        ("increase", "decrease"), ("more", "less"), ("high", "low"),
        ("strong", "weak"), ("rich", "poor"), ("old", "young"),
    ]

    def __init__(self, similarity_threshold: float = 0.2):
        """
        Initialize ContradictionDetector.

        Parameters
        ----------
        similarity_threshold : float
            Threshold for detecting semantic opposition.
        """
        self.similarity_threshold = similarity_threshold

    def detect(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Detect contradictions in sentences.

        Parameters
        ----------
        sentences : list of str
            Input sentences.
        embeddings : np.ndarray
            Sentence embeddings.

        Returns
        -------
        dict with contradiction type, score, and details
        """
        details = []
        contradiction_score = 0.0

        # Check for negation patterns
        negation_results = self._detect_negation(sentences)
        if negation_results:
            details.extend(negation_results)
            contradiction_score = max(contradiction_score, 0.5)

        # Check for antonym pairs
        antonym_results = self._detect_antonyms(sentences)
        if antonym_results:
            details.extend(antonym_results)
            contradiction_score = max(contradiction_score, 0.6)

        # Check for semantic opposition (very low similarity between sentences)
        n_sentences = len(embeddings)
        if n_sentences >= 2:
            for i in range(n_sentences):
                for j in range(i + 1, n_sentences):
                    sim = self._cosine_similarity(embeddings[i], embeddings[j])
                    if sim < self.similarity_threshold:
                        details.append({
                            "type": "semantic_opposition",
                            "sentences": [i, j],
                            "similarity": float(sim),
                            "description": f"Very low similarity ({sim:.3f}) between sentences {i+1} and {j+1}"
                        })
                        contradiction_score = max(contradiction_score, 0.4)

        # Determine contradiction type
        contradiction_type = "none"
        if contradiction_score > 0:
            types = set(d.get("type", "") for d in details)
            if "negation" in types:
                contradiction_type = "negation"
            elif "antonym" in types:
                contradiction_type = "implicit"
            elif "semantic_opposition" in types:
                contradiction_type = "semantic"

        return {
            "type": contradiction_type,
            "score": float(contradiction_score),
            "details": details
        }

    def _detect_negation(self, sentences: List[str]) -> List[Dict]:
        """Detect negation patterns across sentences."""
        results = []
        sentence_negations = []

        for i, sent in enumerate(sentences):
            words = set(sent.lower().split())
            negations = words.intersection(self.NEGATION_WORDS)
            if negations:
                sentence_negations.append({
                    "sentence": i,
                    "negation_words": list(negations)
                })

        # If multiple sentences have negation, potential contradiction
        if len(sentence_negations) >= 2:
            results.append({
                "type": "negation",
                "sentences": [s["sentence"] for s in sentence_negations],
                "description": f"Multiple sentences contain negation words"
            })

        return results

    def _detect_antonyms(self, sentences: List[str]) -> List[Dict]:
        """Detect antonym pairs across sentences."""
        results = []
        all_words = []

        for i, sent in enumerate(sentences):
            words = set(sent.lower().split())
            all_words.append(words)

        # Check for antonym pairs across sentences
        for i, words_i in enumerate(all_words):
            for j, words_j in enumerate(all_words):
                if i >= j:
                    continue
                for word1, word2 in self.ANTONYM_PAIRS:
                    if (word1 in words_i and word2 in words_j) or \
                       (word2 in words_i and word1 in words_j):
                        results.append({
                            "type": "antonym",
                            "sentences": [i, j],
                            "antonym_pair": (word1, word2),
                            "description": f"Antonym pair '{word1}/{word2}' found in sentences {i+1} and {j+1}"
                        })

        return results

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class NarrativeFailureDetector:
    """Detects narrative coherence failures."""

    CAUSAL_CONNECTIVES = {
        "because", "therefore", "thus", "hence", "consequently",
        "so", "since", "as", "accordingly", "furthermore",
        "moreover", "additionally", "also", "however", "but",
        "although", "despite", "nevertheless", "yet", "still"
    }

    SEQUENCE_MARKERS = {
        "first", "second", "third", "then", "next", "finally",
        "last", "before", "after", "meanwhile", "subsequently",
        "previously", "later", "earlier", "eventually"
    }

    def __init__(self, entity_overlap_threshold: float = 0.1):
        """
        Initialize NarrativeFailureDetector.

        Parameters
        ----------
        entity_overlap_threshold : float
            Threshold for entity continuity detection.
        """
        self.entity_overlap_threshold = entity_overlap_threshold

    def detect(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Detect narrative failures.

        Parameters
        ----------
        sentences : list of str
            Input sentences.
        embeddings : np.ndarray
            Sentence embeddings.

        Returns
        -------
        dict with failure type, score, and details
        """
        details = []
        failure_score = 0.0

        # Check entity continuity
        entity_results = self._check_entity_continuity(sentences)
        if entity_results["score"] > 0:
            details.extend(entity_results["details"])
            failure_score = max(failure_score, entity_results["score"])

        # Check causal coherence
        causal_results = self._check_causal_coherence(sentences, embeddings)
        if causal_results["score"] > 0:
            details.extend(causal_results["details"])
            failure_score = max(failure_score, causal_results["score"])

        # Check narrative flow
        flow_results = self._check_narrative_flow(embeddings)
        if flow_results["score"] > 0:
            details.extend(flow_results["details"])
            failure_score = max(failure_score, flow_results["score"])

        # Determine failure type
        failure_type = "none"
        if failure_score > 0:
            types = set(d.get("type", "") for d in details)
            if "entity" in types:
                failure_type = "entity"
            elif "causal" in types:
                failure_type = "causal"
            elif "flow" in types:
                failure_type = "narrative_flow"

        return {
            "type": failure_type,
            "score": float(failure_score),
            "details": details
        }

    def _check_entity_continuity(self, sentences: List[str]) -> Dict[str, Any]:
        """Check entity continuity across sentences."""
        # Extract nouns/entities from each sentence
        sentence_entities = []
        for sent in sentences:
            words = set(sent.lower().split())
            # Simple heuristic: words that start with capital or are nouns
            entities = {w for w in words if len(w) > 2 and w[0].isupper()}
            sentence_entities.append(entities)

        # Check overlap between consecutive sentences
        overlaps = []
        for i in range(len(sentence_entities) - 1):
            if sentence_entities[i] and sentence_entities[i + 1]:
                overlap = len(sentence_entities[i].intersection(sentence_entities[i + 1]))
                total = len(sentence_entities[i].union(sentence_entities[i + 1]))
                overlap_ratio = overlap / total if total > 0 else 0.0
                overlaps.append(overlap_ratio)

        details = []
        score = 0.0

        if overlaps:
            mean_overlap = float(np.mean(overlaps))
            if mean_overlap < self.entity_overlap_threshold:
                score = 1.0 - mean_overlap / self.entity_overlap_threshold
                details.append({
                    "type": "entity",
                    "mean_overlap": mean_overlap,
                    "description": f"Low entity continuity: mean overlap={mean_overlap:.3f}"
                })

        return {"score": score, "details": details}

    def _check_causal_coherence(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """Check causal coherence."""
        details = []
        score = 0.0

        # Check for causal connectives
        has_causal = False
        for i, sent in enumerate(sentences):
            words = set(sent.lower().split())
            causal_words = words.intersection(self.CAUSAL_CONNECTIVES)
            if causal_words:
                has_causal = True

        # If no causal connectives and low similarity, potential issue
        if not has_causal and len(embeddings) >= 2:
            similarities = []
            for i in range(len(embeddings) - 1):
                sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
                similarities.append(sim)

            mean_sim = float(np.mean(similarities))
            if mean_sim < 0.3:
                score = 0.3
                details.append({
                    "type": "causal",
                    "mean_similarity": mean_sim,
                    "description": f"No causal connectives and low coherence (sim={mean_sim:.3f})"
                })

        return {"score": score, "details": details}

    def _check_narrative_flow(self, embeddings: np.ndarray) -> Dict[str, Any]:
        """Check narrative flow using first/last sentence similarity."""
        details = []
        score = 0.0

        if len(embeddings) >= 2:
            first_last_sim = self._cosine_similarity(embeddings[0], embeddings[-1])
            if first_last_sim < 0.2:
                score = 0.4
                details.append({
                    "type": "flow",
                    "first_last_similarity": float(first_last_sim),
                    "description": f"Low first/last sentence similarity ({first_last_sim:.3f})"
                })

        return {"score": score, "details": details}

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class TemporalFailureDetector:
    """Detects temporal coherence failures."""

    TEMPORAL_MARKERS = {
        "yesterday", "today", "tomorrow", "now", "then",
        "before", "after", "during", "while", "when",
        "earlier", "later", "soon", "recently", "previously",
        "currently", "presently", "formerly", "subsequently",
        "meanwhile", "simultaneously", "immediately"
    }

    TENSE_INDICATORS = {
        "past": {"was", "were", "had", "did", "went", "came", "said", "made", "got"},
        "present": {"is", "are", "has", "have", "do", "does", "go", "come", "say"},
        "future": {"will", "shall", "going", "might", "could", "would"}
    }

    SEQUENCE_WORDS = {
        "first", "second", "third", "fourth", "fifth",
        "then", "next", "finally", "last", "begin", "start",
        "end", "finish", "conclude", "initiate", "terminate"
    }

    def __init__(self):
        """Initialize TemporalFailureDetector."""
        pass

    def detect(self, sentences: List[str]) -> Dict[str, Any]:
        """
        Detect temporal failures.

        Parameters
        ----------
        sentences : list of str
            Input sentences.

        Returns
        -------
        dict with failure type, score, and details
        """
        details = []
        failure_score = 0.0

        # Check temporal marker consistency
        temporal_results = self._check_temporal_markers(sentences)
        if temporal_results["score"] > 0:
            details.extend(temporal_results["details"])
            failure_score = max(failure_score, temporal_results["score"])

        # Check tense consistency
        tense_results = self._check_tense_consistency(sentences)
        if tense_results["score"] > 0:
            details.extend(tense_results["details"])
            failure_score = max(failure_score, tense_results["score"])

        # Check sequence coherence
        sequence_results = self._check_sequence_coherence(sentences)
        if sequence_results["score"] > 0:
            details.extend(sequence_results["details"])
            failure_score = max(failure_score, sequence_results["score"])

        # Determine failure type
        failure_type = "none"
        if failure_score > 0:
            types = set(d.get("type", "") for d in details)
            if "tense" in types:
                failure_type = "tense"
            elif "sequence" in types:
                failure_type = "sequence"
            elif "temporal" in types:
                failure_type = "temporal_marker"

        return {
            "type": failure_type,
            "score": float(failure_score),
            "details": details
        }

    def _check_temporal_markers(self, sentences: List[str]) -> Dict[str, Any]:
        """Check temporal marker consistency."""
        details = []
        score = 0.0

        sentence_temporal = []
        for i, sent in enumerate(sentences):
            words = set(sent.lower().split())
            temporal = words.intersection(self.TEMPORAL_MARKERS)
            sentence_temporal.append(temporal)

        # Check for conflicting temporal markers
        has_temporal = [bool(t) for t in sentence_temporal]
        if sum(has_temporal) >= 2:
            # Check for temporal conflicts
            temporal_types = []
            for temporal in sentence_temporal:
                if "yesterday" in temporal or "previously" in temporal or "earlier" in temporal:
                    temporal_types.append("past")
                elif "today" in temporal or "now" in temporal or "currently" in temporal:
                    temporal_types.append("present")
                elif "tomorrow" in temporal or "soon" in temporal:
                    temporal_types.append("future")

            if len(set(temporal_types)) > 1:
                score = 0.5
                details.append({
                    "type": "temporal",
                    "temporal_types": temporal_types,
                    "description": f"Conflicting temporal markers: {temporal_types}"
                })

        return {"score": score, "details": details}

    def _check_tense_consistency(self, sentences: List[str]) -> Dict[str, Any]:
        """Check tense consistency across sentences."""
        details = []
        score = 0.0

        sentence_tenses = []
        for sent in sentences:
            words = set(sent.lower().split())
            tenses = {}
            for tense, markers in self.TENSE_INDICATORS.items():
                overlap = words.intersection(markers)
                if overlap:
                    tenses[tense] = len(overlap)

            if tenses:
                dominant_tense = max(tenses, key=tenses.get)
                sentence_tenses.append(dominant_tense)
            else:
                sentence_tenses.append("unknown")

        # Check for tense shifts
        known_tenses = [t for t in sentence_tenses if t != "unknown"]
        if len(known_tenses) >= 2:
            unique_tenses = set(known_tenses)
            if len(unique_tenses) > 1:
                score = 0.4
                details.append({
                    "type": "tense",
                    "tenses": sentence_tenses,
                    "description": f"Tense inconsistency: {sentence_tenses}"
                })

        return {"score": score, "details": details}

    def _check_sequence_coherence(self, sentences: List[str]) -> Dict[str, Any]:
        """Check sequence word coherence."""
        details = []
        score = 0.0

        sequence_positions = []
        for i, sent in enumerate(sentences):
            words = set(sent.lower().split())
            seq_words = words.intersection(self.SEQUENCE_WORDS)
            if seq_words:
                sequence_positions.append({
                    "sentence": i,
                    "words": list(seq_words)
                })

        # Check for sequence violations
        if len(sequence_positions) >= 2:
            # Check if sequence markers appear in wrong order
            for i in range(len(sequence_positions) - 1):
                pos1 = sequence_positions[i]["sentence"]
                pos2 = sequence_positions[i + 1]["sentence"]
                words1 = set(sequence_positions[i]["words"])
                words2 = set(sequence_positions[i + 1]["words"])

                # Check for "finally" before "first"
                if "finally" in words1 and "first" in words2:
                    if pos1 < pos2:
                        score = 0.6
                        details.append({
                            "type": "sequence",
                            "description": f"Sequence violation: 'finally' (sentence {pos1+1}) before 'first' (sentence {pos2+1})"
                        })

        return {"score": score, "details": details}


class SemanticFailureDetector:
    """Detects semantic coherence failures."""

    def __init__(self, coherence_threshold: float = 0.3):
        """
        Initialize SemanticFailureDetector.

        Parameters
        ----------
        coherence_threshold : float
            Threshold for semantic coherence detection.
        """
        self.coherence_threshold = coherence_threshold

    def detect(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """
        Detect semantic failures.

        Parameters
        ----------
        sentences : list of str
            Input sentences.
        embeddings : np.ndarray
            Sentence embeddings.

        Returns
        -------
        dict with failure type, score, and details
        """
        details = []
        failure_score = 0.0

        # Check centroid coherence
        centroid_results = self._check_centroid_coherence(embeddings)
        if centroid_results["score"] > 0:
            details.extend(centroid_results["details"])
            failure_score = max(failure_score, centroid_results["score"])

        # Check topic progression
        progression_results = self._check_topic_progression(embeddings)
        if progression_results["score"] > 0:
            details.extend(progression_results["details"])
            failure_score = max(failure_score, progression_results["score"])

        # Determine failure type
        failure_type = "none"
        if failure_score > 0:
            failure_type = "context"

        return {
            "type": failure_type,
            "score": float(failure_score),
            "details": details
        }

    def _check_centroid_coherence(self, embeddings: np.ndarray) -> Dict[str, Any]:
        """Check centroid coherence."""
        details = []
        score = 0.0

        if len(embeddings) < 2:
            return {"score": 0.0, "details": []}

        centroid = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0:
            return {"score": 0.0, "details": []}

        centroid = centroid / norm

        similarities = []
        for emb in embeddings:
            sim = self._cosine_similarity(emb, centroid)
            similarities.append(sim)

        mean_sim = float(np.mean(similarities))
        if mean_sim < self.coherence_threshold:
            score = 1.0 - mean_sim / self.coherence_threshold
            details.append({
                "type": "context",
                "centroid_similarity": mean_sim,
                "description": f"Low centroid coherence: {mean_sim:.3f}"
            })

        return {"score": score, "details": details}

    def _check_topic_progression(self, embeddings: np.ndarray) -> Dict[str, Any]:
        """Check topic progression smoothness."""
        details = []
        score = 0.0

        if len(embeddings) < 3:
            return {"score": 0.0, "details": []}

        # Compute consecutive similarities
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            similarities.append(sim)

        # Check for erratic progression (high variance)
        sim_std = float(np.std(similarities))
        if sim_std > 0.3:
            score = min(1.0, sim_std)
            details.append({
                "type": "progression",
                "similarity_std": sim_std,
                "description": f"Erratic topic progression: similarity std={sim_std:.3f}"
            })

        return {"score": score, "details": details}

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class ErrorTaxonomy:
    """
    Categorizes prediction failures into semantic categories.

    Categories:
    - Topic Drift: gradual_shift, abrupt_change, fragmentation
    - Contradiction: direct, implicit, negation
    - Narrative: temporal, causal, entity
    - Semantic: ambiguity, polysemy, context
    - Temporal: sequence, tense, anachronism
    """

    CATEGORIES = {
        "topic_drift": {
            "description": "Failures caused by topic changes",
            "subtypes": ["gradual_shift", "abrupt_change", "fragmentation"]
        },
        "contradiction": {
            "description": "Failures caused by contradictory content",
            "subtypes": ["direct", "implicit", "negation"]
        },
        "narrative": {
            "description": "Failures in narrative coherence",
            "subtypes": ["temporal", "causal", "entity"]
        },
        "semantic": {
            "description": "Failures in semantic coherence",
            "subtypes": ["ambiguity", "polysemy", "context"]
        },
        "temporal": {
            "description": "Failures in temporal ordering",
            "subtypes": ["sequence", "tense", "anachronism"]
        }
    }

    def __init__(self):
        """Initialize ErrorTaxonomy with detectors."""
        self.topic_drift_detector = TopicDriftDetector()
        self.contradiction_detector = ContradictionDetector()
        self.narrative_detector = NarrativeFailureDetector()
        self.temporal_detector = TemporalFailureDetector()
        self.semantic_detector = SemanticFailureDetector()

    def classify_failure(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        prediction: int,
        true_label: int,
        probability: float = 0.5
    ) -> Dict[str, Any]:
        """
        Classify a single failure into taxonomy.

        Parameters
        ----------
        sentences : list of str
            Input sentences.
        embeddings : np.ndarray
            Sentence embeddings.
        prediction : int
            Predicted label.
        true_label : int
            True label.
        probability : float
            Prediction probability.

        Returns
        -------
        dict with category, subtype, score, and details
        """
        # Run all detectors
        topic_result = self.topic_drift_detector.detect(embeddings)
        contradiction_result = self.contradiction_detector.detect(sentences, embeddings)
        narrative_result = self.narrative_detector.detect(sentences, embeddings)
        temporal_result = self.temporal_detector.detect(sentences)
        semantic_result = self.semantic_detector.detect(sentences, embeddings)

        # Collect all results
        results = {
            "topic_drift": topic_result,
            "contradiction": contradiction_result,
            "narrative": narrative_result,
            "temporal": temporal_result,
            "semantic": semantic_result
        }

        # Find primary category (highest score)
        scores = {cat: result["score"] for cat, result in results.items()}
        primary_category = max(scores, key=scores.get)
        primary_score = scores[primary_category]

        # If no significant failure, mark as "other"
        if primary_score < 0.1:
            primary_category = "other"
            primary_score = 0.0

        # Get subtype (handle "other" category)
        if primary_category == "other":
            subtype = "none"
        else:
            subtype = results[primary_category].get("type", "unknown")

        return {
            "primary_category": primary_category,
            "primary_score": float(primary_score),
            "subtype": subtype,
            "all_scores": scores,
            "details": results,
            "prediction": prediction,
            "true_label": true_label,
            "probability": probability,
            "is_correct": prediction == true_label
        }

    def analyze_failure_batch(
        self,
        failures: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyze a batch of failures.

        Parameters
        ----------
        failures : list of dict
            List of failure classifications from classify_failure.

        Returns
        -------
        dict with aggregated statistics
        """
        if not failures:
            return {"error": "No failures to analyze"}

        # Count by category
        category_counts = Counter(f["primary_category"] for f in failures)
        total_failures = len(failures)

        # Compute statistics by category
        category_stats = {}
        for category in self.CATEGORIES.keys():
            cat_failures = [f for f in failures if f["primary_category"] == category]
            if cat_failures:
                scores = [f["primary_score"] for f in cat_failures]
                probabilities = [f["probability"] for f in cat_failures]
                subtypes = Counter(f["subtype"] for f in cat_failures)

                category_stats[category] = {
                    "count": len(cat_failures),
                    "percentage": len(cat_failures) / total_failures * 100,
                    "mean_score": float(np.mean(scores)),
                    "mean_probability": float(np.mean(probabilities)),
                    "subtypes": dict(subtypes)
                }

        # Find dominant category
        dominant_category = max(category_counts, key=category_counts.get)

        return {
            "total_failures": total_failures,
            "category_counts": dict(category_counts),
            "category_stats": category_stats,
            "dominant_category": dominant_category,
            "dominant_percentage": category_counts[dominant_category] / total_failures * 100
        }

    def generate_taxonomy_report(self, analysis: Dict[str, Any]) -> str:
        """
        Generate categorized failure report.

        Parameters
        ----------
        analysis : dict
            Results from analyze_failure_batch.

        Returns
        -------
        str with formatted report
        """
        lines = []
        lines.append("=" * 60)
        lines.append("ERROR TAXONOMY REPORT")
        lines.append("Day 38: Advanced Failure Analysis")
        lines.append("=" * 60)
        lines.append("")

        if "error" in analysis:
            lines.append(f"Error: {analysis['error']}")
            return "\n".join(lines)

        # Summary table
        lines.append("SUMMARY")
        lines.append("-" * 60)
        lines.append(f"Total failures analyzed: {analysis['total_failures']}")
        lines.append(f"Dominant category: {analysis['dominant_category']} ({analysis['dominant_percentage']:.1f}%)")
        lines.append("")

        lines.append("| Category | Count | Percentage | Mean Score | Mean Prob |")
        lines.append("|----------|-------|------------|------------|-----------|")

        for category, stats in analysis.get("category_stats", {}).items():
            lines.append(
                f"| {category} | {stats['count']} | {stats['percentage']:.1f}% | "
                f"{stats['mean_score']:.3f} | {stats['mean_probability']:.3f} |"
            )
        lines.append("")

        # Detailed breakdown by category
        lines.append("=" * 60)
        lines.append("DETAILED BREAKDOWN")
        lines.append("=" * 60)

        for category, stats in analysis.get("category_stats", {}).items():
            lines.append("")
            lines.append(f"## {category.upper()} ({stats['count']} failures)")
            lines.append(f"Description: {self.CATEGORIES.get(category, {}).get('description', 'N/A')}")
            lines.append("")

            # Subtypes
            lines.append("Subtypes:")
            for subtype, count in stats.get("subtypes", {}).items():
                lines.append(f"  - {subtype}: {count}")

        lines.append("")
        lines.append("=" * 60)
        lines.append("END OF REPORT")
        lines.append("=" * 60)

        return "\n".join(lines)

    def generate_markdown_report(
        self,
        analysis: Dict[str, Any],
        dataset_name: str = "unknown"
    ) -> str:
        """
        Generate markdown formatted report.

        Parameters
        ----------
        analysis : dict
            Results from analyze_failure_batch.
        dataset_name : str
            Name of dataset.

        Returns
        -------
        str with markdown formatted report
        """
        lines = []
        lines.append("# Error Taxonomy Report")
        lines.append("")
        lines.append(f"**Dataset:** {dataset_name}")
        lines.append(f"**Total Failures:** {analysis.get('total_failures', 0)}")
        lines.append(f"**Dominant Category:** {analysis.get('dominant_category', 'N/A')} "
                     f"({analysis.get('dominant_percentage', 0):.1f}%)")
        lines.append("")
        lines.append("---")
        lines.append("")

        # Summary table
        lines.append("## Summary")
        lines.append("")
        lines.append("| Category | Count | Percentage | Mean Score | Mean Probability |")
        lines.append("|----------|-------|------------|------------|------------------|")

        for category, stats in analysis.get("category_stats", {}).items():
            lines.append(
                f"| {category} | {stats['count']} | {stats['percentage']:.1f}% | "
                f"{stats['mean_score']:.3f} | {stats['mean_probability']:.3f} |"
            )
        lines.append("")

        # Detailed sections
        lines.append("---")
        lines.append("")
        lines.append("## Detailed Analysis")
        lines.append("")

        for category, stats in analysis.get("category_stats", {}).items():
            lines.append(f"### {category.replace('_', ' ').title()}")
            lines.append("")
            lines.append(f"**Description:** {self.CATEGORIES.get(category, {}).get('description', 'N/A')}")
            lines.append(f"**Count:** {stats['count']} ({stats['percentage']:.1f}%)")
            lines.append(f"**Mean Score:** {stats['mean_score']:.3f}")
            lines.append("")

            lines.append("**Subtypes:**")
            for subtype, count in stats.get("subtypes", {}).items():
                lines.append(f"- {subtype}: {count}")
            lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("*Report generated by ErrorTaxonomy*")

        return "\n".join(lines)
