"""
Feature Extractor for Cross-Dataset Evaluation

Extracts baseline features from raw sentences using existing baseline modules:
- SBERT cosine similarity (mean pairwise)
- Entity continuity (Jaccard overlap)
- Global coherence (all-pairs, centroid, first-last, topic progression)

These features can be computed for any dataset without pre-computed CSVs.
"""

import logging
from typing import List, Callable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CoherenceFeatureExtractor:
    """
    Extracts coherence features from raw sentences.

    Features extracted:
    1. sbert_cosine: Mean pairwise cosine similarity of SBERT embeddings
    2. entity_continuity: Jaccard similarity of entity/noun-phrase sets
    3. global_coherence: Weighted combination of all-pairs, centroid, first-last, progression
    4. all_pairs_similarity: Mean all-pairwise cosine similarity
    5. centroid_coherence: Mean cosine between sentences and paragraph centroid
    6. first_last_similarity: Cosine between first and last sentence
    7. topic_progression: Smoothness of topic evolution
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._nlp = None

    def _get_model(self):
        if self._model is None:
            from src.embeddings import get_sentence_transformer
            self._model = get_sentence_transformer(self.model_name)
        return self._model

    def _get_nlp(self):
        if self._nlp is None:
            from src.baselines.entity_continuity import get_nlp
            self._nlp = get_nlp()
        return self._nlp

    def _get_embeddings(self, sentences: List[str]) -> np.ndarray:
        model = self._get_model()
        from src.embeddings import encode_sentences
        return encode_sentences(model, sentences, batch_size=self.batch_size)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _mean_all_pairwise_similarity(self, embeddings: np.ndarray) -> float:
        n = len(embeddings)
        if n < 2:
            return 0.0
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total += self._cosine_similarity(embeddings[i], embeddings[j])
                count += 1
        return total / count if count > 0 else 0.0

    def _centroid_coherence(self, embeddings: np.ndarray) -> float:
        n = len(embeddings)
        if n < 2:
            return 0.0
        centroid = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0:
            return 0.0
        centroid = centroid / norm
        sims = []
        for e in embeddings:
            sims.append(float(np.dot(e, centroid) / (np.linalg.norm(e) * norm + 1e-10)))
        return float(np.mean(sims)) if sims else 0.0

    def _first_last_similarity(self, embeddings: np.ndarray) -> float:
        if len(embeddings) < 2:
            return 0.0
        return self._cosine_similarity(embeddings[0], embeddings[-1])

    def _topic_progression_smoothness(self, embeddings: np.ndarray) -> float:
        n = len(embeddings)
        if n < 2:
            return 0.0
        adj_sims = []
        for i in range(n - 1):
            adj_sims.append(self._cosine_similarity(embeddings[i], embeddings[i + 1]))
        mean_sim = float(np.mean(adj_sims))
        variance = float(np.var(adj_sims))
        smoothness = 1.0 - variance
        blended = 0.7 * smoothness + 0.3 * mean_sim
        return float(np.clip(blended, 0.0, 1.0))

    def _entity_continuity_score(self, sentences: List[str]) -> float:
        try:
            from src.baselines.entity_continuity import entity_overlap_score
            return entity_overlap_score(sentences)
        except Exception as e:
            logger.warning(f"Entity continuity extraction failed: {e}")
            return 0.0

    def extract_features_single(self, sentences: List[str]) -> np.ndarray:
        """
        Extract all features for a single example.

        Parameters
        ----------
        sentences : list of str
            Ordered sentences in the paragraph.

        Returns
        -------
        np.ndarray of shape (7,)
            [sbert_cosine, entity_continuity, global_coherence,
             all_pairs_similarity, centroid_coherence, first_last_similarity,
             topic_progression]
        """
        if len(sentences) < 2:
            return np.zeros(7)

        try:
            embeddings = self._get_embeddings(sentences)
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return np.zeros(7)

        if embeddings is None or len(embeddings) < 2:
            return np.zeros(7)

        all_pairs = self._mean_all_pairwise_similarity(embeddings)
        centroid = self._centroid_coherence(embeddings)
        first_last = self._first_last_similarity(embeddings)
        progression = self._topic_progression_smoothness(embeddings)

        sbert_cosine = float(np.clip(np.mean([
            self._cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]), 0.0, 1.0))

        entity_cont = self._entity_continuity_score(sentences)

        global_coherence = (
            0.3 * all_pairs +
            0.3 * centroid +
            0.2 * first_last +
            0.2 * progression
        )

        return np.array([
            sbert_cosine,
            entity_cont,
            global_coherence,
            all_pairs,
            centroid,
            first_last,
            progression,
        ], dtype=np.float64)

    def extract_features_batch(
        self,
        examples_sentences: List[List[str]],
        progress_interval: int = 100,
    ) -> np.ndarray:
        """
        Extract features for a batch of examples.

        Parameters
        ----------
        examples_sentences : list of list of str
            Each element is a list of sentences for one example.
        progress_interval : int
            Log progress every N examples.

        Returns
        -------
        np.ndarray of shape (n_examples, 7)
        """
        if not examples_sentences:
            return np.zeros((0, 7), dtype=np.float64)

        features = []
        n = len(examples_sentences)
        logger.info(f"Extracting features for {n} examples...")

        for i, sentences in enumerate(examples_sentences):
            feat = self.extract_features_single(sentences)
            features.append(feat)

            if (i + 1) % progress_interval == 0:
                logger.info(f"  Progress: {i + 1}/{n} ({100 * (i + 1) / n:.1f}%)")

        logger.info(f"Feature extraction complete: {len(features)} examples")
        return np.array(features, dtype=np.float64)

    @staticmethod
    def get_feature_names() -> List[str]:
        return [
            "sbert_cosine",
            "entity_continuity",
            "global_coherence",
            "all_pairs_similarity",
            "centroid_coherence",
            "first_last_similarity",
            "topic_progression",
        ]


def extract_features_from_dataset(
    examples: list,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Convenience function to extract features from a list of CoherenceExample objects.

    Parameters
    ----------
    examples : list of CoherenceExample
        Dataset examples with .sentences and .label attributes.
    model_name : str
        Sentence transformer model name.
    batch_size : int
        Batch size for embedding generation.

    Returns
    -------
    X : np.ndarray of shape (n_examples, n_features)
    y : np.ndarray of shape (n_examples,)
    feature_names : list of str
    """
    extractor = CoherenceFeatureExtractor(model_name=model_name, batch_size=batch_size)

    sentences_list = [ex.sentences for ex in examples]
    labels = np.array([ex.label for ex in examples], dtype=np.int64)
    feature_names = CoherenceFeatureExtractor.get_feature_names()

    X = extractor.extract_features_batch(sentences_list)

    return X, labels, feature_names
