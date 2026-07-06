"""
Global Coherence Baseline

Scores paragraph coherence using paragraph-wide (global) signals:
1. All-pairwise mean similarity — captures long-range semantic consistency.
2. Centroid coherence — mean cosine between each sentence and the paragraph centroid.
3. First-last similarity — cosine between first and last sentence (topic closure).
4. Topic progression — smoothness of adjacent similarities (lower variance = smoother flow).

All scores are normalized to [0, 1].
"""

import logging
from typing import List, Callable

import numpy as np

from src.utils import cosine_similarity

logger = logging.getLogger(__name__)


def _mean_all_pairwise_similarity(embeddings: np.ndarray) -> float:
    """Mean cosine similarity over all unordered sentence pairs."""
    n = len(embeddings)
    if n < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += cosine_similarity(embeddings[i], embeddings[j])
            count += 1
    return total / count if count > 0 else 0.0


def _centroid_coherence(embeddings: np.ndarray) -> float:
    """Mean cosine between each sentence and the paragraph centroid vector."""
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
        sims.append(float(np.dot(e, centroid) / (np.linalg.norm(e) * np.linalg.norm(centroid) + 1e-10)))
    return float(np.mean(sims)) if sims else 0.0


def _first_last_similarity(embeddings: np.ndarray) -> float:
    """Cosine similarity between first and last sentence."""
    if len(embeddings) < 2:
        return 0.0
    return cosine_similarity(embeddings[0], embeddings[-1])


def _topic_progression_smoothness(embeddings: np.ndarray) -> float:
    """
    Measure how smoothly topic evolves.
    Computes adjacent cosine similarities and returns 1 - normalized variance.
    High smoothness = low variance in adjacency = more coherent flow.
    """
    n = len(embeddings)
    if n < 2:
        return 0.0
    adj_sims = []
    for i in range(n - 1):
        adj_sims.append(cosine_similarity(embeddings[i], embeddings[i + 1]))
    mean_sim = float(np.mean(adj_sims))
    variance = float(np.var(adj_sims))
    smoothness = 1.0 - variance
    blended = 0.7 * smoothness + 0.3 * mean_sim
    return float(np.clip(blended, 0.0, 1.0))


def score_paragraph(
    sentences: List[str],
    get_embeddings_fn: Callable[[List[str]], np.ndarray],
    weights: dict = None,
) -> float:
    """
    Compute global coherence score for a paragraph.

    Args:
        sentences: ordered list of sentences
        get_embeddings_fn: encoder function
        weights: optional dict with keys {all_pairwise, centroid, first_last, progression}

    Returns:
        Coherence score in [0, 1].
    """
    if len(sentences) < 2:
        return 0.0
    try:
        embeddings = get_embeddings_fn(sentences)
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return 0.0
    if embeddings is None or len(embeddings) < 2:
        return 0.0

    if weights is None:
        weights = {
            "all_pairwise": 0.3,
            "centroid": 0.3,
            "first_last": 0.2,
            "progression": 0.2,
        }

    total = sum(
        weights[k] * fn(embeddings)
        for k, fn in [
            ("all_pairwise", _mean_all_pairwise_similarity),
            ("centroid", _centroid_coherence),
            ("first_last", _first_last_similarity),
            ("progression", _topic_progression_smoothness),
        ]
        if k in weights
    )
    return float(np.clip(total, 0.0, 1.0))


def score_dataset(
    examples_sentences: List[List[str]],
    get_embeddings_fn: Callable[[List[str]], np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    """
    Score an entire dataset using global coherence.
    """
    scores = []
    for i in range(0, len(examples_sentences), batch_size):
        batch = examples_sentences[i : i + batch_size]
        for sentences in batch:
            score = score_paragraph(sentences, get_embeddings_fn)
            scores.append(score)
    return np.array(scores)


def classify_coherence(
    scores: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Classify coherence scores into binary labels."""
    return (scores >= threshold).astype(int)
