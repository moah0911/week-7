import logging
from typing import List, Callable

import numpy as np

from src.utils import cosine_similarity, pairwise_cosine_similarities

logger = logging.getLogger(__name__)


def score_paragraph(
    sentences: List[str],
    get_embeddings_fn: Callable[[List[str]], np.ndarray],
) -> float:
    if len(sentences) < 2:
        return 0.0

    try:
        embeddings = get_embeddings_fn(sentences)
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return 0.0

    if embeddings is None or len(embeddings) < 2:
        return 0.0

    similarities = pairwise_cosine_similarities(embeddings)

    if not similarities:
        return 0.0

    return float(np.clip(np.mean(similarities), 0.0, 1.0))


def score_dataset(
    examples_sentences: List[List[str]],
    get_embeddings_fn: Callable[[List[str]], np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    scores = []

    for i in range(0, len(examples_sentences), batch_size):
        batch = examples_sentences[i : i + batch_size]
        for sentences in batch:
            score = score_paragraph(sentences, get_embeddings_fn)
            scores.append(score)
            logger.debug(f"Example {len(scores)}: score={score:.4f}")

    return np.array(scores)


def classify_coherence(
    scores: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    return (scores >= threshold).astype(int)
