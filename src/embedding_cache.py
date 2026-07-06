"""
Embedding Cache Module

Provides disk-backed caching for sentence embeddings using SQLite.
Keyed by (model_name, sentence_text_hash).

On CPU-only systems, this prevents re-computing expensive SBERT/BGE-M3
embeddings across multiple experiment runs.
"""

import hashlib
import json
import logging
import os
import sqlite3
import time
from typing import List, Callable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = os.path.join("data", ".embedding_cache.db")


def _get_db(cache_path: str = DEFAULT_CACHE_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    conn = sqlite3.connect(cache_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            model_name TEXT NOT NULL,
            sentence_hash TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            created_at REAL DEFAULT (strftime('%s','now')),
            PRIMARY KEY (model_name, sentence_hash)
        )
        """
    )
    conn.commit()
    return conn


def _hash_sentences(sentences: List[str]) -> List[str]:
    """Return SHA-256 hex digest for each sentence."""
    return [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in sentences]


def get_cached(
    model_name: str,
    sentences: List[str],
    cache_path: str = DEFAULT_CACHE_PATH,
) -> tuple:
    """
    Retrieve cached embeddings for sentences.

    Returns:
        (embeddings_array, hit_indices, miss_indices)
        embeddings_array is np.ndarray of shape (len(sentences), embed_dim)
        with zeros for missed sentences.
    """
    if not sentences:
        return np.array([]), [], []

    hashes = _hash_sentences(sentences)
    conn = _get_db(cache_path)
    cursor = conn.cursor()
    placeholders = ",".join(["?"] * len(hashes))
    cursor.execute(
        f"SELECT sentence_hash, embedding_json FROM embeddings WHERE model_name = ? AND sentence_hash IN ({placeholders})",
        [model_name] + hashes,
    )
    cached = {row[0]: row[1] for row in cursor.fetchall()}
    conn.close()

    embeddings = []
    hit_indices = []
    miss_indices = []

    for i, h in enumerate(hashes):
        if h in cached:
            embeddings.append(json.loads(cached[h]))
            hit_indices.append(i)
        else:
            embeddings.append(None)
            miss_indices.append(i)

    if miss_indices:
        dim = None
        for emb in embeddings:
            if emb is not None:
                dim = len(emb)
                break
        if dim is None:
            dim = 0
        for i in miss_indices:
            embeddings[i] = [0.0] * dim

    arr = np.array(embeddings, dtype=np.float32) if embeddings else np.array([])
    return arr, hit_indices, miss_indices


def set_cached(
    model_name: str,
    sentences: List[str],
    embeddings: np.ndarray,
    cache_path: str = DEFAULT_CACHE_PATH,
) -> None:
    """Store embeddings in cache."""
    if len(sentences) == 0 or embeddings.shape[0] == 0:
        return

    hashes = _hash_sentences(sentences)
    conn = _get_db(cache_path)
    cursor = conn.cursor()
    data = [
        (model_name, h, json.dumps(emb.tolist()))
        for h, emb in zip(hashes, embeddings)
    ]
    cursor.executemany(
        """
        INSERT OR REPLACE INTO embeddings (model_name, sentence_hash, embedding_json)
        VALUES (?, ?, ?)
        """,
        data,
    )
    conn.commit()
    conn.close()


def encode_sentences_cached(
    model,
    sentences: List[str],
    model_name: str,
    encode_fn: Callable,
    batch_size: int = 32,
    cache_path: str = DEFAULT_CACHE_PATH,
) -> np.ndarray:
    """
    Encode sentences with disk caching.

    Args:
        model: embedding model instance
        sentences: list of sentence strings
        model_name: identifier for the model (used as cache key)
        encode_fn: function(model, batch_sentences) -> np.ndarray
        batch_size: batch size for encode_fn on misses
        cache_path: path to SQLite cache file

    Returns:
        np.ndarray of shape (len(sentences), embed_dim)
    """
    if not sentences:
        return np.array([])

    t0 = time.time()
    cached_emb, hit_indices, miss_indices = get_cached(model_name, sentences, cache_path)
    t1 = time.time()

    if miss_indices:
        missed_sentences = [sentences[i] for i in miss_indices]
        logger.info(
            f"Embedding cache: {len(hit_indices)} hits, {len(miss_indices)} misses. "
            f"Encoding {len(missed_sentences)} sentences..."
        )
        t2 = time.time()
        fresh_embeddings = encode_fn(model, missed_sentences)
        t3 = time.time()
        set_cached(model_name, missed_sentences, fresh_embeddings, cache_path)
        logger.info(f"Encoding {len(missed_sentences)} sentences took {t3 - t2:.2f}s")

        # cached_emb may be shape (N, 0) when all prior entries were misses with unknown dim
        if cached_emb.size == 0 or (cached_emb.ndim == 2 and cached_emb.shape[1] == 0):
            dim = fresh_embeddings.shape[1]
            full_embeddings = np.zeros((len(sentences), dim), dtype=np.float32)
        else:
            full_embeddings = cached_emb.copy()
        for local_i, global_i in enumerate(miss_indices):
            full_embeddings[global_i] = fresh_embeddings[local_i]
    else:
        full_embeddings = cached_emb
        logger.info(
            f"Embedding cache: {len(hit_indices)} hits, 0 misses. "
            f"Lookup took {t1 - t0:.3f}s"
        )

    return full_embeddings
