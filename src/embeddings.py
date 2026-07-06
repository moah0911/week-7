import logging
from typing import List

import numpy as np

from src.embedding_cache import encode_sentences_cached

logger = logging.getLogger(__name__)

_model_registry = {}


def _raw_encode(model, sentences: List[str], batch_size: int = 32) -> np.ndarray:
    return model.encode(sentences, batch_size=batch_size, show_progress_bar=False)


def get_sentence_transformer(model_name: str = "all-MiniLM-L6-v2"):
    if model_name in _model_registry:
        return _model_registry[model_name]

    logger.info(f"Loading sentence transformer model: {model_name}")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    _model_registry[model_name] = model
    return model


def get_bge_m3():
    if "BAAI/bge-m3" in _model_registry:
        return _model_registry["BAAI/bge-m3"]
    try:
        model = get_sentence_transformer("BAAI/bge-m3")
        _model_registry["BAAI/bge-m3"] = model
        return model
    except Exception as e:
        logger.warning(f"Failed to load BGE-M3 model: {e}")
        return None


def _get_model_name(model) -> str:
    model_name = getattr(model, "model_name_or_path", None)
    if model_name:
        return str(model_name)

    card = getattr(model, "model_card_data", None)
    if card is not None:
        model_id = getattr(card, "model_id", None)
        if model_id:
            return str(model_id)

    try:
        first_module = model._first_module()
        if first_module is not None and hasattr(first_module, "auto_model"):
            auto_model = first_module.auto_model
            if hasattr(auto_model, "config") and hasattr(auto_model.config, "name_or_path"):
                return str(auto_model.config.name_or_path)
    except Exception:
        pass

    return f"{model.__class__.__name__}_{id(model)}"


def encode_sentences(model, sentences: List[str], batch_size: int = 32, use_cache: bool = True) -> np.ndarray:
    if not use_cache:
        return _raw_encode(model, sentences, batch_size)

    model_name = _get_model_name(model)

    return encode_sentences_cached(
        model,
        sentences,
        model_name=model_name,
        encode_fn=lambda m, s: _raw_encode(m, s, batch_size=batch_size),
        batch_size=batch_size,
    )
