import logging
from typing import List, Set, Optional

import numpy as np

logger = logging.getLogger(__name__)

_nlp = None


def load_spacy_model(model_name: str = "en_core_web_sm") -> None:
    global _nlp
    try:
        import spacy
        _nlp = spacy.load(model_name)
        logger.info(f"Loaded spaCy model: {model_name}")
    except OSError:
        logger.warning(
            f"spaCy model '{model_name}' not found. "
            f"Run: python -m spacy download {model_name}"
        )
        raise


def get_nlp():
    if _nlp is None:
        load_spacy_model()
    return _nlp


def extract_entities_from_doc(doc) -> Set[str]:
    return {ent.text.lower().strip() for ent in doc.ents}


def extract_noun_phrases_from_doc(doc) -> Set[str]:
    return {
        chunk.text.lower().strip()
        for chunk in doc.noun_chunks
        if len(chunk.text.strip().split()) >= 1
    }


def extract_all_mentions_from_doc(doc) -> Set[str]:
    return extract_entities_from_doc(doc) | extract_noun_phrases_from_doc(doc)


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def _process_all_sentences(
    all_sentences: List[str],
    batch_size: int = 128,
) -> List:
    nlp = get_nlp()
    return list(nlp.pipe(all_sentences, batch_size=batch_size))


def entity_overlap_score(
    sentences: List[str],
    docs: Optional[List] = None,
) -> float:
    if len(sentences) < 2:
        return 0.0

    if docs is None:
        docs = _process_all_sentences(sentences)

    entity_sets = [extract_all_mentions_from_doc(d) for d in docs]

    similarities = []
    for i in range(len(entity_sets) - 1):
        similarities.append(jaccard_similarity(entity_sets[i], entity_sets[i + 1]))

    mean_sim = float(np.mean(similarities))

    if mean_sim == 0.0:
        all_empty = all(len(s) == 0 for s in entity_sets)
        if all_empty:
            token_sets = []
            for d in docs:
                tokens = {
                    t.lemma_.lower()
                    for t in d
                    if not t.is_stop and not t.is_punct and not t.is_space and len(t.text) > 2
                }
                token_sets.append(tokens)
            token_sims = []
            for i in range(len(token_sets) - 1):
                token_sims.append(jaccard_similarity(token_sets[i], token_sets[i + 1]))
            return float(np.mean(token_sims)) if token_sims else 0.0
        else:
            token_sets = []
            for d in docs:
                tokens = {
                    t.lemma_.lower()
                    for t in d
                    if not t.is_stop and not t.is_punct and not t.is_space and len(t.text) > 2
                }
                token_sets.append(tokens)
            token_sims = []
            for i in range(len(token_sets) - 1):
                token_sims.append(jaccard_similarity(token_sets[i], token_sets[i + 1]))
            lexical_sim = float(np.mean(token_sims)) if token_sims else 0.0
            return lexical_sim * 0.5

    return mean_sim


def score_paragraph(
    sentences: List[str],
    docs: Optional[List] = None,
) -> float:
    return entity_overlap_score(sentences, docs)


def score_dataset(
    examples_sentences: List[List[str]],
    batch_size: int = 128,
) -> np.ndarray:
    flat_sentences = []
    sentence_indices = []

    for i, sentences in enumerate(examples_sentences):
        for s in sentences:
            flat_sentences.append(s)
            sentence_indices.append(i)

    logger.info(f"Processing {len(flat_sentences)} sentences through spaCy...")
    docs = _process_all_sentences(flat_sentences, batch_size=batch_size)

    doc_offset = 0
    scores = []

    for i, sentences in enumerate(examples_sentences):
        n = len(sentences)
        paragraph_docs = docs[doc_offset : doc_offset + n]
        doc_offset += n

        score = score_paragraph(sentences, paragraph_docs)
        scores.append(score)
        logger.debug(f"Example {len(scores)}: score={score:.4f}")

    return np.array(scores)
