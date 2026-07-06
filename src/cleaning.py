import re
import logging
from typing import List, Dict, Tuple, Optional
from collections import Counter

from src.dataset_loader import CoherenceExample

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.strip()
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2026", "...")

    if text and text[-1] not in ".!?;:," :
        if text[-1] in ('"', "'", ")", "]", "}"):
            text = text[:-1] + "." + text[-1]
        else:
            text = text + "."

    return text


def normalize_example(example: CoherenceExample) -> CoherenceExample:
    normalized_sentences = [normalize_text(s) for s in example.sentences]
    normalized_sentences = [s for s in normalized_sentences if s.strip()]

    if not normalized_sentences:
        raise ValueError("All sentences were empty after normalization")

    return CoherenceExample(
        sentences=normalized_sentences,
        label=example.label,
        task=example.task,
        split=example.split,
        metadata=example.metadata,
    )


def clean_dataset(
    examples: List[CoherenceExample],
    min_sentences: int = 2,
    max_sentences: int = 20,
    min_sentence_length: int = 3,
    max_sentence_length: int = 500,
    remove_duplicates: bool = True,
) -> Tuple[List[CoherenceExample], Dict]:
    report = {
        "input_count": len(examples),
        "removed_empty_sentences": 0,
        "removed_too_few_sentences": 0,
        "removed_too_many_sentences": 0,
        "removed_short_sentence": 0,
        "removed_long_sentence": 0,
        "removed_duplicates": 0,
        "removed_malformed": 0,
        "output_count": 0,
        "issues": [],
    }

    cleaned = []
    seen_signatures = set()

    for i, example in enumerate(examples):
        try:
            normalized = normalize_example(example)
        except (ValueError, AttributeError) as e:
            report["removed_malformed"] += 1
            report["issues"].append(f"Example {i}: malformed text - {e}")
            logger.debug(f"Removed example {i}: malformed text - {e}")
            continue

        sentences = normalized.sentences

        empty_count = sum(1 for s in sentences if not s.strip())
        if empty_count > 0:
            report["removed_empty_sentences"] += empty_count

        if len(sentences) < min_sentences:
            report["removed_too_few_sentences"] += 1
            report["issues"].append(
                f"Example {i}: too few sentences ({len(sentences)} < {min_sentences})"
            )
            continue

        if len(sentences) > max_sentences:
            report["removed_too_many_sentences"] += 1
            report["issues"].append(
                f"Example {i}: too many sentences ({len(sentences)} > {max_sentences})"
            )
            continue

        skip = False
        for s in sentences:
            word_count = len(s.split())
            if word_count < min_sentence_length:
                report["removed_short_sentence"] += 1
                skip = True
                break
            if word_count > max_sentence_length:
                report["removed_long_sentence"] += 1
                skip = True
                break

        if skip:
            continue

        if remove_duplicates:
            signature = "|||".join(sentences)
            if signature in seen_signatures:
                report["removed_duplicates"] += 1
                continue
            seen_signatures.add(signature)

        cleaned.append(normalized)

    report["output_count"] = len(cleaned)
    report["total_removed"] = report["input_count"] - report["output_count"]

    logger.info(
        f"Cleaning complete: {report['input_count']} -> {report['output_count']} "
        f"examples ({report['total_removed']} removed)"
    )

    return cleaned, report


def detect_duplicates(
    examples: List[CoherenceExample],
) -> List[Tuple[int, int]]:
    seen: Dict[str, int] = {}
    duplicates = []

    for i, example in enumerate(examples):
        signature = "|||".join(example.sentences)
        if signature in seen:
            duplicates.append((seen[signature], i))
        else:
            seen[signature] = i

    return duplicates


def generate_statistics(examples: List[CoherenceExample]) -> Dict:
    if not examples:
        return {"error": "No examples provided"}

    sentence_counts = [len(ex.sentences) for ex in examples]
    all_sentences = [s for ex in examples for s in ex.sentences]
    word_counts = [len(s.split()) for s in all_sentences]
    char_counts = [len(s) for s in all_sentences]
    labels = [ex.label for ex in examples]

    tasks = Counter(ex.task for ex in examples)
    splits = Counter(ex.split for ex in examples)

    return {
        "num_examples": len(examples),
        "num_coherent": sum(labels),
        "num_incoherent": len(labels) - sum(labels),
        "coherence_ratio": sum(labels) / len(labels),
        "sentences_per_example": {
            "mean": sum(sentence_counts) / len(sentence_counts),
            "min": min(sentence_counts),
            "max": max(sentence_counts),
        },
        "words_per_sentence": {
            "mean": sum(word_counts) / len(word_counts),
            "min": min(word_counts),
            "max": max(word_counts),
        },
        "chars_per_sentence": {
            "mean": sum(char_counts) / len(char_counts),
            "min": min(char_counts),
            "max": max(char_counts),
        },
        "tasks": dict(tasks),
        "splits": dict(splits),
    }


def generate_validation_report(
    examples: List[CoherenceExample],
    cleaning_report: Optional[Dict] = None,
) -> str:
    stats = generate_statistics(examples)

    lines = [
        "=" * 60,
        "DATASET VALIDATION REPORT",
        "=" * 60,
        "",
        f"Total examples: {stats['num_examples']}",
        f"Coherent: {stats['num_coherent']} ({stats['coherence_ratio']:.1%})",
        f"Incoherent: {stats['num_incoherent']}",
        "",
        "Sentence Structure:",
        f"  Sentences per example: {stats['sentences_per_example']['mean']:.1f} "
        f"(range: {stats['sentences_per_example']['min']}-{stats['sentences_per_example']['max']})",
        f"  Words per sentence: {stats['words_per_sentence']['mean']:.1f} "
        f"(range: {stats['words_per_sentence']['min']}-{stats['words_per_sentence']['max']})",
        "",
        "Tasks:",
    ]

    for task, count in stats["tasks"].items():
        lines.append(f"  {task}: {count}")

    lines.append("")
    lines.append("Splits:")
    for split, count in stats["splits"].items():
        lines.append(f"  {split}: {count}")

    if cleaning_report:
        lines.extend(
            [
                "",
                "Cleaning Summary:",
                f"  Input examples: {cleaning_report['input_count']}",
                f"  Output examples: {cleaning_report['output_count']}",
                f"  Total removed: {cleaning_report['total_removed']}",
                f"  Duplicates removed: {cleaning_report['removed_duplicates']}",
                f"  Malformed removed: {cleaning_report['removed_malformed']}",
                f"  Too few sentences: {cleaning_report['removed_too_few_sentences']}",
                f"  Too many sentences: {cleaning_report['removed_too_many_sentences']}",
            ]
        )

    lines.append("")
    lines.append("=" * 60)

    report = "\n".join(lines)
    logger.info("Validation report generated")
    return report
