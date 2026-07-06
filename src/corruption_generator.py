import logging
import random
from typing import List, Optional, Callable

import numpy as np

from src.dataset_loader import CoherenceExample

logger = logging.getLogger(__name__)


class CorruptionGenerator:
    def __init__(self, source_corpus: Optional[List[List[str]]] = None, seed: Optional[int] = None):
        self.source_corpus = source_corpus or []
        self._rng = random.Random(seed)

    def shuffle_sentences(self, paragraph: List[str], seed: Optional[int] = None) -> CoherenceExample:
        rng = random.Random(seed) if seed is not None else self._rng
        shuffled = list(paragraph)
        rng.shuffle(shuffled)
        if shuffled == paragraph:
            i, j = rng.sample(range(len(paragraph)), 2)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        return CoherenceExample(
            sentences=shuffled, label=0,
            task="corruption", split="test",
            metadata={"corruption_type": "shuffle", "original": paragraph},
        )

    def swap_adjacent(self, paragraph: List[str], position: Optional[int] = None) -> CoherenceExample:
        if len(paragraph) < 2:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={"corruption_type": "swap_adjacent", "original": paragraph},
            )
        pos = position if position is not None else self._rng.randint(0, len(paragraph) - 2)
        swapped = list(paragraph)
        swapped[pos], swapped[pos + 1] = swapped[pos + 1], swapped[pos]
        return CoherenceExample(
            sentences=swapped, label=0,
            task="corruption", split="test",
            metadata={"corruption_type": "swap_adjacent", "swap_position": pos, "original": paragraph},
        )

    def _insert_sentence(self, paragraph: List[str], corruption_type: str, sentence: Optional[str] = None, position: Optional[int] = None) -> CoherenceExample:
        if not self.source_corpus and sentence is None:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={"corruption_type": corruption_type, "error": "no_source", "original": paragraph},
            )
        if sentence is None:
            source_para = self._rng.choice(self.source_corpus)
            sentence = self._rng.choice(source_para) if source_para else paragraph[0]
        pos = position if position is not None else self._rng.randint(0, len(paragraph))
        modified = list(paragraph)
        modified.insert(pos, sentence)
        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={"corruption_type": corruption_type, "insert_position": pos, "original": paragraph},
        )

    def random_insertion(self, paragraph: List[str], sentence: Optional[str] = None, position: Optional[int] = None) -> CoherenceExample:
        return self._insert_sentence(paragraph, "random_insertion", sentence, position)

    def distractor_injection(self, paragraph: List[str], distractor: Optional[str] = None, position: Optional[int] = None) -> CoherenceExample:
        return self._insert_sentence(paragraph, "distractor_injection", distractor, position)

    @staticmethod
    def _default_contradiction(sentence: str) -> str:
        """Generate a simple contradictory variant of a sentence.

        Uses a small set of negation patterns. This is a lightweight heuristic;
        for stronger contradictions a full NLI model should be used.
        """
        lowered = sentence.lower()
        # Simple negation patterns
        if " is " in lowered or " was " in lowered or " are " in lowered or " were " in lowered:
            return "That is not what actually happened."
        if " did " in lowered or " has " in lowered or " have " in lowered:
            return "In fact, the opposite was true."
        if " can " in lowered or " could " in lowered or " will " in lowered:
            return "However, that turned out to be impossible."
        # Generic fallback
        return "However, the opposite occurred."

    def contradictory_insertion(self, paragraph: List[str], contradiction_fn: Optional[Callable[[str], str]] = None, position: Optional[int] = None) -> CoherenceExample:
        pos = position if position is not None else self._rng.randint(0, max(0, len(paragraph) - 1))
        target = paragraph[pos]
        if contradiction_fn is not None:
            contradiction = contradiction_fn(target)
        else:
            contradiction = self._default_contradiction(target)
        modified = list(paragraph)
        modified.insert(pos + 1, contradiction)
        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={"corruption_type": "contradictory_insertion", "insert_position": pos + 1, "original": paragraph},
        )

    def topic_drift(self, paragraph: List[str], position: Optional[int] = None) -> CoherenceExample:
        """Replace a middle sentence with one from a different topic (topic drift).

        Picks a sentence from the source corpus that is topically unrelated
        to the surrounding sentences, simulating gradual topic shift.
        """
        if len(paragraph) < 3 or not self.source_corpus:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={"corruption_type": "topic_drift", "error": "insufficient_data", "original": paragraph},
            )
        pos = position if position is not None else self._rng.randint(1, len(paragraph) - 2)
        source_para = self._rng.choice(self.source_corpus)
        drift_sentence = self._rng.choice(source_para)
        modified = list(paragraph)
        modified[pos] = drift_sentence
        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={"corruption_type": "topic_drift", "drift_position": pos, "original": paragraph},
        )

    def generate_all(self, paragraph: List[str]) -> List[CoherenceExample]:
        results = []
        if len(paragraph) >= 2:
            results.append(self.swap_adjacent(paragraph))
            results.append(self.shuffle_sentences(paragraph))
        if len(paragraph) >= 3:
            results.append(self.topic_drift(paragraph))
        results.append(self.random_insertion(paragraph))
        results.append(self.distractor_injection(paragraph))
        results.append(self.contradictory_insertion(paragraph))
        return results

    def subtle_topic_drift(
        self,
        paragraph: List[str],
        n_drift_steps: int = 1,
    ) -> CoherenceExample:
        """Apply graded topic drift by replacing `n_drift_steps` sentences.

        Produces a *graded* corruption: small n_drift_steps simulates subtle drift,
        larger values simulate progressively stronger incoherence. Differs from
        the existing topic_drift() (which always replaces one middle sentence)
        by allowing graded intensity and by allowing arbitrary positions.

        Parameters
        ----------
        paragraph : list of sentences
        n_drift_steps : number of sentences to replace with off-topic content

        Returns
        -------
        CoherenceExample with label=0 and metadata["corruption_type"]="subtle_topic_drift".
        """
        if len(paragraph) < 3 or not self.source_corpus:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={
                    "corruption_type": "subtle_topic_drift",
                    "n_drift_steps": n_drift_steps,
                    "error": "insufficient_data",
                    "original": paragraph,
                },
            )

        n_drift_steps = max(1, min(int(n_drift_steps), len(paragraph)))
        modified = list(paragraph)
        positions = self._rng.sample(range(len(paragraph)), n_drift_steps)
        for pos in positions:
            source_para = self._rng.choice(self.source_corpus)
            drift_sentence = self._rng.choice(source_para) if source_para else paragraph[0]
            modified[pos] = drift_sentence

        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={
                "corruption_type": "subtle_topic_drift",
                "n_drift_steps": n_drift_steps,
                "drift_positions": positions,
                "original": paragraph,
            },
        )

    def long_range_disruption(
        self,
        paragraph: List[str],
        perturbation_fraction: float = 0.25,
    ) -> CoherenceExample:
        """Perturb a *fraction* of sentences anywhere in the paragraph.

        Simulates long-range coherence failure: scattered, non-local disruptions
        rather than a single contiguous block. Higher fractions model stronger
        incoherence; lower fractions model subtle long-range drift.

        Parameters
        ----------
        paragraph : list of sentences
        perturbation_fraction : fraction of sentences to perturb (0, 1]

        Returns
        -------
        CoherenceExample with label=0 and metadata["corruption_type"]="long_range_disruption".
        """
        if len(paragraph) < 3 or not self.source_corpus:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={
                    "corruption_type": "long_range_disruption",
                    "perturbation_fraction": perturbation_fraction,
                    "error": "insufficient_data",
                    "original": paragraph,
                },
            )

        fraction = max(0.05, min(float(perturbation_fraction), 1.0))
        n_perturb = max(1, int(round(fraction * len(paragraph))))
        positions = self._rng.sample(range(len(paragraph)), n_perturb)
        modified = list(paragraph)
        for pos in positions:
            source_para = self._rng.choice(self.source_corpus)
            replacement = self._rng.choice(source_para) if source_para else paragraph[0]
            modified[pos] = replacement

        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={
                "corruption_type": "long_range_disruption",
                "perturbation_fraction": fraction,
                "n_perturb": n_perturb,
                "perturb_positions": positions,
                "original": paragraph,
            },
        )

    def discourse_disruption(
        self,
        paragraph: List[str],
        position: Optional[int] = None,
    ) -> CoherenceExample:
        """Inject a discourse-disrupting marker sentence.

        Inserts a sentence that breaks discourse flow (e.g. a tangential aside).
        Used to model discourse-level disruption distinct from local topic drift.

        Parameters
        ----------
        paragraph : list of sentences
        position : insertion position; default: random interior position

        Returns
        -------
        CoherenceExample with label=0 and metadata["corruption_type"]="discourse_disruption".
        """
        markers = [
            "Anyway, completely unrelated to that, let me mention something else.",
            "By the way, this has nothing to do with what I was just saying.",
            "Hold on, let me bring up a different subject entirely.",
            "Completely off topic, but I just remembered something else.",
        ]
        marker = self._rng.choice(markers)
        pos = position if position is not None else self._rng.randint(1, max(1, len(paragraph)))
        modified = list(paragraph)
        modified.insert(pos, marker)
        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={
                "corruption_type": "discourse_disruption",
                "insert_position": pos,
                "original": paragraph,
            },
        )

    def paraphrase_perturbation(
        self,
        paragraph: List[str],
        n_perturb: int = 1,
    ) -> CoherenceExample:
        """Lightweight paraphrase-style perturbation (sentence duplication/reordering).

        This is a structural perturbation that does not introduce off-topic content;
        it simulates paragraph-level reorganization. Used to test whether predictors
        rely on surface form vs underlying coherence.

        Parameters
        ----------
        paragraph : list of sentences
        n_perturb : number of sentences to duplicate

        Returns
        -------
        CoherenceExample with label=0 and metadata["corruption_type"]="paraphrase_perturbation".
        """
        if len(paragraph) < 2:
            return CoherenceExample(
                sentences=list(paragraph), label=0,
                task="corruption", split="test",
                metadata={
                    "corruption_type": "paraphrase_perturbation",
                    "n_perturb": n_perturb,
                    "error": "insufficient_data",
                    "original": paragraph,
                },
            )
        n_perturb = max(1, min(int(n_perturb), len(paragraph)))
        modified = list(paragraph)
        positions = self._rng.sample(range(len(paragraph)), n_perturb)
        for pos in positions:
            modified.insert(pos, paragraph[pos])
        return CoherenceExample(
            sentences=modified, label=0,
            task="corruption", split="test",
            metadata={
                "corruption_type": "paraphrase_perturbation",
                "n_perturb": n_perturb,
                "duplicate_positions": positions,
                "original": paragraph,
            },
        )
