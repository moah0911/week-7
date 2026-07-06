import os
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CoherenceExample:
    sentences: List[str]
    label: int
    task: str
    split: str
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.sentences:
            raise ValueError("sentences list cannot be empty")
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label}")


class DatasetLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir

    def load(
        self,
        dataset_name: str,
        split: str = "test",
        task: Optional[str] = None,
    ) -> List[CoherenceExample]:
        logger.info(f"Loading {dataset_name} ({split}, task={task})")

        if dataset_name == "rocstories":
            examples = self._load_rocstories(split)
        elif dataset_name == "discoeval":
            examples = self._load_discoeval(split, task)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        logger.info(f"Loaded {len(examples)} examples")
        return examples

    def get_splits(
        self,
        dataset_name: str,
        task: Optional[str] = None,
    ) -> Tuple[List[CoherenceExample], List[CoherenceExample], List[CoherenceExample]]:
        train = self.load(dataset_name, split="train", task=task)
        validation = self.load(dataset_name, split="validation", task=task)
        test = self.load(dataset_name, split="test", task=task)
        return train, validation, test

    def format_paragraphs(self, examples: List[CoherenceExample]) -> List[str]:
        return [" ".join(ex.sentences) for ex in examples]

    def extract_sentences(self, examples: List[CoherenceExample]) -> List[List[str]]:
        return [ex.sentences for ex in examples]

    def get_labels(self, examples: List[CoherenceExample]) -> np.ndarray:
        return np.array([ex.label for ex in examples])

    def get_statistics(self, examples: List[CoherenceExample]) -> Dict:
        if not examples:
            return {}

        sentence_counts = [len(ex.sentences) for ex in examples]
        sentence_lengths = [len(s.split()) for ex in examples for s in ex.sentences]
        labels = self.get_labels(examples)

        return {
            "num_examples": len(examples),
            "num_coherent": int(labels.sum()),
            "num_incoherent": int((1 - labels).sum()),
            "coherence_ratio": float(labels.mean()),
            "sentences_per_example_mean": float(np.mean(sentence_counts)),
            "sentences_per_example_std": float(np.std(sentence_counts)),
            "words_per_sentence_mean": float(np.mean(sentence_lengths)),
            "words_per_sentence_std": float(np.std(sentence_lengths)),
            "tasks": list(set(ex.task for ex in examples)),
        }

    def download_rocstories(self) -> bool:
        import json

        try:
            from datasets import load_dataset as hf_load_dataset

            dataset = hf_load_dataset("igormorgado/ROCStories2018")

            local_dir = os.path.join(self.data_dir, "rocstories")
            os.makedirs(local_dir, exist_ok=True)

            hf_to_local_split = {
                "train": "train.json",
                "validation": "validation.json",
                "test": "test.json",
            }

            for split_name, split_data in dataset.items():
                local_filename = hf_to_local_split.get(split_name)
                if not local_filename:
                    logger.warning(f"  Skipping unknown split: {split_name}")
                    continue

                local_path = os.path.join(local_dir, local_filename)
                if os.path.exists(local_path):
                    logger.info(f"  Already exists: {local_path}")
                    continue

                logger.info(f"  {split_name}: {len(split_data)} examples")

                with open(local_path, "w", encoding="utf-8") as f:
                    for item in split_data:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

                logger.info(f"  Saved to {local_path}")

            logger.info("ROCStories downloaded successfully")
            return True

        except ImportError:
            logger.error("datasets library not installed. Run: pip install datasets")
            return False
        except Exception as e:
            logger.error(f"Failed to download ROCStories: {e}")
            return False

    def download_discoeval(self) -> bool:
        import requests

        base_url = "https://raw.githubusercontent.com/ZeweiChu/DiscoEval/master"

        tasks = {
            "DC": ["wiki", "chat"],
            "BSO": ["rocstory", "wiki", "arxiv"],
        }

        split_files = {
            "train": "train.txt",
            "validation": "valid.txt",
            "test": "test.txt",
        }

        total_downloaded = 0
        all_ok = True

        for task_dir, domains in tasks.items():
            for domain in domains:
                for split_name, filename in split_files.items():
                    url = f"{base_url}/data/{task_dir}/{domain}/{filename}"
                    local_dir = os.path.join(self.data_dir, "discoeval", task_dir, domain)
                    os.makedirs(local_dir, exist_ok=True)
                    local_path = os.path.join(local_dir, filename)

                    if os.path.exists(local_path):
                        logger.info(f"  Already exists: {local_path}")
                        continue

                    try:
                        logger.info(f"  Downloading {task_dir}/{domain}/{filename}...")
                        r = requests.get(url, timeout=30)
                        r.raise_for_status()
                        with open(local_path, "w", encoding="utf-8") as f:
                            f.write(r.text)
                        total_downloaded += 1
                    except Exception as e:
                        logger.error(f"  Failed to download {url}: {e}")
                        all_ok = False

        logger.info(f"DiscoEval download complete: {total_downloaded} new files")
        return all_ok

    def _load_rocstories(self, split: str) -> List[CoherenceExample]:
        return self._load_rocstories_local(split)

    def _load_rocstories_local(self, split: str) -> List[CoherenceExample]:
        import json

        local_split_map = {"train": "train.json", "validation": "validation.json", "test": "test.json"}
        local_filename = local_split_map.get(split)
        if not local_filename:
            raise ValueError(f"Unknown split for ROCStories: {split}")

        filepath = os.path.join(self.data_dir, "rocstories", local_filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Local ROCStories file not found: {filepath}")

        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping malformed line {line_num} in {filepath}: {e}")
                    continue

                sentences_1_4 = [
                    item.get("sentence1", "").strip(),
                    item.get("sentence2", "").strip(),
                    item.get("sentence3", "").strip(),
                    item.get("sentence4", "").strip(),
                ]
                sentences_1_4 = [s for s in sentences_1_4 if s]

                if len(sentences_1_4) < 4:
                    continue

                correct_ending = item.get("sentence5", "").strip()
                wrong_ending = item.get("sentenceE", "").strip()

                if split in ("validation", "test") and correct_ending and wrong_ending:
                    coherent = sentences_1_4 + [correct_ending]
                    incoherent = sentences_1_4 + [wrong_ending]

                    examples.append(CoherenceExample(
                        sentences=coherent, label=1,
                        task="rocstories_cloze", split=split,
                        metadata={"source": "rocstories_local"},
                    ))
                    examples.append(CoherenceExample(
                        sentences=incoherent, label=0,
                        task="rocstories_cloze", split=split,
                        metadata={"source": "rocstories_local"},
                    ))
                elif split == "train" and correct_ending:
                    full_story = sentences_1_4 + [correct_ending]
                    examples.append(CoherenceExample(
                        sentences=full_story, label=1,
                        task="rocstories_full", split=split,
                        metadata={"source": "rocstories_local"},
                    ))

        logger.info(f"ROCStories local ({split}): loaded {len(examples)} examples from {filepath}")
        return examples

    def _load_discoeval(
        self, split: str, task: Optional[str] = None
    ) -> List[CoherenceExample]:
        try:
            return self._load_discoeval_local(split, task)
        except FileNotFoundError:
            logger.info("Local files not found, downloading from GitHub...")
            self._download_discoeval(task)
            return self._load_discoeval_local(split, task)

    def _download_discoeval(self, task: Optional[str] = None) -> None:
        import requests

        task = task or "DCwiki"
        task_dir, domain = self._discoeval_task_to_path(task)

        base_url = "https://raw.githubusercontent.com/ZeweiChu/DiscoEval/master"
        split_files = {
            "train": "train.txt",
            "validation": "valid.txt",
            "test": "test.txt",
        }

        for split_name, filename in split_files.items():
            url = f"{base_url}/data/{task_dir}/{domain}/{filename}"
            local_dir = os.path.join(self.data_dir, "discoeval", task_dir, domain)
            os.makedirs(local_dir, exist_ok=True)
            local_path = os.path.join(local_dir, filename)

            if os.path.exists(local_path):
                continue

            logger.info(f"Downloading {url}")
            r = requests.get(url)
            r.raise_for_status()
            with open(local_path, "w", encoding="utf-8") as f:
                f.write(r.text)

    def _load_discoeval_local(
        self, split: str, task: Optional[str] = None
    ) -> List[CoherenceExample]:
        task = task or "DCwiki"
        task_dir, domain = self._discoeval_task_to_path(task)

        split_files = {
            "train": "train.txt",
            "validation": "valid.txt",
            "test": "test.txt",
        }
        filename = split_files.get(split, "test.txt")
        filepath = os.path.join(self.data_dir, "discoeval", task_dir, domain, filename)

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"DiscoEval file not found: {filepath}"
            )

        examples = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split("\t")

                if task.startswith("DC"):
                    ex = self._parse_discoeval_dc(parts, task, split)
                elif task.startswith("BSO"):
                    ex = self._parse_discoeval_bso(parts, task, split)
                else:
                    continue

                if ex:
                    if isinstance(ex, list):
                        examples.extend(ex)
                    else:
                        examples.append(ex)

        logger.info(f"DiscoEval local ({task}/{split}): loaded {len(examples)} examples")
        return examples

    def _parse_discoeval_dc(
        self, parts: List[str], task: str, split: str
    ) -> Optional[CoherenceExample]:
        if len(parts) < 7:
            return None

        label = int(parts[0])
        if label not in (0, 1):
            return None

        sentences = [s.strip() for s in parts[1:] if s.strip()]
        if len(sentences) < 2:
            return None

        return CoherenceExample(
            sentences=sentences,
            label=label,
            task=task,
            split=split,
            metadata={"source": "discoeval_github"},
        )

    def _parse_discoeval_bso(
        self, parts: List[str], task: str, split: str
    ) -> Optional[List[CoherenceExample]]:
        if len(parts) < 2:
            return None

        s1 = parts[0].strip()
        s2 = parts[1].strip()
        if not s1 or not s2:
            return None

        return [
            CoherenceExample(
                sentences=[s1, s2],
                label=1,
                task=task,
                split=split,
                metadata={"source": "discoeval_github"},
            ),
            CoherenceExample(
                sentences=[s2, s1],
                label=0,
                task=task,
                split=split,
                metadata={"source": "discoeval_github"},
            ),
        ]

    @staticmethod
    def _discoeval_task_to_path(task: str) -> Tuple[str, str]:
        task_map = {
            "DCwiki": ("DC", "wiki"),
            "DCchat": ("DC", "chat"),
            "BSOrocstory": ("BSO", "rocstory"),
            "BSOwiki": ("BSO", "wiki"),
            "BSOarxiv": ("BSO", "arxiv"),
        }
        if task not in task_map:
            raise ValueError(f"Unknown DiscoEval task: {task}")
        return task_map[task]
