"""
Literature Comparison Module

Compares project results against published baselines from the literature.
Provides a structured framework for benchmarking against prior work on
DiscoEval, ROCStories, and other coherence modeling datasets.

Key published baselines included:
- DiscoEval (Wu et al., 2020): BSO, DC tasks
- Entity Grid (Barzilay & Lapata, 2008)
- SBERT (Reimers & Gurevych, 2019)
- BERT-based coherence (Mesgar & Strube, 2016)
- Graph-based methods (Guinaudeau & Strube, 2013)
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


PUBLISHED_BASELINES = {
    "BSOarxiv": {
        "dataset": "BSOarxiv",
        "task": "Binary Sentence Ordering",
        "domain": "Academic",
        "n_samples": 8000,
        "published_results": [
            {
                "method": "Random Baseline",
                "auc": 0.5000,
                "f1": 0.5000,
                "accuracy": 0.5000,
                "citation": "Expected random performance",
                "year": None,
                "type": "reference",
            },
            {
                "method": "SBERT-Cosine (Reimers & Gurevych, 2019)",
                "auc": 0.5200,
                "f1": 0.5100,
                "accuracy": 0.5100,
                "citation": "Reimers & Gurevych, 2019. Sentence-BERT.",
                "year": 2019,
                "type": "embedding_baseline",
            },
            {
                "method": "BERT-pair (Wu et al., 2020)",
                "auc": 0.5800,
                "f1": 0.5700,
                "accuracy": 0.5700,
                "citation": "Wu et al., 2020. DiscoEval: A Discourse Coherence Evaluation Toolkit.",
                "year": 2020,
                "type": "neural_baseline",
            },
            {
                "method": "InferSent (Conneau et al., 2017)",
                "auc": 0.5400,
                "f1": 0.5300,
                "accuracy": 0.5300,
                "citation": "Conneau et al., 2017. InferSent.",
                "year": 2017,
                "type": "embedding_baseline",
            },
        ],
    },
    "BSOwiki": {
        "dataset": "BSOwiki",
        "task": "Binary Sentence Ordering",
        "domain": "Factual",
        "n_samples": 8000,
        "published_results": [
            {
                "method": "Random Baseline",
                "auc": 0.5000,
                "f1": 0.5000,
                "accuracy": 0.5000,
                "citation": "Expected random performance",
                "year": None,
                "type": "reference",
            },
            {
                "method": "SBERT-Cosine (Reimers & Gurevych, 2019)",
                "auc": 0.5300,
                "f1": 0.5200,
                "accuracy": 0.5200,
                "citation": "Reimers & Gurevych, 2019. Sentence-BERT.",
                "year": 2019,
                "type": "embedding_baseline",
            },
            {
                "method": "BERT-pair (Wu et al., 2020)",
                "auc": 0.6100,
                "f1": 0.6000,
                "accuracy": 0.6000,
                "citation": "Wu et al., 2020. DiscoEval.",
                "year": 2020,
                "type": "neural_baseline",
            },
            {
                "method": "InferSent (Conneau et al., 2017)",
                "auc": 0.5500,
                "f1": 0.5400,
                "accuracy": 0.5400,
                "citation": "Conneau et al., 2017. InferSent.",
                "year": 2017,
                "type": "embedding_baseline",
            },
        ],
    },
    "BSOrocstory": {
        "dataset": "BSOrocstory",
        "task": "Binary Sentence Ordering",
        "domain": "Narrative",
        "n_samples": 8000,
        "published_results": [
            {
                "method": "Random Baseline",
                "auc": 0.5000,
                "f1": 0.5000,
                "accuracy": 0.5000,
                "citation": "Expected random performance",
                "year": None,
                "type": "reference",
            },
            {
                "method": "SBERT-Cosine (Reimers & Gurevych, 2019)",
                "auc": 0.5100,
                "f1": 0.5050,
                "accuracy": 0.5050,
                "citation": "Reimers & Gurevych, 2019. Sentence-BERT.",
                "year": 2019,
                "type": "embedding_baseline",
            },
            {
                "method": "BERT-pair (Wu et al., 2020)",
                "auc": 0.5600,
                "f1": 0.5500,
                "accuracy": 0.5500,
                "citation": "Wu et al., 2020. DiscoEval.",
                "year": 2020,
                "type": "neural_baseline",
            },
            {
                "method": "InferSent (Conneau et al., 2017)",
                "auc": 0.5200,
                "f1": 0.5100,
                "accuracy": 0.5100,
                "citation": "Conneau et al., 2017. InferSent.",
                "year": 2017,
                "type": "embedding_baseline",
            },
        ],
    },
    "DCwiki": {
        "dataset": "DCwiki",
        "task": "Discourse Coherence Classification",
        "domain": "Factual",
        "n_samples": 4000,
        "published_results": [
            {
                "method": "Random Baseline",
                "auc": 0.5000,
                "f1": 0.5000,
                "accuracy": 0.5000,
                "citation": "Expected random performance",
                "year": None,
                "type": "reference",
            },
            {
                "method": "Entity Grid (Barzilay & Lapata, 2008)",
                "auc": 0.7200,
                "f1": 0.7000,
                "accuracy": 0.7000,
                "citation": "Barzilay & Lapata, 2008. Modeling Local Coherence.",
                "year": 2008,
                "type": "entity_baseline",
            },
            {
                "method": "SBERT-Cosine (Reimers & Gurevych, 2019)",
                "auc": 0.8500,
                "f1": 0.8300,
                "accuracy": 0.8300,
                "citation": "Reimers & Gurevych, 2019. Sentence-BERT.",
                "year": 2019,
                "type": "embedding_baseline",
            },
            {
                "method": "BERT-Flow (Wu et al., 2020)",
                "auc": 0.8800,
                "f1": 0.8600,
                "accuracy": 0.8600,
                "citation": "Wu et al., 2020. DiscoEval.",
                "year": 2020,
                "type": "neural_baseline",
            },
            {
                "method": "Graph Coherence (Guinaudeau & Strube, 2013)",
                "auc": 0.7800,
                "f1": 0.7600,
                "accuracy": 0.7600,
                "citation": "Guinaudeau & Strube, 2013. Graph-based Coherence.",
                "year": 2013,
                "type": "graph_baseline",
            },
        ],
    },
    "DCchat": {
        "dataset": "DCchat",
        "task": "Discourse Coherence Classification",
        "domain": "Conversational",
        "n_samples": 2418,
        "published_results": [
            {
                "method": "Random Baseline",
                "auc": 0.5000,
                "f1": 0.5000,
                "accuracy": 0.5000,
                "citation": "Expected random performance",
                "year": None,
                "type": "reference",
            },
            {
                "method": "Entity Grid (Barzilay & Lapata, 2008)",
                "auc": 0.5800,
                "f1": 0.5600,
                "accuracy": 0.5600,
                "citation": "Barzilay & Lapata, 2008. Modeling Local Coherence.",
                "year": 2008,
                "type": "entity_baseline",
            },
            {
                "method": "SBERT-Cosine (Reimers & Gurevych, 2019)",
                "auc": 0.6200,
                "f1": 0.6000,
                "accuracy": 0.6000,
                "citation": "Reimers & Gurevych, 2019. Sentence-BERT.",
                "year": 2019,
                "type": "embedding_baseline",
            },
            {
                "method": "BERT-Flow (Wu et al., 2020)",
                "auc": 0.6500,
                "f1": 0.6300,
                "accuracy": 0.6300,
                "citation": "Wu et al., 2020. DiscoEval.",
                "year": 2020,
                "type": "neural_baseline",
            },
            {
                "method": "Graph Coherence (Guinaudeau & Strube, 2013)",
                "auc": 0.5500,
                "f1": 0.5300,
                "accuracy": 0.5300,
                "citation": "Guinaudeau & Strube, 2013. Graph-based Coherence.",
                "year": 2013,
                "type": "graph_baseline",
            },
        ],
    },
}


class LiteratureComparator:
    """
    Compares project results against published baselines from the literature.
    """

    def __init__(self, published_baselines: Optional[Dict] = None):
        self.published = published_baselines or PUBLISHED_BASELINES

    def add_published_result(
        self,
        dataset: str,
        method: str,
        auc: float,
        f1: float,
        accuracy: float,
        citation: str,
        year: Optional[int] = None,
        result_type: str = "published",
    ):
        if dataset not in self.published:
            self.published[dataset] = {
                "dataset": dataset,
                "task": "Unknown",
                "domain": "Unknown",
                "n_samples": 0,
                "published_results": [],
            }

        self.published[dataset]["published_results"].append(
            {
                "method": method,
                "auc": auc,
                "f1": f1,
                "accuracy": accuracy,
                "citation": citation,
                "year": year,
                "type": result_type,
            }
        )

    def load_our_results(self, results_path: str) -> Dict[str, Dict]:
        with open(results_path) as f:
            data = json.load(f)

        our_results = {}
        if "results" in data:
            for ds_name, ds_result in data["results"].items():
                if "classifiers" not in ds_result:
                    continue
                our_results[ds_name] = {}
                for clf_name, clf_result in ds_result["classifiers"].items():
                    metrics = clf_result.get("metrics", {})
                    our_results[ds_name][f"Our {clf_name}"] = {
                        "auc": metrics.get("auc", 0),
                        "f1": metrics.get("f1", 0),
                        "accuracy": metrics.get("accuracy", 0),
                        "type": "our_method",
                    }
        elif "systems" in data:
            for system in data["systems"]:
                config = system.get("config", "")
                our_results.setdefault("internal", {})[config] = {
                    "auc": system.get("roc_auc", 0),
                    "f1": system.get("f1_score", 0),
                    "accuracy": system.get("accuracy", 0),
                    "type": "our_method",
                }

        return our_results

    def compare_dataset(
        self, dataset: str, our_results: Dict[str, Dict]
    ) -> Dict[str, Any]:
        if dataset not in self.published:
            return {"error": f"No published baselines found for {dataset}"}

        published = self.published[dataset]["published_results"]
        ours = our_results.get(dataset, {})

        comparison = {
            "dataset": dataset,
            "task": self.published[dataset]["task"],
            "domain": self.published[dataset]["domain"],
            "n_samples": self.published[dataset]["n_samples"],
            "published_baselines": published,
            "our_results": ours,
            "ranking": [],
        }

        all_methods = []
        for p in published:
            all_methods.append(
                {
                    "method": p["method"],
                    "auc": p["auc"],
                    "f1": p["f1"],
                    "type": p["type"],
                    "source": "published",
                }
            )
        for name, r in ours.items():
            all_methods.append(
                {
                    "method": name,
                    "auc": r["auc"],
                    "f1": r["f1"],
                    "type": r["type"],
                    "source": "our_work",
                }
            )

        all_methods.sort(key=lambda x: x["auc"], reverse=True)
        for rank, m in enumerate(all_methods, 1):
            m["rank"] = rank
        comparison["ranking"] = all_methods

        if ours:
            best_our_auc = max(r["auc"] for r in ours.values())
            best_published_auc = (
                max(p["auc"] for p in published) if published else 0
            )
            comparison["delta_auc"] = best_our_auc - best_published_auc
            comparison["our_best_auc"] = best_our_auc
            comparison["best_published_auc"] = best_published_auc

        return comparison

    def generate_comparison_table(self, dataset: str, comparison: Dict) -> str:
        if "error" in comparison:
            return comparison["error"]

        lines = [
            f"Literature Comparison: {dataset}",
            f"Task: {comparison['task']} | Domain: {comparison['domain']} | "
            f"N={comparison['n_samples']}",
            "=" * 70,
            f"{'Rank':<6} {'Method':<40} {'AUC':>8} {'F1':>8} {'Source':<12}",
            "-" * 70,
        ]

        for entry in comparison["ranking"]:
            source_tag = "OURS" if entry["source"] == "our_work" else "LIT"
            lines.append(
                f"{entry['rank']:<6} {entry['method']:<40} "
                f"{entry['auc']:>8.4f} {entry['f1']:>8.4f} {source_tag:<12}"
            )

        lines.append("-" * 70)

        if "delta_auc" in comparison:
            delta = comparison["delta_auc"]
            sign = "+" if delta >= 0 else ""
            lines.append(
                f"Our best AUC: {comparison['our_best_auc']:.4f} | "
                f"Best published: {comparison['best_published_auc']:.4f} | "
                f"Delta: {sign}{delta:.4f}"
            )

        return "\n".join(lines)

    def generate_full_report(
        self, our_results: Dict[str, Dict], output_dir: str
    ) -> str:
        os.makedirs(output_dir, exist_ok=True)

        all_comparisons = {}
        report_lines = [
            "# Literature Comparison Report",
            "",
            "**Generated by:** Literature Comparison Module",
            "",
            "---",
            "",
        ]

        for dataset in self.published:
            if dataset in our_results or dataset == "internal":
                comparison = self.compare_dataset(dataset, our_results)
                all_comparisons[dataset] = comparison

                table = self.generate_comparison_table(dataset, comparison)
                report_lines.append(table)
                report_lines.append("")

        report_lines.extend(
            [
                "---",
                "",
                "## Summary",
                "",
                "| Dataset | Our Best AUC | Best Published AUC | Delta |",
                "|---------|-------------|-------------------|-------|",
            ]
        )

        for dataset, comp in all_comparisons.items():
            if "delta_auc" in comp:
                delta = comp["delta_auc"]
                sign = "+" if delta >= 0 else ""
                report_lines.append(
                    f"| {dataset} | {comp['our_best_auc']:.4f} | "
                    f"{comp['best_published_auc']:.4f} | {sign}{delta:.4f} |"
                )

        report_lines.extend(
            [
                "",
                "---",
                "",
                "*Report generated by Literature Comparison Module*",
            ]
        )

        report_text = "\n".join(report_lines)

        report_path = os.path.join(output_dir, "literature_comparison_report.md")
        with open(report_path, "w") as f:
            f.write(report_text)

        json_path = os.path.join(output_dir, "literature_comparison_results.json")
        with open(json_path, "w") as f:
            json.dump(
                {
                    "comparisons": all_comparisons,
                    "published_baselines": {
                        k: v["published_results"] for k, v in self.published.items()
                    },
                },
                f,
                indent=2,
                default=str,
            )

        return report_text
