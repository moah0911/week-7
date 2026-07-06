"""
Day 23 – Graph vs Classical Baseline Comparison

Full comparison including:
- Classification metrics (ROC-AUC, F1, Accuracy)
- Ranking metrics (MRR, NDCG, Top-1, Pairwise Accuracy)
- Score distribution plots
- Strengths/weaknesses analysis
- Statistical significance tests

Baselines:
- SBERT cosine
- BGE-M3 cosine
- Entity continuity
- Global coherence
- Graph coherence score (when available from Jayasri)
"""

import os
import sys
import json
import logging
import time
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset_loader import DatasetLoader, CoherenceExample
from src.cleaning import clean_dataset
from src.evaluation import (
    evaluate, format_results_table, save_results,
    evaluate_ranking, evaluate_pairwise_preference,
    evaluate_graph_scores, compare_graph_to_baseline,
)
from src.embeddings import get_sentence_transformer, get_bge_m3, encode_sentences
from src.statistical_analysis import (
    bootstrap_confidence_interval,
    paired_significance_test,
    effect_size_cohen_d,
    effect_size_interpretation,
    summary_statistics_table,
)
from src.baselines.sbert_cosine import score_dataset as cosine_score_dataset
from src.baselines.entity_continuity import score_dataset as entity_score_dataset
from src.baselines.bge_m3_cosine import score_dataset as bge_m3_score_dataset
from src.baselines.global_coherence import score_dataset as global_score_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "results/day23_comparison"
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MAX_EXAMPLES = 200
DISCOEVAL_TASKS = ["DCwiki", "DCchat", "BSOrocstory", "BSOwiki", "BSOarxiv"]


def _embedding_fn(model):
    def _fn(sentences):
        return encode_sentences(model, sentences, use_cache=True)
    return _fn


def load_graph_scores(path: str, n_examples: int) -> Optional[List[Dict]]:
    """Load graph coherence scores from JSON if available."""
    if not os.path.exists(path):
        logger.info(f"No graph scores at {path} — skipping graph baseline")
        return None
    with open(path) as f:
        graph_outputs = json.load(f)
    if len(graph_outputs) != n_examples:
        logger.warning(f"Graph count mismatch ({len(graph_outputs)} vs {n_examples})")
        return None

    # Diagnostic: verify schema and distribution
    required_keys = {"density", "centrality", "average_edge_weight", "coherence_score"}
    invalid = 0
    coherence_scores = []
    for entry in graph_outputs:
        if not required_keys.issubset(entry.keys()):
            invalid += 1
            continue
        for k in required_keys:
            if not isinstance(entry[k], (int, float)):
                invalid += 1
                break
        else:
            coherence_scores.append(entry["coherence_score"])

    logger.info(f"[Graph Diagnostics] {len(graph_outputs)} entries, {invalid} invalid")
    if coherence_scores:
        logger.info(
            f"[Graph Diagnostics] coherence_score: min={min(coherence_scores):.4f} "
            f"max={max(coherence_scores):.4f} mean={np.mean(coherence_scores):.4f} "
            f"std={np.std(coherence_scores):.4f}"
        )
    return graph_outputs


def quick_alignment_check(
    graph_outputs: List[Dict],
    test_examples: List[CoherenceExample],
) -> None:
    """Quick sanity check: compute graph ROC-AUC against test labels."""
    from sklearn.metrics import roc_auc_score
    scores = [g["coherence_score"] for g in graph_outputs
              if "coherence_score" in g]
    labels = [ex.label for ex in test_examples[:len(scores)]]
    if len(set(labels)) < 2:
        logger.warning("[Alignment Check] Only one class present, skipping AUC")
        return
    auc = roc_auc_score(labels, scores)
    logger.info(f"[Alignment Check] Graph ROC-AUC on {len(scores)} examples: {auc:.4f}")
    if auc < 0.45 or auc > 0.55:
        logger.info("[Alignment Check] AUC deviates from 0.5 — alignment likely correct")
    else:
        logger.warning(
            "[Alignment Check] AUC near 0.5 — alignment may be wrong. "
            "Verify that graph_scores.json was generated against the same "
            "rocstories test examples AFTER clean_dataset() was applied."
        )


def plot_score_distributions(
    all_results: Dict[str, Dict],
    output_dir: str,
) -> str:
    """Plot score distributions (coherent vs incoherent) for all baselines."""
    os.makedirs(output_dir, exist_ok=True)
    n_methods = len([k for k in all_results if "scores" in all_results[k]])
    if n_methods == 0:
        return ""

    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    colors = {"Coherent": "#2196F3", "Incoherent": "#FF5722"}
    idx = 0

    for name, result in all_results.items():
        if "scores" not in result or "labels" not in result:
            continue
        ax = axes[idx]
        scores = np.array(result["scores"])
        labels = np.array(result["labels"])
        coh = scores[labels == 1]
        incoh = scores[labels == 0]

        ax.hist(coh, bins=20, histtype='step', linewidth=2.0,
                color=colors["Coherent"], label="Coherent", density=True)
        ax.hist(incoh, bins=20, histtype='step', linewidth=2.0,
                color=colors["Incoherent"], label="Incoherent", density=True)
        ax.axvline(np.mean(coh), color=colors["Coherent"], linestyle="--", alpha=0.8, linewidth=1.5)
        ax.axvline(np.mean(incoh), color=colors["Incoherent"], linestyle="--", alpha=0.8, linewidth=1.5)
        ax.set_title(f"{name}\nCoherent: {np.mean(coh):.4f} | Incoherent: {np.mean(incoh):.4f}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        idx += 1

    plt.suptitle("Score Distributions: Coherent vs Incoherent", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "score_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Score distributions saved to {path}")
    return path


def plot_roc_curves(
    all_results: Dict[str, Dict],
    output_dir: str,
) -> str:
    """Plot ROC curves for all baselines on same figure."""
    os.makedirs(output_dir, exist_ok=True)
    from sklearn.metrics import roc_curve, roc_auc_score

    plt.figure(figsize=(8, 6))
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]
    color_idx = 0

    for name, result in all_results.items():
        if "scores" not in result or "labels" not in result:
            continue
        scores = np.array(result["scores"])
        labels = np.array(result["labels"])
        if len(np.unique(labels)) < 2:
            continue

        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        plt.plot(fpr, tpr, color=colors[color_idx % len(colors)], lw=2,
                 label=f"{name} (AUC = {auc:.3f})")
        color_idx += 1

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve Comparison — All Baselines", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curves saved to {path}")
    return path


def run_ranking_experiments(
    baselines: Dict[str, callable],
    dc_examples: List[CoherenceExample],
    bso_examples: List[CoherenceExample],
) -> Dict[str, Dict]:
    """Run ranking and pairwise evaluation on DC and BSO tasks."""
    ranking_results = {}
    pairwise_results = {}

    # Ranking on DC tasks (multi-sentence ordering)
    if dc_examples:
        logger.info("\n--- Ranking Evaluation (DC tasks) ---")
        for name, scoring_fn in baselines.items():
            logger.info(f"  [{name}] ranking on {len(dc_examples)} DC examples...")
            try:
                result = evaluate_ranking(scoring_fn, dc_examples, num_variants=5)
                if "error" not in result:
                    result["baseline"] = name
                    ranking_results[name] = result
                    logger.info(
                        f"    MRR={result['mrr']:.4f} Top1={result['top1_accuracy']:.4f} "
                        f"Spearman={result['spearman_mean']:.4f} NDCG={result['ndcg_mean']:.4f}"
                    )
            except Exception as e:
                logger.error(f"    Failed: {e}")

    # Pairwise on BSO tasks (sentence ordering)
    if bso_examples:
        logger.info("\n--- Pairwise Evaluation (BSO tasks) ---")
        for name, scoring_fn in baselines.items():
            logger.info(f"  [{name}] pairwise on {len(bso_examples)} BSO examples...")
            try:
                result = evaluate_pairwise_preference(scoring_fn, bso_examples)
                if "error" not in result:
                    result["baseline"] = name
                    pairwise_results[name] = result
                    logger.info(
                        f"    PairAcc={result['pairwise_ranking_accuracy']:.4f} "
                        f"Sep={result['score_separation']:.4f} Ties={result['ties']}"
                    )
            except Exception as e:
                logger.error(f"    Failed: {e}")

    return ranking_results, pairwise_results


def generate_analysis_report(
    all_results: Dict[str, Dict],
    ranking_results: Dict[str, Dict],
    pairwise_results: Dict[str, Dict],
) -> str:
    """Generate strengths/weaknesses analysis for each baseline."""
    lines = [
        "# Day 23 — Baseline Comparison Analysis",
        "",
        "## Classification Performance",
        "",
    ]

    # Classification summary
    header = "| Method | ROC-AUC | F1 | Accuracy | Score Mean | Score Std |"
    sep = "|---|---|---|---|---|---|"
    lines.extend([header, sep])

    for name, result in all_results.items():
        if "metrics" not in result:
            continue
        m = result["metrics"]
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['f1_score']:.4f} | "
            f"{m['accuracy']:.4f} | {m['score_mean']:.4f} | {m['score_std']:.4f} |"
        )
    lines.append("")

    # Ranking summary
    if ranking_results:
        lines.extend([
            "## Ranking Performance (DC tasks)",
            "",
            "| Method | MRR | Top-1 Acc | Spearman | NDCG | Mean Rank | Tie Fraction |",
            "|---|---|---|---|---|---|---|",
        ])
        for name, res in ranking_results.items():
            lines.append(
                f"| {name} | {res['mrr']:.4f} | {res['top1_accuracy']:.4f} | "
                f"{res['spearman_mean']:.4f} | {res['ndcg_mean']:.4f} | "
                f"{res['mean_rank']:.1f} | {res['tie_fraction']:.4f} |"
            )
        lines.append("")

    # Pairwise summary
    if pairwise_results:
        lines.extend([
            "## Pairwise Preference (BSO tasks)",
            "",
            "| Method | Pair Accuracy | Separation | Ties |",
            "|---|---|---|---|",
        ])
        for name, res in pairwise_results.items():
            lines.append(
                f"| {name} | {res['pairwise_ranking_accuracy']:.4f} | "
                f"{res['score_separation']:.4f} | {res['ties']} |"
            )
        lines.append("")

    # Strengths/Weaknesses analysis
    lines.extend([
        "## Strengths & Weaknesses Analysis",
        "",
    ])

    # Find best method per metric
    if all_results:
        best_roc = max(
            [(name, r["metrics"]["roc_auc"]) for name, r in all_results.items() if "metrics" in r],
            key=lambda x: x[1], default=("N/A", 0)
        )
        best_f1 = max(
            [(name, r["metrics"]["f1_score"]) for name, r in all_results.items() if "metrics" in r],
            key=lambda x: x[1], default=("N/A", 0)
        )
        lines.append(f"### Best by ROC-AUC: {best_roc[0]} ({best_roc[1]:.4f})")
        lines.append(f"### Best by F1: {best_f1[0]} ({best_f1[1]:.4f})")
        lines.append("")

    # Per-method analysis
    lines.extend(["### Per-Baseline Analysis", ""])

    for name, result in all_results.items():
        if "metrics" not in result:
            continue
        m = result["metrics"]
        lines.append(f"#### {name}")
        lines.append("")

        # Classification analysis
        if m["roc_auc"] > 0.8:
            lines.append("- **Strong** discriminative power (ROC-AUC > 0.8)")
        elif m["roc_auc"] > 0.6:
            lines.append("- **Moderate** discriminative power")
        else:
            lines.append("- **Weak** discriminative power (ROC-AUC < 0.6)")

        if m["score_std"] < 0.05:
            lines.append("- Narrow score distribution — may struggle with fine-grained discrimination")
        elif m["score_std"] > 0.2:
            lines.append("- Wide score distribution — good separation potential")

        # Ranking analysis
        if name in ranking_results:
            rr = ranking_results[name]
            if rr["tie_fraction"] > 0.5:
                lines.append("- High tie fraction in ranking — scoring function may be order-invariant")
            if rr["mrr"] > 0.8:
                lines.append("- Strong ranking performance (MRR > 0.8)")

        # Pairwise analysis
        if name in pairwise_results:
            pr = pairwise_results[name]
            if pr["pairwise_ranking_accuracy"] > 0.7:
                lines.append("- Good pairwise preference detection")
            elif pr["pairwise_ranking_accuracy"] < 0.6:
                lines.append("- Weak pairwise preference — struggles with sentence ordering")

        lines.append("")

    # Key findings
    lines.extend([
        "## Key Findings",
        "",
        "1. **Local vs Global**: Local baselines (SBERT, BGE-M3) capture adjacent similarity but may miss paragraph-level coherence structure.",
        "2. **Entity Limitations**: Entity continuity baseline is sensitive to entity sparsity and topic-shifting paragraphs.",
        "3. **Global Coherence**: The global coherence baseline captures paragraph-wide signals but may over-smooth local disruptions.",
        "4. **Ranking Invariance**: Symmetric scoring functions (cosine) produce ties in BSO ranking tasks.",
        "5. **Graph Integration**: Graph scores (when available) may capture structural properties missing from embedding-based methods.",
        "",
    ])

    return "\n".join(lines)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    logger.info("=" * 60)
    logger.info("DAY 23 — BASELINE COMPARISON (Full)")
    logger.info("=" * 60)

    # Load datasets
    loader = DatasetLoader(data_dir="data")

    # ROCStories for classification
    test_examples = loader.load("rocstories", split="test")
    test_examples, _ = clean_dataset(test_examples)
    if len(test_examples) > MAX_EXAMPLES:
        test_examples = test_examples[:MAX_EXAMPLES]
    logger.info(f"ROCStories test: {len(test_examples)} examples")

    # DiscoEval for ranking/pairwise
    dc_examples = []
    bso_examples = []
    for task in DISCOEVAL_TASKS:
        try:
            task_examples = loader.load("discoeval", split="test", task=task)
            task_examples, _ = clean_dataset(task_examples)
            if task.startswith("DC"):
                dc_examples.extend(task_examples[:50])
            elif task.startswith("BSO"):
                bso_examples.extend(task_examples[:50])
        except Exception as e:
            logger.warning(f"Failed to load {task}: {e}")

    logger.info(f"DC examples for ranking: {len(dc_examples)}")
    logger.info(f"BSO examples for pairwise: {len(bso_examples)}")

    # Load models
    sbert = get_sentence_transformer("all-MiniLM-L6-v2")
    bge = get_bge_m3()

    # Define baselines (skip BGE-M3 if not loaded)
    baselines = {
        "SBERT Cosine": lambda sl: cosine_score_dataset(sl, _embedding_fn(sbert)),
        "Entity Continuity": lambda sl: entity_score_dataset(sl),
        "Global Coherence": lambda sl: global_score_dataset(sl, _embedding_fn(sbert)),
    }
    if bge is not None:
        baselines["BGE-M3 Cosine"] = lambda sl: bge_m3_score_dataset(sl, _embedding_fn(bge))

    # ========== SECTION 1: Classification ==========
    logger.info("\n" + "=" * 60)
    logger.info("SECTION 1: CLASSIFICATION METRICS")
    logger.info("=" * 60)

    all_results = {}
    for name, scoring_fn in baselines.items():
        logger.info(f"\n[{name}]")
        t0 = time.time()
        result = evaluate(scoring_fn, test_examples)
        elapsed = time.time() - t0
        if "metrics" in result:
            result["metrics"]["eval_time_sec"] = round(elapsed, 2)
            all_results[name] = result
            m = result["metrics"]
            logger.info(f"  ROC-AUC={m['roc_auc']:.4f} F1={m['f1_score']:.4f} Acc={m['accuracy']:.4f}")

    # Graph scores (if available)
    graph_path = "results/graph_scores.json"
    graph_outputs = load_graph_scores(graph_path, len(test_examples))
    if graph_outputs is not None:
        quick_alignment_check(graph_outputs, test_examples)
        graph_result = evaluate_graph_scores(graph_outputs, test_examples)
        if "metrics" in graph_result:
            all_results["Graph Coherence"] = graph_result
            m = graph_result["metrics"]
            logger.info(f"\n[Graph Coherence] ROC-AUC={m['roc_auc']:.4f} F1={m['f1_score']:.4f}")

            # Compare graph vs each classical baseline
            logger.info("\n--- Graph vs Classical Baseline Comparisons ---")
            for name, baseline_result in list(all_results.items()):
                if name == "Graph Coherence" or "metrics" not in baseline_result:
                    continue
                comparison = compare_graph_to_baseline(graph_result, baseline_result)
                if "error" not in comparison:
                    logger.info(f"\n  Graph vs {name}:")
                    logger.info(f"    ROC-AUC delta: {comparison['roc_auc_delta']:+.4f}")
                    logger.info(f"    F1 delta:      {comparison['f1_delta']:+.4f}")
                    logger.info(f"    Winner:        {comparison['winner']}")
                    logger.info(f"    Paired p-value: {comparison['paired_p_value']:.6f} "
                                f"({'sig' if comparison['significant_at_05'] else 'n.s.'})")

    # Classification table
    logger.info("\n--- Classification Table ---")
    table = format_results_table(all_results)
    logger.info(table)

    # ========== SECTION 2: Ranking & Pairwise ==========
    logger.info("\n" + "=" * 60)
    logger.info("SECTION 2: RANKING & PAIRWISE METRICS")
    logger.info("=" * 60)

    ranking_results, pairwise_results = run_ranking_experiments(baselines, dc_examples, bso_examples)

    # ========== SECTION 3: Plots ==========
    logger.info("\n" + "=" * 60)
    logger.info("SECTION 3: VISUALIZATION")
    logger.info("=" * 60)

    plot_score_distributions(all_results, FIGURES_DIR)
    plot_roc_curves(all_results, FIGURES_DIR)

    # ========== SECTION 4: Statistical Comparison ==========
    logger.info("\n" + "=" * 60)
    logger.info("SECTION 4: STATISTICAL SIGNIFICANCE")
    logger.info("=" * 60)

    method_names = [k for k in all_results.keys()]
    n_comparisons = 0
    p_values = []
    comparison_pairs = []

    for i in range(len(method_names)):
        for j in range(i + 1, len(method_names)):
            name_a, name_b = method_names[i], method_names[j]
            r_a, r_b = all_results[name_a], all_results[name_b]
            if "scores" not in r_a or "scores" not in r_b:
                continue
            scores_a = np.array(r_a["scores"])
            scores_b = np.array(r_b["scores"])
            labels = np.array(r_a["labels"])
            sig = paired_significance_test(scores_a, scores_b, labels)
            d = effect_size_cohen_d(scores_a, scores_b)
            n_comparisons += 1
            p_values.append(sig["paired_t_pvalue"])
            comparison_pairs.append((name_a, name_b, sig, d))

            logger.info(f"\n{name_a} vs {name_b}:")
            logger.info(f"  Mean diff: {sig['mean_difference']:.4f}")
            logger.info(f"  t-test p-value: {sig['paired_t_pvalue']:.6f}")
            logger.info(f"  Wilcoxon p-value: {sig['wilcoxon_pvalue']:.6f}")
            logger.info(f"  Cohen's d: {d:.3f} ({effect_size_interpretation(d)})")

    # Bonferroni correction
    if n_comparisons > 0:
        logger.info(f"\n--- Bonferroni Correction ({n_comparisons} comparisons) ---")
        bonferroni_alpha = 0.05 / n_comparisons
        logger.info(f"  Adjusted alpha: {bonferroni_alpha:.6f}")
        for name_a, name_b, sig, d in comparison_pairs:
            sig_bonf = sig["paired_t_pvalue"] < bonferroni_alpha
            logger.info(
                f"  {name_a} vs {name_b}: p={sig['paired_t_pvalue']:.6f} "
                f"{'SIG' if sig_bonf else 'n.s.'} (Bonferroni)"
            )

    # ========== SECTION 5: Analysis Report ==========
    logger.info("\n" + "=" * 60)
    logger.info("SECTION 5: ANALYSIS REPORT")
    logger.info("=" * 60)

    report = generate_analysis_report(all_results, ranking_results, pairwise_results)
    report_path = os.path.join(OUTPUT_DIR, "day23_analysis.md")
    with open(report_path, "w") as f:
        f.write(report)
    logger.info(f"Analysis report saved to {report_path}")

    # Save all results
    save_results(all_results, os.path.join(OUTPUT_DIR, "classification_results.json"))
    if ranking_results:
        save_results(ranking_results, os.path.join(OUTPUT_DIR, "ranking_results.json"))
    if pairwise_results:
        save_results(pairwise_results, os.path.join(OUTPUT_DIR, "pairwise_results.json"))

    # Summary with CIs
    if all_results:
        summary_table = summary_statistics_table(all_results)
        logger.info("\n--- Summary with Confidence Intervals ---")
        logger.info(summary_table)

    logger.info("\n" + "=" * 60)
    logger.info("DAY 23 COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Results: {OUTPUT_DIR}/")
    logger.info(f"Figures: {FIGURES_DIR}/")
    logger.info(f"Report:  {report_path}")


if __name__ == "__main__":
    main()
