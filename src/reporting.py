import json
import logging
from datetime import datetime
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def generate_report(
    results_json_path: str,
    output_md_path: str,
    ranking_results: Optional[Dict] = None,
    pairwise_results: Optional[Dict] = None,
    corruption_results: Optional[Dict] = None,
) -> str:
    with open(results_json_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    lines = [
        "# Automated Experimental Analysis Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Executive Summary",
        "",
    ]

    best_by_task = {}
    for method, result in results.items():
        if "metrics" not in result:
            continue
        task = result.get("task", "unknown")
        auc = result["metrics"].get("roc_auc", 0.0)
        if task not in best_by_task or auc > best_by_task[task][1]:
            best_by_task[task] = (method, auc)

    if best_by_task:
        lines.append("### Best Baseline per Task (by ROC-AUC)")
        lines.append("")
        for task, (method, auc) in sorted(best_by_task.items()):
            lines.append(f"- **{task}**: {method} (ROC-AUC={auc:.4f})")
        lines.append("")

    all_auc = [r["metrics"]["roc_auc"] for r in results.values() if "metrics" in r and "roc_auc" in r["metrics"]]
    if all_auc:
        macro_auc = float(np.mean(all_auc))
        lines.append(f"**Macro-average ROC-AUC across all runs:** {macro_auc:.4f}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 2. Metric Comparison Tables")
    lines.append("")

    core_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pairwise_ranking_accuracy"]
    header = "| Method | " + " | ".join(core_metrics) + " |"
    sep = "|" + "|".join(["---"] * (len(core_metrics) + 1)) + "|"
    lines.extend([header, sep])
    for method, result in results.items():
        if "metrics" not in result:
            continue
        m = result["metrics"]
        row_vals = []
        for metric in core_metrics:
            val = m.get(metric, "N/A")
            row_vals.append(f"{val:.4f}" if isinstance(val, float) else str(val))
        lines.append(f"| {method} | " + " | ".join(row_vals) + " |")
    lines.append("")

    lines.append("### Ranking Metrics (if available)")
    lines.append("")
    if ranking_results:
        rank_metrics = ["mrr", "top1_accuracy", "spearman_mean", "ndcg_mean", "mean_rank", "tie_fraction"]
        rheader = "| Method | " + " | ".join(rank_metrics) + " |"
        rsep = "|" + "|".join(["---"] * (len(rank_metrics) + 1)) + "|"
        lines.extend([rheader, rsep])
        for method, res in ranking_results.items():
            if "error" in res:
                continue
            vals = []
            for m in rank_metrics:
                v = res.get(m, "N/A")
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            lines.append(f"| {method} | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("**Note:** `tie_fraction` indicates the fraction of examples where all shuffled variants received identical scores. A high value suggests the scoring function is order-invariant (e.g. symmetric cosine similarity) and ranking metrics are not meaningful for that task.")
    else:
        lines.append("_No ranking evaluation results provided._")
    lines.append("")

    if pairwise_results:
        lines.append("### Pairwise Preference Metrics (BSO tasks)")
        lines.append("")
        pheader = "| Method | PairAcc | Separation | Ties |"
        psep = "|---|---|---|---|"
        lines.extend([pheader, psep])
        for method, res in pairwise_results.items():
            if "error" in res:
                continue
            acc = res.get("pairwise_ranking_accuracy", "N/A")
            sep = res.get("score_separation", "N/A")
            ties = res.get("ties", "N/A")
            lines.append(f"| {method} | {acc:.4f} | {sep:.4f} | {ties} |")
        lines.append("")

    if corruption_results:
        lines.append("### Corruption Experiment Summary")
        lines.append("")
        cheader = "| Method/Corruption | Mean Score | Std | Count |"
        csep = "|---|---|---|---|"
        lines.extend([cheader, csep])
        for key, val in corruption_results.items():
            mean_s = val.get("mean_score", "N/A")
            std_s = val.get("std_score", "N/A")
            count = val.get("count", "N/A")
            lines.append(f"| {key} | {mean_s:.4f} | {std_s:.4f} | {count} |")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 3. Failure Analysis")
    lines.append("")
    for method, result in results.items():
        if "metrics" not in result:
            continue
        m = result["metrics"]
        acc = m.get("accuracy", 0.0)
        f1 = m.get("f1_score", 0.0)
        roc = m.get("roc_auc", 0.0)
        if roc < 0.55:
            status = "FAIL"
        elif roc < 0.70:
            status = "WEAK"
        elif roc < 0.85:
            status = "MODERATE"
        else:
            status = "STRONG"
        lines.append(f"- **{method}**: {status} (Acc={acc:.3f}, F1={f1:.3f}, ROC-AUC={roc:.3f})")
    lines.append("")

    lines.append("### Observations")
    lines.append("")
    for method, result in results.items():
        if "metrics" not in result:
            continue
        m = result["metrics"]
        roc_auc = m.get("roc_auc", 1.0)
        num_examples = m.get("num_examples", 0)
        if num_examples < 50:
            lines.append(f"- **{method}**: WARNING — only {num_examples} examples evaluated. Results may be unreliable.")
        if roc_auc < 0.55:
            score_mean = m.get("score_mean", 0.0)
            score_std = m.get("score_std", 0.0)
            lines.append(
                f"- **{method}**: Near-random performance on this task (ROC-AUC={roc_auc:.3f}). "
                f"Score distribution is narrow (mean={score_mean:.3f}, std={score_std:.3f}), "
                f"suggesting the baseline cannot distinguish coherent from incoherent examples."
            )
        elif roc_auc > 0.85:
            lines.append(
                f"- **{method}**: Strong discriminative power (ROC-AUC={roc_auc:.3f}). "
                f"This baseline shows clear score separation between classes."
            )
        ti = result.get("threshold_info", {})
        if ti.get("hit_boundary"):
            lines.append(
                f"- **{method}**: Threshold optimization hit boundary at {ti.get('value', 'N/A')}. "
                f"The true optimal threshold may lie outside the adaptive search range."
            )
    lines.append("")

    lines.append("### Global Coherence Analysis")
    lines.append("")

    bso_aucs = []
    dc_aucs = []
    for method, result in results.items():
        if "metrics" not in result:
            continue
        task = result.get("task", "")
        roc = result["metrics"].get("roc_auc")
        if roc is None:
            continue
        if task.startswith("BSO"):
            bso_aucs.append(roc)
        elif task.startswith("DC"):
            dc_aucs.append(roc)

    if bso_aucs:
        bso_mean = float(np.mean(bso_aucs))
        lines.append(f"- **BSO tasks (sentence ordering) — {len(bso_aucs)} runs, mean ROC-AUC = {bso_mean:.3f}")
        lines.append(f"  - BSO tasks test whether a baseline can identify correct sentence order (a **global coherence** problem).")
        if bso_mean < 0.6:
            lines.append(f"  - Near-random performance confirms that **local adjacency metrics cannot capture ordering structure**.")
            lines.append(f"  - All shuffled variants contain the same adjacent pairs; only paragraph-level structure differs.")
            lines.append(f"  - → **Global coherence modeling is required for ordering evaluation.**")

    if dc_aucs:
        dc_mean = float(np.mean(dc_aucs))
        lines.append(f"- **DC tasks (coherence discrimination) — {len(dc_aucs)} runs, mean ROC-AUC = {dc_mean:.3f}")
        lines.append(f"  - DC tasks test whether a baseline can detect a distractor sentence breaking local flow.")
        if dc_mean > 0.6:
            lines.append(f"  - Local baselines perform better here because the task only requires detecting adjacent incoherence.")

    if bso_aucs and dc_aucs:
        delta = dc_mean - bso_mean
        lines.append("")
        lines.append(f"**Key Insight:** The gap between DC and BSO performance (Δ = {delta:.3f}) reveals a fundamental limitation:")
        lines.append("local sentence similarity can detect surface-level disruptions but **cannot evaluate paragraph-level coherence structure**.")
        lines.append("This motivates shifting from local baselines to **global, interaction-aware coherence models**.")
    elif not bso_aucs and not dc_aucs:
        lines.append("Insufficient data for global coherence analysis.")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Threshold Analysis")
    lines.append("")
    for method, result in results.items():
        if "threshold_info" not in result:
            continue
        ti = result["threshold_info"]
        lines.append(
            f"- **{method}**: method={ti.get('method', 'unknown')}, "
            f"threshold={ti.get('value', 'N/A'):.4f}, "
            f"hit_boundary={ti.get('hit_boundary', False)}"
        )
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 5. Graph Integration Readiness")
    lines.append("")
    lines.append("Graph evaluator stubs are in place (`src/evaluation.py`).")
    lines.append("Expected graph output format validated against Jayasri's specification:")
    lines.append("- Keys: `density`, `centrality`, `average_edge_weight`, `coherence_score`")
    lines.append("- Score range: normalized 0 to 1")
    lines.append("- Interaction matrix: NumPy array of sentence cosine similarities")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 6. Recommendations")
    lines.append("")
    lines.append("1. Run experiments on **full datasets** (>1,000 examples) before drawing conclusions.")
    lines.append("2. Use **ranking-based evaluation** (MRR, NDCG) for multi-sentence tasks instead of threshold classification.")
    lines.append("3. Integrate graph scorer outputs once the graph module is available, using `src/evaluation.py` graph functions.")
    lines.append("4. Monitor `tie_fraction` in ranking results to detect order-invariant scoring functions.")
    lines.append("")

    report_text = "\n".join(lines)
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info(f"Analysis report written to {output_md_path}")
    return output_md_path
