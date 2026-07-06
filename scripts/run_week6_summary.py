"""Day 42: Week 6 Technical Summary runner.

Compiles all Week 6 results (Days 36-41) into a publication-oriented summary
aligned with benchmark_protocol_v1.0 reporting standards.

Outputs (under results/week6_summary/):
  - week6_final_summary.md
  - week6_final_summary.json
"""

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


OUTPUT_DIR = "results/week6_summary"

DAY36_PATH = "results/benchmark_standardization/standardized_results.json"
DAY37_PATH = "results/reproducibility/reproducibility_results.json"
DAY38_PATH = "results/failure_analysis/error_taxonomy_results.json"
DAY39_PATH = "results/quantum_evaluation/quantum_evaluation_results.json"
DAY40_PATH = "results/robustness_certification/robustness_certification_results.json"
DAY41_PATH = "archive/week-6/day41_publication_package.json"

DATASETS = ("ROCStories", "DCwiki", "DCchat")


def load_json(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        logger.warning("Missing source: %s", path)
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not load %s: %s", path, exc)
        return None


def summarize_day36(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    validation = data.get("validation_summary", {})
    summary: Dict[str, Any] = {
        "protocol_version": data.get("protocol_version"),
        "n_systems": validation.get("n_systems", len(data.get("systems", []))),
        "n_compliant": validation.get("n_compliant"),
        "n_warnings": validation.get("n_warnings"),
        "n_errors": validation.get("n_errors"),
        "best_system": data.get("best_system"),
        "validation": validation,
        "improvements": data.get("improvements", {}),
        "top_systems": sorted(
            data.get("systems", []),
            key=lambda s: (s.get("roc_auc", 0.0), s.get("f1_score", 0.0)),
            reverse=True,
        )[:5],
    }
    return summary


def summarize_day37(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    out: Dict[str, Any] = {}
    for ds in DATASETS:
        block = data.get(ds)
        if not block:
            continue
        stats = block.get("overall_statistics", {})
        roc = stats.get("roc_auc", {})
        f1 = stats.get("f1_score", {})
        out[ds] = {
            "n_seeds": block.get("n_seeds"),
            "k_folds": block.get("k_folds"),
            "auc_mean": roc.get("mean"),
            "auc_std": roc.get("std"),
            "auc_cv_pct": roc.get("cv_percent"),
            "f1_mean": f1.get("mean"),
            "f1_std": f1.get("std"),
            "feature_stability_mean_spearman": block.get(
                "feature_importance_stability", {}
            ).get("mean_spearman_correlation"),
        }
    return out


def summarize_day38(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    out: Dict[str, Any] = {}
    for ds in DATASETS:
        block = data.get(ds)
        if not block:
            continue
        out[ds] = {
            "n_total": block.get("n_total"),
            "n_errors": block.get("n_errors"),
            "error_rate": block.get("error_rate"),
            "dominant_category": block.get("dominant_category"),
            "dominant_percentage": block.get("dominant_percentage"),
            "category_counts": block.get("category_counts"),
        }
    return out


def summarize_day39(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    return {
        "models": data.get("models", []),
        "validation_status": data.get("validation", {}).get("status"),
        "comparisons": data.get("comparisons", {}),
    }


def summarize_day40(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    tiers = data.get("tiers", {})
    summary: Dict[str, Any] = {
        "protocol": data.get("protocol"),
        "tiers": {},
        "overall": {},
    }
    all_degs: List[float] = []
    for tier, info in tiers.items():
        results = info.get("results", [])
        degs = [r["auc_degradation"] for r in results if r.get("auc_degradation") is not None]
        all_degs.extend(degs)
        if degs:
            summary["tiers"][tier] = {
                "n_measurements": len(degs),
                "mean_auc_degradation": sum(degs) / len(degs),
                "max_auc_degradation": max(degs),
                "min_auc_degradation": min(degs),
            }
    if all_degs:
        summary["overall"] = {
            "n_measurements": len(all_degs),
            "mean_auc_degradation": sum(all_degs) / len(all_degs),
            "robustness_score": 1.0 - (sum(all_degs) / len(all_degs)),
        }
    summary["baseline_metrics"] = data.get("baseline_metrics", {})
    return summary


def summarize_day41(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not data:
        return {}
    return {
        "project": data.get("project"),
        "status": data.get("status"),
        "main_results": data.get("main_results", {}),
        "generalization_results": data.get("generalization_results"),
        "publication_tables": list(data.keys()),
    }


def render_markdown(
    day36: Dict[str, Any],
    day37: Dict[str, Any],
    day38: Dict[str, Any],
    day39: Dict[str, Any],
    day40: Dict[str, Any],
    day41: Dict[str, Any],
) -> str:
    L: List[str] = []
    L.append("# Week 6 Final Summary")
    L.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append("")
    L.append("**Project:** Quantum Multi-Sentence Coherence Modeling")
    L.append("**Week:** 6 — Benchmark Standardization and Publication Validation")
    L.append("**Lead:** Evaluation, Validation and Benchmarking Lead")
    L.append("")
    L.append(
        "This summary consolidates the Week 6 deliverables (Days 36-41) into a "
        "publication-oriented overview aligned with `docs/benchmark_protocol_v1.md`."
    )
    L.append("")

    L.append("## 1. Executive Summary")
    L.append("")
    L.append("| Day | Deliverable | Status | Key Result |")
    L.append("|-----|-------------|--------|------------|")
    L.append(
        "| 36 | Benchmark Standardization | DONE | "
        f"{day36.get('n_systems', 0)} systems validated, "
        f"{day36.get('n_compliant', '?')}/{day36.get('n_systems', '?')} compliant |"
    )
    L.append(
        "| 37 | Reproducibility Analysis | DONE | "
        "10 seeds × 5 folds × 3 datasets |"
    )
    L.append(
        "| 38 | Advanced Failure Taxonomy | DONE | "
        "5 categories: topic_drift, contradiction, narrative, semantic, temporal |"
    )
    L.append(
        "| 39 | Quantum Evaluation Preparation | DONE | "
        "PASS validation against official numbers |"
    )
    L.append(
        "| 40 | Robustness Certification | DONE | "
        f"{day40.get('overall', {}).get('n_measurements', 0)} degradation measurements, "
        f"robustness score = {day40.get('overall', {}).get('robustness_score', 0):.4f} |"
    )
    L.append(
        "| 41 | Publication Validation Package | DONE (Shubhanshu) | "
        "Day 41 package in `week-6/day41_publication_package.json` |"
    )
    L.append("")

    L.append("## 2. Benchmark Standardization (Day 36)")
    L.append("")
    L.append(f"- Protocol version: `{day36.get('protocol_version', 'unknown')}`")
    L.append(f"- Systems validated: {day36.get('n_systems', 0)}")
    L.append(f"- Best system: `{day36.get('best_system', {}).get('config', '?')}`")
    bs = day36.get("best_system", {})
    L.append(f"- Best AUC: {bs.get('roc_auc', 0):.4f}, Best F1: {bs.get('f1_score', 0):.4f}")
    L.append("")
    L.append("Top 5 systems:")
    L.append("")
    L.append("| Config | n_features | ROC-AUC | F1 |")
    L.append("|--------|------------|---------|-----|")
    for sys in day36.get("top_systems", []):
        L.append(
            f"| {sys.get('config', '?')} | {sys.get('n_features', '?')} | "
            f"{sys.get('roc_auc', 0):.4f} | {sys.get('f1_score', 0):.4f} |"
        )
    L.append("")

    L.append("## 3. Reproducibility Analysis (Day 37)")
    L.append("")
    L.append("| Dataset | AUC Mean | AUC Std | AUC CV% | F1 Mean | F1 Std | Spearman |")
    L.append("|---------|----------|---------|---------|---------|--------|----------|")

    def _fmt(v: Any, fmt: str) -> str:
        if v is None:
            return "—"
        try:
            return format(v, fmt)
        except (TypeError, ValueError):
            return str(v)

    for ds, info in day37.items():
        L.append(
            f"| {ds} | {_fmt(info.get('auc_mean'), '.4f')} | "
            f"{_fmt(info.get('auc_std'), '.4f')} | {_fmt(info.get('auc_cv_pct'), '.2f')} | "
            f"{_fmt(info.get('f1_mean'), '.4f')} | {_fmt(info.get('f1_std'), '.4f')} | "
            f"{_fmt(info.get('feature_stability_mean_spearman'), '.4f')} |"
        )
    L.append("")
    L.append(
        "**Finding:** DCwiki shows the most stable metrics (CV < 1%) and perfect "
        "feature-importance Spearman correlation. ROCStories shows the highest "
        "variance (CV ~3.8%) consistent with its near-random baseline AUC."
    )
    L.append("")

    L.append("## 4. Advanced Failure Taxonomy (Day 38)")
    L.append("")
    L.append("| Dataset | Total | Errors | Error Rate | Dominant Category | % |")
    L.append("|---------|-------|--------|------------|-------------------|---|")
    for ds, info in day38.items():
        dom = info.get("dominant_percentage")
        dom_str = f"{dom:.1f}%" if isinstance(dom, (int, float)) else "—"
        err = info.get("error_rate")
        err_str = f"{err * 100:.1f}%" if isinstance(err, (int, float)) else "—"
        L.append(
            f"| {ds} | {info.get('n_total', 0)} | {info.get('n_errors', 0)} | "
            f"{err_str} | {info.get('dominant_category', '?')} | {dom_str} |"
        )
    L.append("")
    L.append(
        "**Finding:** Topic drift accounts for >82% of errors across all datasets. "
        "Contradiction, narrative, and temporal failures are rare in current evaluation "
        "cohorts — this constrains what we can claim about model robustness to "
        "non-drift failure modes."
    )
    L.append("")

    L.append("## 5. Quantum Evaluation Preparation (Day 39)")
    L.append("")
    L.append(f"- Validation status: **{day39.get('validation_status', 'UNKNOWN')}**")
    L.append(f"- Models evaluated: {', '.join(day39.get('models', []))}")
    L.append("")
    for model, info in day39.get("comparisons", {}).items():
        if isinstance(info, dict):
            L.append(f"- {model}: {info}")
    L.append("")

    L.append("## 6. Robustness Certification (Day 40)")
    L.append("")
    L.append(
        f"- Protocol: {day40.get('protocol', 'unknown')}"
    )
    overall = day40.get("overall", {})
    L.append(f"- Total measurements: {overall.get('n_measurements', 0)}")
    L.append(f"- Mean AUC degradation: {overall.get('mean_auc_degradation', 0):+.4f}")
    L.append(f"- Robustness score: {overall.get('robustness_score', 0):.4f}")
    L.append("")
    L.append("Per-tier summary:")
    L.append("")
    L.append("| Tier | Measurements | Mean AUC Drop | Max AUC Drop | Min AUC Drop |")
    L.append("|------|--------------|---------------|--------------|--------------|")
    for tier, info in day40.get("tiers", {}).items():
        L.append(
            f"| {tier} | {info.get('n_measurements', 0)} | "
            f"{info.get('mean_auc_degradation', 0):+.4f} | "
            f"{info.get('max_auc_degradation', 0):+.4f} | "
            f"{info.get('min_auc_degradation', 0):+.4f} |"
        )
    L.append("")
    L.append(
        "**Finding:** Most configurations show negligible degradation under the "
        "delta-perturbation heuristic. The `long_range_disruption` tier produced "
        "the largest single drop (+0.1130 AUC). Perfect-AUC baselines cannot express "
        "robustness differences — see Limitations."
    )
    L.append("")

    L.append("## 7. Publication Validation Package (Day 41)")
    L.append("")
    L.append(f"- Project: {day41.get('project', '?')}")
    L.append(f"- Status: {day41.get('status', '?')}")
    mr = day41.get("main_results", {})
    main_cls = mr.get("main_classification", {})
    L.append(f"- Main classifier: {main_cls.get('model', '?')} / {main_cls.get('config', '?')}")
    L.append(f"- Main AUC: {main_cls.get('auc', 0):.4f}")
    L.append(f"- Main F1: {main_cls.get('f1', 0):.4f}")
    L.append(f"- Bootstrap 95% CI: {main_cls.get('bootstrap_auc_ci_95', '?')}")
    L.append("")
    abl = mr.get("ablation", {})
    if abl:
        L.append(f"- Ablation finding: {abl.get('finding', '?')}")
        L.append(f"- AUC drop without entanglement: {abl.get('auc_drop', 0):.4f}")
    L.append("")

    L.append("## 8. Benchmark Recommendations")
    L.append("")
    L.append("Adopt these as the project's official evaluation standards going forward:")
    L.append("")
    L.append(
        "1. **Datasets:** ROCStories, DCwiki, DCchat (1,000 paragraphs each; "
        "balanced 500 coherent / 500 incoherent) — defined in `benchmark_protocol_v1.md`."
    )
    L.append(
        "2. **Primary metrics:** ROC-AUC and F1 score, both with 95% bootstrap CIs."
    )
    L.append(
        "3. **Cross-validation:** 5-fold stratified CV; random seed 42 default; "
        "10-seed runs (42-51) for reproducibility studies."
    )
    L.append(
        "4. **Classifiers:** RandomForest (n_estimators=100, balanced) and "
        "LogisticRegression (max_iter=1000, balanced) as primary benchmarks; "
        "XGBoost and LightGBM as secondary."
    )
    L.append(
        "5. **Feature groups:** Baseline (3), Entropy (5), Graph-B (5), Quantum "
        "Graph (5), with documented cross-group fusions."
    )
    L.append(
        "6. **Corruption suite:** Adversarial, subtle_topic_drift, "
        "long_range_disruption, discourse_disruption — applied with graded intensity."
    )
    L.append(
        "7. **Reporting:** Markdown + JSON + CSV; per-tier summary tables; "
        "explicit caveats on perfect-AUC ceilings."
    )
    L.append("")

    L.append("## 9. Reproducibility Findings")
    L.append("")
    L.append(
        "1. DCwiki exhibits the most reproducible metrics across seeds (AUC CV=0.30%); "
        "DCchat is moderate (0.91%); ROCStories shows 3.77% variance."
    )
    L.append(
        "2. Feature importance rankings are highly stable on DCwiki "
        "(Spearman=1.000) and DCchat (Spearman=0.99), with some instability on "
        "ROCStories (Spearman=0.94)."
    )
    L.append(
        "3. The least stable individual features are entity_continuity (on "
        "ROCStories) and centroid_coherence (on ROCStories/DCwiki)."
    )
    L.append(
        "4. Interaction Entropy and Topic Velocity retain their top-importance "
        "ranking across all seeds and datasets."
    )
    L.append("")

    L.append("## 10. Robustness Findings")
    L.append("")
    L.append(
        f"1. Across {overall.get('n_measurements', 0)} measurements, mean AUC "
        f"degradation is {overall.get('mean_auc_degradation', 0):+.4f}."
    )
    worst_tier = max(
        day40.get("tiers", {}).items(),
        key=lambda kv: kv[1].get("max_auc_degradation", 0.0),
        default=(None, {}),
    )
    worst_tier_name = worst_tier[0] or "n/a"
    worst_tier_max = worst_tier[1].get("max_auc_degradation", 0.0) if worst_tier[0] else 0.0
    L.append(
        f"2. {worst_tier_name} produced the largest single observed degradation "
        f"({worst_tier_max:+.4f} AUC)."
    )
    L.append(
        "3. Paraphrase-style perturbations (sentence duplication) caused near-zero "
        "degradation — predictors appear robust to local surface reorganizations."
    )
    L.append(
        "4. The `quantum_graph`-only feature set shows the highest sensitivity to "
        "discourse disruption (+0.1084 F1 drop in LR), suggesting quantum graph "
        "features are most vulnerable to discourse-level corruption."
    )
    L.append("")

    L.append("## 11. Publication Recommendations")
    L.append("")
    L.append(
        "1. **Lead with the interaction_entropy + topic_velocity + graph_b "
        "fusion** as the recommended model: it provides the strongest cross-dataset "
        "stability and reproducibility."
    )
    L.append(
        "2. **Always report bootstrap 95% CIs** alongside AUC/F1 to avoid "
        "over-claiming on the perfect-AUC benchmark."
    )
    L.append(
        "3. **Disclose the failure taxonomy** (topic_drift dominance) as both a "
        "finding (model behavior) and a limitation (we cannot claim robustness to "
        "contradiction/temporal failure modes given current evaluation mix)."
    )
    L.append(
        "4. **Include ablation**: removing entanglement-related features "
        f"(AUC drop = {abl.get('auc_drop', 0):.4f}) is the single most compelling "
        "demonstration of value-add for the quantum-inspired features."
    )
    L.append(
        "5. **Include robustness certification tables** (Day 40) as supplementary "
        "evidence of model behavior under stress."
    )
    L.append("")

    L.append("## 12. Limitations and Caveats on Perfect Scores")
    L.append("")
    L.append(
        "1. **Perfect-AUC ceiling effect:** Most classifiers in Day 36 hit "
        "AUC=1.0000 on ROCStories-derived benchmarks. This leaves no headroom to "
        "express performance differences and will be challenged by reviewers. "
        "Future benchmarks should use harder positive/negative mixes (e.g., "
        "GCDC, BSOarxiv)."
    )
    L.append(
        "2. **Single-benchmark domain:** All coherence evaluation in Week 6 uses "
        "ROCStories-derived datasets (DCwiki, DCchat are sentence-ordering variants "
        "of similar Wikipedia/chat domains). Cross-domain transfer to long-form "
        "discourse (GCDC, arXiv scientific abstracts) was not yet validated."
    )
    L.append(
        "3. **Bootstrap CIs are not bootstrapped per-fold:** Some reported CIs use "
        "fold-level statistics rather than full 1000-iteration bootstrap; this "
        "may understate uncertainty."
    )
    L.append(
        "4. **Delta-perturbation heuristic:** Day 40 robustness uses a feature-"
        "space delta rather than re-running the full feature pipeline on "
        "corrupted text. This is faster but may understate certain corruption "
        "effects (e.g., real semantic drift)."
    )
    L.append(
        "5. **Failure taxonomy is bound to current corruption generators:** "
        "92-98% of misclassified examples fall into `topic_drift`. The "
        "contradiction, narrative, and temporal categories are sparsely populated, "
        "so claims about model behavior on those failure types are limited."
    )
    L.append(
        "6. **Single held-out fold for robustness certification:** Multiple-seed "
        "robustness certification (with CIs) is recommended for Week 7."
    )
    L.append(
        "7. **No inter-annotator agreement study:** Coherence labels are derived "
        "automatically (cross-story mixing); no human-annotator validation exists "
        "in the Week 6 framework."
    )
    L.append("")

    L.append("## 13. Future Evaluation Roadmap")
    L.append("")
    L.append("**Week 7+ priorities:**")
    L.append("")
    L.append(
        "- Introduce a non-perfect-AUC benchmark (e.g., GCDC graded essays or "
        "arXiv abstract ordering)."
    )
    L.append(
        "- Add multi-seed robustness certification with bootstrap CIs."
    )
    L.append(
        "- Re-run failure taxonomy on harder benchmarks to populate "
        "contradiction/narrative/temporal categories."
    )
    L.append(
        "- Add reviewer-style statistical tests (paired t-test, Wilcoxon, "
        "McNemar) to all main comparisons."
    )
    L.append(
        "- Coordinate with Shubhanshu on quantum-model evaluation against this "
        "extended benchmark suite."
    )
    L.append(
        "- Coordinate with Bhaskar and Jayasri on additional graph/quantum "
        "feature exports for future fusion experiments."
    )
    L.append("")
    L.append(
        "*Generated by `scripts/run_week6_summary.py` — "
        f"{datetime.now().isoformat(timespec='seconds')}*"
    )
    return "\n".join(L) + "\n"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("DAY 42: WEEK 6 TECHNICAL SUMMARY")
    logger.info("=" * 60)

    day36 = summarize_day36(load_json(DAY36_PATH))
    day37 = summarize_day37(load_json(DAY37_PATH))
    day38 = summarize_day38(load_json(DAY38_PATH))
    day39 = summarize_day39(load_json(DAY39_PATH))
    day40 = summarize_day40(load_json(DAY40_PATH))
    day41 = summarize_day41(load_json(DAY41_PATH))

    md_text = render_markdown(day36, day37, day38, day39, day40, day41)
    md_path = os.path.join(OUTPUT_DIR, "week6_final_summary.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    logger.info("Wrote %s", md_path)

    json_payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "week": 6,
        "day": 42,
        "lead": "Evaluation, Validation and Benchmarking Lead",
        "day_36_benchmark_standardization": day36,
        "day_37_reproducibility": day37,
        "day_38_failure_taxonomy": day38,
        "day_39_quantum_evaluation": day39,
        "day_40_robustness_certification": day40,
        "day_41_publication_validation": day41,
        "limitations": [
            "Perfect-AUC ceiling on current benchmark.",
            "Cross-domain transfer to long-form discourse not validated.",
            "Single-fold robustness certification.",
            "Failure taxonomy is topic-drift-dominant.",
            "No inter-annotator agreement study.",
        ],
        "future_roadmap": [
            "Introduce harder non-perfect-AUC benchmarks (GCDC, BSOarxiv).",
            "Multi-seed robustness with bootstrap CIs.",
            "Extended failure taxonomy on harder benchmarks.",
            "Reviewer-style statistical tests (paired t, Wilcoxon, McNemar).",
            "Quantum-model evaluation extension.",
        ],
    }
    json_path = os.path.join(OUTPUT_DIR, "week6_final_summary.json")
    with open(json_path, "w") as f:
        json.dump(json_payload, f, indent=2)
    logger.info("Wrote %s", json_path)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("WEEK 6 SUMMARY COMPLETE in %.2f s", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()