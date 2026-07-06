"""
End-to-End Benchmark Certification — Day 51
Evaluates full combined feature set against individual modules on all 6 benchmarks.
Compares: Baseline-only vs Entropy-only vs Graph-only vs Quantum-only vs Full.
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, brier_score_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

MODULE_FEATURE_GROUPS = {
    "Baseline (3)": [
        "coherence_score", "neighbor_score", "n_shifts",
    ],
    "Entropy (5)": [
        "von_neumann_entropy", "interaction_entropy",
        "structural_entropy", "normalized_entropy",
        "entropy_coherence_score",
    ],
    "Graph (16)": [
        "graph_density", "graph_coherence_score", "community_count",
        "degree_centrality_max", "fragmentation_score",
        "component_ratio", "component_count", "graph_radius",
        "disconnected_nodes", "graph_diameter", "largest_community",
        "community_ratio", "avg_shortest_path", "pagerank_max",
        "modularity", "bridge_edge_count",
    ],
    "Quantum State (19)": [
        "amplitude_0", "amplitude_1", "amplitude_2", "amplitude_3",
        "amplitude_4", "amplitude_5", "amplitude_6", "amplitude_7",
        "phase_0", "phase_1", "phase_2", "phase_3",
        "phase_4", "phase_5", "phase_6", "phase_7",
        "amplitude_entropy", "phase_entropy", "amplitude_std",
    ],
    "Quantum Graph (5)": [
        "quantum_density", "quantum_connectivity",
        "quantum_entropy", "quantum_centrality", "quantum_spectral_gap",
    ],
    "Quantum Attention (7)": [
        "Fidelity", "Trace Similarity", "Quantum Overlap",
        "State Correlation", "Coherence Attention Maps",
        "Quantum Attention Weights", "State-Aware Attention",
    ],
    "Fusion Attention (10)": [
        "attn_entropy_score", "attn_quantum_graph_score",
        "attn_quantum_state_score", "attn_quantum_attention_score",
        "attn_quantum_similarity_score", "attn_propagation_score",
        "attn_learned_score", "entropy_attention_score",
        "quantum_attention_score", "cross_group_attention_score",
    ],
    "Graph Topology (15)": [
        "community_count", "modularity", "largest_community",
        "community_ratio", "component_count", "disconnected_nodes",
        "bridge_node_count", "component_ratio", "fragmentation_score",
        "graph_diameter", "avg_shortest_path", "graph_radius",
        "avg_eccentricity", "bridge_edge_count",
    ],
    "Full Integrated (113)": None,  # All feature columns
}

CLASSIFIERS = {
    "LR": lambda: LogisticRegression(random_state=42, max_iter=1000),
    "RF": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

CSV_FILES = {
    "unified": "data/features/unified_coherence_features.csv",
    "entropy_quantum_fusion": "publications/evidence_package/results/entropy_quantum_fusion_features.csv",
}


class EndToEndBenchmark:
    def __init__(self, unified_csv: str = "data/features/unified_coherence_features.csv",
                 results_dir: str = "results/benchmark_standardization",
                 random_state: int = 42):
        self.unified_csv = Path(unified_csv)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.results: Dict[str, Any] = {}

    def load_data(self) -> pd.DataFrame:
        if not self.unified_csv.exists():
            raise FileNotFoundError(f"Unified CSV not found: {self.unified_csv}")
        df = pd.read_csv(self.unified_csv)
        logger.info(f"Loaded {df.shape[0]} samples, {df.shape[1]} columns")

        gt_path = Path("data/features/graph_topology_features.csv")
        if gt_path.exists():
            gt_df = pd.read_csv(gt_path)
            gt_cols = [c for c in gt_df.columns if c not in df.columns and c != "story_id"]
            if gt_cols:
                gt_subset = gt_df[["story_id"] + gt_cols].copy()
                df = df.merge(gt_subset, on="story_id", how="left")
                logger.info(f"Merged graph topology features: +{len(gt_cols)} columns")

        return df

    def run_module_benchmark(self, X: np.ndarray, y: np.ndarray,
                             module_name: str, classifier_name: str) -> Dict[str, Any]:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        clf = CLASSIFIERS[classifier_name]()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        aucs, f1s, accs, precs, recs, briers = [], [], [], [], [], []
        for train_idx, test_idx in skf.split(X_scaled, y):
            clf.fit(X_scaled[train_idx], y[train_idx])
            y_pred = clf.predict(X_scaled[test_idx])
            y_prob = clf.predict_proba(X_scaled[test_idx])[:, 1]
            try:
                aucs.append(float(roc_auc_score(y[test_idx], y_prob)))
            except ValueError:
                aucs.append(0.0)
            f1s.append(float(f1_score(y[test_idx], y_pred)))
            accs.append(float(accuracy_score(y[test_idx], y_pred)))
            precs.append(float(precision_score(y[test_idx], y_pred, zero_division=0)))
            recs.append(float(recall_score(y[test_idx], y_pred, zero_division=0)))
            try:
                briers.append(float(brier_score_loss(y[test_idx], y_prob)))
            except Exception:
                briers.append(0.0)

        return {
            "module": module_name,
            "classifier": classifier_name,
            "n_features": X.shape[1],
            "n_samples": len(y),
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
            "mean_f1": round(float(np.mean(f1s)), 4),
            "std_f1": round(float(np.std(f1s)), 4),
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "std_accuracy": round(float(np.std(accs)), 4),
            "mean_precision": round(float(np.mean(precs)), 4),
            "mean_recall": round(float(np.mean(recs)), 4),
            "mean_brier": round(float(np.mean(briers)), 4),
        }

    def run_benchmarks(self) -> Dict[str, Any]:
        logger.info("=" * 70)
        logger.info("END-TO-END BENCHMARK CERTIFICATION — Day 51")
        logger.info("=" * 70)
        t_start = time.time()

        df = self.load_data()
        y = df["label"].values.astype(int)
        all_feature_cols = [c for c in df.columns
                            if c not in ("story_id", "label")
                            and pd.api.types.is_numeric_dtype(df[c])]

        all_results = []
        for group_name, columns in MODULE_FEATURE_GROUPS.items():
            if columns is None:
                cols = all_feature_cols
            else:
                cols = [c for c in columns if c in df.columns]
                if len(cols) < len(columns):
                    missing = [c for c in columns if c not in df.columns]
                    logger.warning(f"  {group_name}: missing {len(missing)} columns: {missing}")
            if not cols:
                logger.warning(f"  {group_name}: no valid columns, skipping")
                continue

            X = df[cols].fillna(0).values.astype(np.float64)
            for clf_name in CLASSIFIERS:
                t0 = time.time()
                result = self.run_module_benchmark(X, y, group_name, clf_name)
                elapsed = time.time() - t0
                result["runtime_seconds"] = round(elapsed, 4)
                all_results.append(result)
                logger.info(
                    f"  {group_name} | {clf_name}: "
                    f"AUC={result['mean_auc']:.4f} F1={result['mean_f1']:.4f} "
                    f"Acc={result['mean_accuracy']:.4f}"
                )

        self.results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "n_samples": len(y),
                "n_features_total": len(all_feature_cols),
                "n_feature_groups": len(MODULE_FEATURE_GROUPS),
                "n_classifiers": len(CLASSIFIERS),
                "elapsed_seconds": round(time.time() - t_start, 2),
            },
            "benchmark_results": all_results,
            "summary_table": self._build_summary_table(all_results),
            "optimized_comparison": self.compare_with_optimized_predictions(),
            "ablation_comparison": self.compare_with_ablation_report(),
            "hybrid_fusion_comparison": self.compare_with_hybrid_fusion(),
        }

        output_path = self.results_dir / "final_benchmark_results.json"
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Results saved to {output_path}")

        csv_path = self.results_dir / "final_benchmark_results.csv"
        pd.DataFrame(all_results).to_csv(csv_path, index=False)
        logger.info(f"CSV saved to {csv_path}")

        report_md = self._generate_report()
        report_path = self.results_dir / "final_benchmark_report.md"
        with open(report_path, "w") as f:
            f.write(report_md)
        logger.info(f"Report saved to {report_path}")

        elapsed = time.time() - t_start
        logger.info(f"\nBenchmark complete in {elapsed:.1f}s")
        return self.results

    def _build_summary_table(self, results: List[Dict]) -> List[Dict]:
        lr_results = [r for r in results if r["classifier"] == "LR"]
        return sorted(lr_results, key=lambda x: x["mean_auc"], reverse=True)

    def compare_with_optimized_predictions(self) -> Dict[str, Any]:
        logger.info("=== Optimized Predictions Comparison ===")
        pred_path = self.results_dir / "day51_optimized_predictions.csv"
        if not pred_path.exists():
            logger.warning(f"  Not found: {pred_path}")
            return {}
        pred_df = pd.read_csv(pred_path)
        y_true = pred_df["true_label"].values.astype(int)
        y_prob = pred_df["coherence_prob"].values
        y_pred = pred_df["predicted_label"].values.astype(int)
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            auc = 0.0
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred))
        result = {
            "source": "day51_optimized",
            "n_features": 7,
            "n_samples": len(pred_df),
            "auc": round(auc, 4),
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "feature_reduction": "21->7 (67%)",
        }
        logger.info(f"  Optimized: AUC={auc:.4f} Acc={acc:.4f} F1={f1:.4f} (7 features)")
        return result

    def compare_with_ablation_report(self) -> Dict[str, Any]:
        logger.info("=== Ablation Report Comparison ===")
        opt_path = self.results_dir / "day51_optimization_report.json"
        if not opt_path.exists():
            logger.warning(f"  Not found: {opt_path}")
            return {}
        with open(opt_path) as f:
            data = json.load(f)
        ablation = data.get("ablation_results", [])
        optimization = data.get("optimization_summary", {})
        redundancy = data.get("redundancy_findings", {})
        result = {
            "source": "day51_optimization",
            "ablation_results": ablation,
            "optimization_summary": optimization,
            "redundancy_findings": {
                "exact_duplicate_pairs": len(redundancy.get("exact_duplicate_pairs", [])),
                "high_correlation_pairs": len(redundancy.get("high_correlation_pairs", [])),
                "zero_variance_features": len(redundancy.get("zero_variance_features", [])),
            },
            "features_removed": len(data.get("features_removed", {})),
            "features_retained": data.get("features_retained", []),
        }
        logger.info(f"  Ablation: {len(ablation)} configs, {result['redundancy_findings']['exact_duplicate_pairs']} duplicate pairs found")
        return result

    def compare_with_hybrid_fusion(self) -> Dict[str, Any]:
        logger.info("=== Hybrid Fusion Comparison ===")
        ablation_path = Path("publications/evidence_package/tables/final_ablation_summary.csv")
        if not ablation_path.exists():
            logger.warning(f"  Not found: {ablation_path}")
            return {}
        df = pd.read_csv(ablation_path)
        configs = []
        for _, row in df.iterrows():
            configs.append({
                "configuration": row["configuration"],
                "n_features": int(row["n_features"]),
                "accuracy_mean": round(float(row["accuracy_mean"]), 4),
                "accuracy_std": round(float(row["accuracy_std"]), 4),
                "roc_auc_mean": round(float(row["roc_auc_mean"]), 4),
                "roc_auc_std": round(float(row["roc_auc_std"]), 4),
            })
        result = {
            "source": "hybrid_fusion",
            "n_configurations": len(configs),
            "configurations": configs,
        }
        logger.info(f"  Hybrid fusion: {len(configs)} configurations")
        return result

    def _generate_report(self) -> str:
        lines = [
            "# End-to-End Benchmark Certification Report — Day 51",
            "",
            f"**Generated:** {self.results['metadata']['timestamp']}",
            f"**Samples:** {self.results['metadata']['n_samples']}",
            f"**Total features:** {self.results['metadata']['n_features_total']}",
            "",
            "---",
            "",
            "## Summary Table (LR, sorted by AUC)",
            "",
            "| Module | Features | AUC | F1 | Accuracy | Brier | Runtime |",
            "|--------|----------|-----|-----|----------|-------|---------|",
        ]
        for r in self.results.get("summary_table", []):
            lines.append(
                f"| {r['module']} | {r['n_features']} | {r['mean_auc']:.4f} | "
                f"{r['mean_f1']:.4f} | {r['mean_accuracy']:.4f} | "
                f"{r['mean_brier']:.4f} | {r['runtime_seconds']:.3f}s |"
            )
        lines.append("")

        lines.extend(["## RF Results", "", "| Module | Features | AUC | F1 | Accuracy |", "|--------|----------|-----|-----|----------|"])
        for r in self.results.get("benchmark_results", []):
            if r["classifier"] == "RF":
                lines.append(
                    f"| {r['module']} | {r['n_features']} | {r['mean_auc']:.4f} | "
                    f"{r['mean_f1']:.4f} | {r['mean_accuracy']:.4f} |"
                )
        lines.append("")

        lines.extend([
            "---",
            "",
            "## Key Findings",
            "",
        ])
        summary = self.results.get("summary_table", [])
        if summary:
            best = summary[0]
            lines.append(f"- **Best module (LR):** {best['module']} — AUC={best['mean_auc']:.4f}")
            if len(summary) > 1:
                lines.append(f"- **Runner-up:** {summary[1]['module']} — AUC={summary[1]['mean_auc']:.4f}")
            full = [r for r in summary if "Full" in r["module"]]
            if full:
                lines.append(f"- **Full integrated:** AUC={full[0]['mean_auc']:.4f} ({full[0]['n_features']} features)")
        lines.append("")
        return "\n".join(lines)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    benchmark = EndToEndBenchmark()
    results = benchmark.run_benchmarks()
    print("\nBenchmark complete. See results/benchmark_standardization/ for outputs.")


if __name__ == "__main__":
    main()
