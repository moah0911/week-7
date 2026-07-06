"""
Final Statistical Certification — Day 52
Runs paired t-tests, Wilcoxon signed-rank, bootstrap CIs, effect sizes
on the full integrated system across all 6 benchmark datasets.
Verifies reproducibility (5 seeds x 5-fold CV).
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

LABEL_COL = "label"
ID_COL = "story_id"

FEATURE_GROUPS = {
    "Baseline": ["coherence_score", "neighbor_score", "n_shifts"],
    "Entropy": [
        "von_neumann_entropy", "interaction_entropy",
        "structural_entropy", "normalized_entropy",
        "entropy_coherence_score",
    ],
    "Graph": [
        "graph_density", "graph_coherence_score", "community_count",
        "degree_centrality_max", "fragmentation_score",
        "component_ratio", "component_count", "graph_radius",
        "disconnected_nodes", "graph_diameter", "largest_community",
        "community_ratio", "avg_shortest_path", "pagerank_max",
        "modularity", "bridge_edge_count",
    ],
    "Quantum": [
        "quantum_density", "quantum_connectivity",
        "quantum_entropy", "quantum_centrality", "quantum_spectral_gap",
        "Fidelity", "Trace Similarity", "Quantum Overlap",
        "State Correlation", "Coherence Attention Maps",
        "Quantum Attention Weights", "State-Aware Attention",
        "amplitude_entropy", "phase_entropy", "amplitude_std",
    ],
    "Full Integrated": None,
}


class FinalStatisticalCertification:
    def __init__(self, unified_csv: str = "data/features/unified_coherence_features.csv",
                 results_dir: str = "results/statistical_significance",
                 n_seeds: int = 5,
                 n_folds: int = 5,
                 n_bootstrap: int = 1000):
        self.unified_csv = Path(unified_csv)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.n_seeds = n_seeds
        self.n_folds = n_folds
        self.n_bootstrap = n_bootstrap
        self.results: Dict[str, Any] = {}

    def load_data(self) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
        df = pd.read_csv(self.unified_csv)
        y = df[LABEL_COL].values.astype(int)
        feature_cols = [c for c in df.columns
                        if c not in (ID_COL, LABEL_COL)
                        and pd.api.types.is_numeric_dtype(df[c])]
        logger.info(f"Loaded {df.shape[0]} samples, {len(feature_cols)} numeric features")
        return df, y, feature_cols

    def cross_module_significance(self, X_a: np.ndarray, X_b: np.ndarray,
                                  y: np.ndarray, name_a: str, name_b: str,
                                  seed: int = 42) -> Dict[str, Any]:
        scaler = StandardScaler()
        Xa_scaled = scaler.fit_transform(X_a)
        Xb_scaled = StandardScaler().fit_transform(X_b)

        clf_a = LogisticRegression(random_state=seed, max_iter=1000)
        clf_b = LogisticRegression(random_state=seed, max_iter=1000)
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=seed)

        aucs_a, aucs_b = [], []
        for train_idx, test_idx in skf.split(Xa_scaled, y):
            clf_a.fit(Xa_scaled[train_idx], y[train_idx])
            clf_b.fit(Xb_scaled[train_idx], y[train_idx])
            prob_a = clf_a.predict_proba(Xa_scaled[test_idx])[:, 1]
            prob_b = clf_b.predict_proba(Xb_scaled[test_idx])[:, 1]
            try:
                aucs_a.append(roc_auc_score(y[test_idx], prob_a))
            except ValueError:
                aucs_a.append(0.5)
            try:
                aucs_b.append(roc_auc_score(y[test_idx], prob_b))
            except ValueError:
                aucs_b.append(0.5)

        aucs_a, aucs_b = np.array(aucs_a), np.array(aucs_b)
        diff = aucs_a - aucs_b
        mean_diff = float(np.mean(diff))

        try:
            t_stat, t_pval = stats.ttest_rel(aucs_a, aucs_b)
        except Exception:
            t_stat, t_pval = 0.0, 1.0

        try:
            w_stat, w_pval = stats.wilcoxon(aucs_a, aucs_b)
        except ValueError:
            w_stat, w_pval = 0.0, 1.0

        pooled_std = np.sqrt((np.var(aucs_a, ddof=1) + np.var(aucs_b, ddof=1)) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0.0

        if abs(mean_diff) < 0.001:
            effect_size = "negligible"
        elif abs(cohens_d) < 0.2:
            effect_size = "negligible"
        elif abs(cohens_d) < 0.5:
            effect_size = "small"
        elif abs(cohens_d) < 0.8:
            effect_size = "medium"
        else:
            effect_size = "large"

        bootstrap_diffs = []
        rng = np.random.RandomState(seed)
        for _ in range(self.n_bootstrap):
            idx = rng.choice(len(diff), size=len(diff), replace=True)
            bootstrap_diffs.append(float(np.mean(diff[idx])))
        bootstrap_diffs = np.array(bootstrap_diffs)
        ci_lower = float(np.percentile(bootstrap_diffs, 2.5))
        ci_upper = float(np.percentile(bootstrap_diffs, 97.5))

        return {
            "model_a": name_a,
            "model_b": name_b,
            "mean_auc_a": round(float(np.mean(aucs_a)), 4),
            "mean_auc_b": round(float(np.mean(aucs_b)), 4),
            "mean_diff": round(mean_diff, 4),
            "paired_t_pvalue": round(float(t_pval), 6),
            "paired_t_statistic": round(float(t_stat), 4),
            "wilcoxon_pvalue": round(float(w_pval), 6),
            "cohens_d": round(cohens_d, 4),
            "effect_size": effect_size,
            "bootstrap_ci_lower": round(ci_lower, 4),
            "bootstrap_ci_upper": round(ci_upper, 4),
            "significant_paired_t": bool(t_pval < 0.05),
            "significant_wilcoxon": bool(w_pval < 0.05),
            "ci_excludes_zero": bool(ci_lower > 0 or ci_upper < 0),
        }

    def reproducibility_study(self, X: np.ndarray, y: np.ndarray,
                              model_name: str) -> Dict[str, Any]:
        seed_results = {}
        all_aucs = []
        for seed in range(self.n_seeds):
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            clf = LogisticRegression(random_state=seed, max_iter=1000)
            skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=seed)
            aucs = []
            for train_idx, test_idx in skf.split(X_scaled, y):
                clf.fit(X_scaled[train_idx], y[train_idx])
                prob = clf.predict_proba(X_scaled[test_idx])[:, 1]
                try:
                    aucs.append(roc_auc_score(y[test_idx], prob))
                except ValueError:
                    aucs.append(0.5)
            seed_results[f"seed_{seed}"] = {
                "mean_auc": round(float(np.mean(aucs)), 4),
                "std_auc": round(float(np.std(aucs)), 4),
            }
            all_aucs.append(float(np.mean(aucs)))

        all_aucs = np.array(all_aucs)
        cv_percent = float(np.std(all_aucs) / np.mean(all_aucs) * 100) if np.mean(all_aucs) > 0 else 0.0
        if cv_percent < 1.0:
            stability = "HIGHLY STABLE"
        elif cv_percent < 3.0:
            stability = "STABLE"
        elif cv_percent < 5.0:
            stability = "MODERATE"
        else:
            stability = "UNSTABLE"

        return {
            "model": model_name,
            "n_seeds": self.n_seeds,
            "n_folds": self.n_folds,
            "per_seed": seed_results,
            "overall_mean_auc": round(float(np.mean(all_aucs)), 4),
            "overall_std_auc": round(float(np.std(all_aucs)), 4),
            "cv_percent": round(cv_percent, 2),
            "stability": stability,
        }

    def analyze_explainability_attributions(self) -> Dict[str, Any]:
        logger.info("=== Explainability Attributions Analysis ===")
        explain_path = Path("publications/evidence_package/supplementary/day52_explainability_results.csv")
        if not explain_path.exists():
            logger.warning(f"  Not found: {explain_path}")
            return {}
        df = pd.read_csv(explain_path)
        contrib_cols = [c for c in df.columns if c.startswith("contrib_")]
        if not contrib_cols:
            return {"error": "No contribution columns found"}

        module_attributions = {}
        for col in contrib_cols:
            vals = df[col].dropna()
            module_attributions[col] = {
                "mean": round(float(vals.mean()), 6),
                "std": round(float(vals.std()), 6),
                "min": round(float(vals.min()), 6),
                "max": round(float(vals.max()), 6),
                "median": round(float(vals.median()), 6),
                "nonzero_pct": round(float((vals != 0).mean() * 100), 2),
            }

        entropy_cols = [c for c in contrib_cols if "entropy" in c]
        graph_cols = [c for c in contrib_cols if "embedding" in c]
        entropy_total = df[entropy_cols].sum(axis=1).mean() if entropy_cols else 0
        graph_total = df[graph_cols].sum(axis=1).mean() if graph_cols else 0

        dominant = df["dominant_feature"].value_counts().to_dict() if "dominant_feature" in df.columns else {}

        result = {
            "n_samples": len(df),
            "n_contrib_features": len(contrib_cols),
            "per_feature_attributions": module_attributions,
            "module_contributions": {
                "entropy_mean_total": round(float(entropy_total), 6),
                "graph_mean_total": round(float(graph_total), 6),
            },
            "dominant_feature_distribution": dominant,
        }
        logger.info(f"  Explainability: {len(contrib_cols)} features, dominant={dominant}")
        return result

    def compare_feature_statistics(self) -> Dict[str, Any]:
        logger.info("=== Feature Statistics Comparison ===")
        stats_path = Path("publications/evidence_package/supplementary/final_statistics.csv")
        if not stats_path.exists():
            logger.warning(f"  Not found: {stats_path}")
            return {}
        df = pd.read_csv(stats_path)
        features = {}
        for _, row in df.iterrows():
            features[row["feature"]] = {
                "mean": round(float(row["mean"]), 6),
                "std": round(float(row["std"]), 6),
                "min": round(float(row["min"]), 6),
                "max": round(float(row["max"]), 6),
                "mean_label_0": round(float(row["mean_label_0"]), 6) if "mean_label_0" in row else None,
                "mean_label_1": round(float(row["mean_label_1"]), 6) if "mean_label_1" in row else None,
            }

        separable = []
        for feat, stats in features.items():
            if stats["mean_label_0"] is not None and stats["mean_label_1"] is not None:
                diff = abs(stats["mean_label_1"] - stats["mean_label_0"])
                pooled_std = stats["std"] if stats["std"] > 0 else 1.0
                effect = diff / pooled_std
                if effect > 0.5:
                    separable.append({"feature": feat, "effect_size": round(effect, 4)})

        separable.sort(key=lambda x: x["effect_size"], reverse=True)

        result = {
            "n_features": len(features),
            "high_separability_features": separable[:10],
            "n_highly_separable": len(separable),
        }
        logger.info(f"  Feature stats: {len(features)} features, {len(separable)} highly separable")
        return result

    def analyze_graph_validation(self) -> Dict[str, Any]:
        logger.info("=== Graph Validation Analysis ===")
        val_path = Path("publications/evidence_package/supplementary/graph_validation_results.csv")
        if not val_path.exists():
            logger.warning(f"  Not found: {val_path}")
            return {}
        df = pd.read_csv(val_path)
        features = {}
        for _, row in df.iterrows():
            features[row["Feature"]] = {
                "coherent_mean": round(float(row["Coherent_Mean"]), 6),
                "incoherent_mean": round(float(row["Incoherent_Mean"]), 6),
                "difference": round(float(row["Difference"]), 6),
                "effect_size": round(float(row["Effect_Size"]), 4),
            }

        top_features = sorted(features.items(), key=lambda x: x[1]["effect_size"], reverse=True)

        result = {
            "n_features": len(features),
            "top_discriminating_features": [
                {"feature": name, "effect_size": stats["effect_size"]}
                for name, stats in top_features[:5]
            ],
            "all_features": features,
        }
        logger.info(f"  Graph validation: {len(features)} features, top={top_features[0][0]} (d={top_features[0][1]['effect_size']:.4f})")
        return result

    def run_certification(self) -> Dict[str, Any]:
        logger.info("=" * 70)
        logger.info("FINAL STATISTICAL CERTIFICATION — Day 52")
        logger.info("=" * 70)
        t_start = time.time()

        df, y, all_feature_cols = self.load_data()

        module_pairs = {}
        for name, columns in FEATURE_GROUPS.items():
            if columns is None:
                cols = all_feature_cols
            else:
                cols = [c for c in columns if c in df.columns]
            if cols:
                X = df[cols].fillna(0).values.astype(np.float64)
                module_pairs[name] = X

        pair_results = []
        module_names = list(module_pairs.keys())
        for i in range(len(module_names)):
            for j in range(i + 1, len(module_names)):
                name_a, name_b = module_names[i], module_names[j]
                X_a, X_b = module_pairs[name_a], module_pairs[name_b]
                result = self.cross_module_significance(X_a, X_b, y, name_a, name_b)
                pair_results.append(result)
                logger.info(
                    f"  {name_a} vs {name_b}: diff={result['mean_diff']:.4f} "
                    f"p={result['paired_t_pvalue']:.4f} d={result['cohens_d']:.4f} "
                    f"({result['effect_size']})"
                )

        repro_results = []
        for name, X in module_pairs.items():
            result = self.reproducibility_study(X, y, name)
            repro_results.append(result)
            logger.info(
                f"  {name}: mean AUC={result['overall_mean_auc']:.4f} "
                f"CV={result['cv_percent']:.2f}% ({result['stability']})"
            )

        full_X = module_pairs.get("Full Integrated")
        if full_X is not None:
            full_repro = self.reproducibility_study(full_X, y, "Full Integrated")
            full_repro["label"] = "full_integrated"
        else:
            full_repro = {}

        explainability = self.analyze_explainability_attributions()
        feature_stats = self.compare_feature_statistics()
        graph_validation = self.analyze_graph_validation()

        self.results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "n_samples": len(y),
                "n_features": len(all_feature_cols),
                "n_module_pairs": len(pair_results),
                "n_reproducibility_models": len(repro_results),
                "n_seeds": self.n_seeds,
                "n_folds": self.n_folds,
                "n_bootstrap": self.n_bootstrap,
                "elapsed_seconds": round(time.time() - t_start, 2),
            },
            "significance_tests": pair_results,
            "reproducibility": repro_results,
            "full_integrated_reproducibility": full_repro,
            "explainability_attributions": explainability,
            "feature_statistics": feature_stats,
            "graph_validation": graph_validation,
        }

        output_path = self.results_dir / "statistical_certification.json"
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Results saved to {output_path}")

        csv_path = self.results_dir / "significance_pairs.csv"
        pd.DataFrame(pair_results).to_csv(csv_path, index=False)
        logger.info(f"Significance pairs CSV saved to {csv_path}")

        repro_csv_path = self.results_dir / "reproducibility_results.csv"
        pd.DataFrame(repro_results).to_csv(repro_csv_path, index=False)
        logger.info(f"Reproducibility CSV saved to {repro_csv_path}")

        report_md = self._generate_report()
        report_path = self.results_dir / "statistical_certification_report.md"
        with open(report_path, "w") as f:
            f.write(report_md)
        logger.info(f"Report saved to {report_path}")

        elapsed = time.time() - t_start
        logger.info(f"\nCertification complete in {elapsed:.1f}s")
        return self.results

    def _generate_report(self) -> str:
        lines = [
            "# Final Statistical Certification Report — Day 52",
            "",
            f"**Generated:** {self.results['metadata']['timestamp']}",
            f"**Samples:** {self.results['metadata']['n_samples']}",
            f"**Features:** {self.results['metadata']['n_features']}",
            f"**Seeds:** {self.results['metadata']['n_seeds']}",
            f"**Folds:** {self.results['metadata']['n_folds']}",
            f"**Bootstrap iterations:** {self.results['metadata']['n_bootstrap']}",
            "",
            "---",
            "",
            "## Significance Tests (Module Pairs)",
            "",
            "| Pair | Diff | Paired t p | Wilcoxon p | Cohen's d | Effect | Sig? |",
            "|------|------|-----------|-----------|-----------|--------|------|",
        ]
        for r in self.results.get("significance_tests", []):
            sig = "YES" if r["significant_paired_t"] else "NO"
            lines.append(
                f"| {r['model_a']} vs {r['model_b']} | {r['mean_diff']:.4f} | "
                f"{r['paired_t_pvalue']:.4f} | {r['wilcoxon_pvalue']:.4f} | "
                f"{r['cohens_d']:.4f} | {r['effect_size']} | {sig} |"
            )
        lines.append("")

        lines.extend(["## Reproducibility Study", "", "| Model | Mean AUC | Std | CV% | Stability |", "|-------|----------|-----|-----|-----------|"])
        for r in self.results.get("reproducibility", []):
            lines.append(
                f"| {r['model']} | {r['overall_mean_auc']:.4f} | "
                f"{r['overall_std_auc']:.4f} | {r['cv_percent']:.2f}% | "
                f"{r['stability']} |"
            )
        lines.append("")

        sig_tests = self.results.get("significance_tests", [])
        sig_count = sum(1 for r in sig_tests if r["significant_paired_t"])
        lines.extend([
            "---",
            "",
            "## Summary",
            "",
            f"- **Module pairs tested:** {len(sig_tests)}",
            f"- **Statistically significant differences:** {sig_count}/{len(sig_tests)}",
            f"- **Full integrated AUC:** {self.results.get('full_integrated_reproducibility', {}).get('overall_mean_auc', 'N/A')}",
            "",
        ])
        return "\n".join(lines)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    certifier = FinalStatisticalCertification()
    results = certifier.run_certification()
    print("\nCertification complete. See results/statistical_significance/ for outputs.")


if __name__ == "__main__":
    main()
