"""
Architecture Validation Module — Day 50
Validates the complete integrated Quantum Multi-Sentence Coherence
Modeling architecture using existing data artifacts.

Checks performed:
1. Feature synchronization across all 8 modules
2. Interface consistency (column names/types)
3. Inference pipeline correctness
4. Runtime stability benchmarks
5. Module compatibility matrix
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


MODULE_DEFINITIONS = {
    "baseline": {
        "expected_columns": ["coherence_score", "neighbor_score", "n_shifts"],
        "description": "Baseline interaction features (sentence encoding + interaction)",
    },
    "entropy": {
        "expected_columns": [
            "von_neumann_entropy", "interaction_entropy",
            "structural_entropy", "normalized_entropy",
            "entropy_coherence_score",
        ],
        "description": "Entropy framework (5 features)",
    },
    "quantum_graph": {
        "expected_columns": [
            "quantum_density", "quantum_connectivity",
            "quantum_entropy", "quantum_centrality",
            "quantum_spectral_gap",
        ],
        "description": "Quantum graph features (5 features)",
    },
    "quantum_state": {
        "expected_columns": [
            "amplitude_0", "amplitude_1", "amplitude_2", "amplitude_3",
            "amplitude_4", "amplitude_5", "amplitude_6", "amplitude_7",
            "phase_0", "phase_1", "phase_2", "phase_3",
            "phase_4", "phase_5", "phase_6", "phase_7",
            "amplitude_entropy", "phase_entropy", "amplitude_std",
        ],
        "description": "Quantum state representation (19 features)",
    },
    "quantum_attention": {
        "expected_columns": [
            "Fidelity", "Trace Similarity", "Quantum Overlap",
            "State Correlation", "Coherence Attention Maps",
            "Quantum Attention Weights", "State-Aware Attention",
        ],
        "description": "Quantum attention mechanism (7 features)",
    },
    "propagation": {
        "expected_columns": [
            "Coherence Flow", "Information Transport", "State Diffusion",
        ],
        "description": "Quantum propagation (3 features)",
    },
    "graph_structural": {
        "expected_columns": [
            "graph_density", "graph_coherence_score", "community_count",
            "degree_centrality_max", "fragmentation_score",
            "component_ratio", "component_count", "graph_radius",
            "disconnected_nodes", "graph_diameter", "largest_community",
            "community_ratio", "avg_shortest_path", "pagerank_max",
            "modularity", "bridge_edge_count",
        ],
        "description": "Graph structural features (16 features)",
    },
    "graph_embeddings": {
        "expected_columns": [f"embedding_{i}" for i in range(1, 17)],
        "description": "Graph embedding features (16 features)",
    },
    "interaction": {
        "expected_columns": [
            "interaction_strength_score", "entanglement_separation_score",
            "quantum_entropy_alignment", "entanglement_coherence_ratio",
            "spectral_entanglement_index",
        ],
        "description": "Learned entanglement features (5 features)",
    },
    "mlp_fusion": {
        "expected_columns": [
            "mlp_coherence_prob", "mlp_coherence_score",
            "mlp_attention_weighted_score",
            "fusion_top1_phase_7", "fusion_top2_amplitude_3",
            "fusion_top3_amplitude_std", "fusion_top4_amplitude_0",
            "fusion_top5_phase_4", "fusion_top6_amplitude_5",
            "fusion_top7_amplitude_entropy", "fusion_top8_quantum_entropy",
        ],
        "description": "MLP entropy-quantum fusion layer (11 features)",
    },
    "attention_fusion": {
        "expected_columns": [
            "attn_entropy_score", "attn_quantum_graph_score",
            "attn_quantum_state_score", "attn_quantum_attention_score",
            "attn_quantum_similarity_score", "attn_propagation_score",
            "attn_learned_score", "entropy_attention_score",
            "quantum_attention_score", "cross_group_attention_score",
        ],
        "description": "Fusion attention framework (10 features)",
    },
    "reliability": {
        "expected_columns": [
            "ts_coherence_prob", "reliability_weight", "reliability_score",
        ],
        "description": "Reliability-aware prediction (3 features)",
    },
    "unified_output": {
        "expected_columns": [
            "raw_coherence_prob", "confidence",
            "unified_mlp_prob", "unified_prediction",
        ],
        "description": "Unified output predictions (4 features)",
    },
}

EXPECTED_LABEL_COL = "label"
EXPECTED_ID_COL = "story_id"


class ArchitectureValidator:
    """
    Validates the complete integrated architecture by checking:
    - Feature synchronization (all expected columns present)
    - Interface consistency (dtypes, NaN rates, value ranges)
    - Module compatibility (data flow between modules)
    - Inference pipeline correctness (sample trace)
    - Runtime stability (timing)
    """

    def __init__(self, unified_csv: str = "data/features/unified_coherence_features.csv",
                 feature_csvs: Optional[Dict[str, str]] = None,
                 results_dir: str = "results/architecture_integration",
                 random_state: int = 42):
        self.unified_csv = Path(unified_csv)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state

        self.feature_csvs = feature_csvs or {
            "entropy_quantum_fusion": "publications/evidence_package/results/entropy_quantum_fusion_features.csv",
            "fusion_attention": "data/features/fusion_attention_features.csv",
            "reliability": "data/features/reliability_predictions.csv",
            "bhaskar": "data/features/bhaskar_graph_features_v2.csv",
            "graph": "data/features/graph_features.csv",
        }

        self.results: Dict[str, Any] = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "unified_csv": str(self.unified_csv),
                "modules_validated": 0,
                "total_checks": 0,
                "passed_checks": 0,
                "failed_checks": 0,
            },
            "module_validation": {},
            "interface_validation": {},
            "pipeline_validation": {},
            "runtime_benchmarks": {},
            "compatibility_matrix": {},
        }

    def load_unified_features(self) -> pd.DataFrame:
        if not self.unified_csv.exists():
            raise FileNotFoundError(f"Unified features not found: {self.unified_csv}")
        df = pd.read_csv(self.unified_csv)
        logger.info(f"Loaded unified features: {df.shape[0]} samples, {df.shape[1]} columns")
        return df

    def validate_feature_synchronization(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Feature Synchronization Validation ===")
        report = {"modules": {}, "summary": {}}
        all_expected = set()
        all_found = set(df.columns)

        for module_name, module_def in MODULE_DEFINITIONS.items():
            expected = module_def["expected_columns"]
            missing = [c for c in expected if c not in all_found]
            present = [c for c in expected if c in all_found]
            all_expected.update(expected)

            report["modules"][module_name] = {
                "expected": len(expected),
                "present": len(present),
                "missing": missing,
                "missing_count": len(missing),
                "status": "PASS" if not missing else f"FAIL ({len(missing)} missing)",
                "description": module_def["description"],
            }
            self.results["metadata"]["total_checks"] += 1
            if not missing:
                self.results["metadata"]["passed_checks"] += 1
            else:
                self.results["metadata"]["failed_checks"] += 1

        extra = all_found - all_expected - {EXPECTED_ID_COL, EXPECTED_LABEL_COL}
        report["summary"] = {
            "total_expected": len(all_expected),
            "total_present": len(all_expected - set().union(
                *[m["missing"] for m in report["modules"].values()]
            )),
            "extra_columns": sorted(extra),
            "extra_count": len(extra),
            "modules_with_missing": [
                m for m, v in report["modules"].items() if v["missing_count"] > 0
            ],
        }
        self.results["metadata"]["modules_validated"] = sum(
            1 for v in report["modules"].values() if v["missing_count"] == 0
        )
        self.results["module_validation"] = report
        return report

    def validate_interface_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Interface Consistency Validation ===")
        report = {"column_stats": {}, "issues": []}
        feature_cols = [c for c in df.columns if c not in (EXPECTED_ID_COL, EXPECTED_LABEL_COL)]

        for col in feature_cols:
            if col not in df.columns:
                continue
            nan_rate = float(df[col].isna().mean())
            dtype = str(df[col].dtype)
            try:
                stats = {
                    "dtype": dtype,
                    "nan_rate": round(nan_rate, 6),
                    "mean": round(float(df[col].mean()), 4) if pd.api.types.is_numeric_dtype(df[col]) else None,
                    "std": round(float(df[col].std()), 4) if pd.api.types.is_numeric_dtype(df[col]) else None,
                    "min": round(float(df[col].min()), 4) if pd.api.types.is_numeric_dtype(df[col]) else None,
                    "max": round(float(df[col].max()), 4) if pd.api.types.is_numeric_dtype(df[col]) else None,
                    "unique": int(df[col].nunique()),
                }
                if nan_rate > 0.1:
                    report["issues"].append(f"HIGH NaN: {col} ({nan_rate:.1%})")
                if pd.api.types.is_numeric_dtype(df[col]):
                    vals = df[col].dropna()
                    if len(vals) > 0:
                        iqr = float(vals.quantile(0.75) - vals.quantile(0.25))
                        if iqr > 0 and ((float(vals.min()) < vals.quantile(0.25) - 5 * iqr) or
                                         (float(vals.max()) > vals.quantile(0.75) + 5 * iqr)):
                            report["issues"].append(f"OUTLIERS: {col} (IQR range exceeded)")
                report["column_stats"][col] = stats
            except Exception as e:
                report["issues"].append(f"ERROR analyzing {col}: {e}")

        report["summary"] = {
            "total_columns": len(feature_cols),
            "numeric_columns": sum(1 for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])),
            "high_nan_columns": len([i for i in report["issues"] if i.startswith("HIGH NaN")]),
            "outlier_columns": len([i for i in report["issues"] if i.startswith("OUTLIERS")]),
            "issues": report["issues"],
        }
        self.results["interface_validation"] = report
        return report

    def validate_inference_pipeline(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Inference Pipeline Correctness ===")
        report = {"samples": {}, "model_performance": {}, "pipeline_trace": {}}
        if EXPECTED_LABEL_COL not in df.columns:
            report["error"] = "No label column found"
            self.results["pipeline_validation"] = report
            return report

        y = df[EXPECTED_LABEL_COL].values.astype(int)
        feature_cols = [c for c in df.columns
                        if c not in (EXPECTED_ID_COL, EXPECTED_LABEL_COL)
                        and pd.api.types.is_numeric_dtype(df[c])]
        X = df[feature_cols].fillna(0).values.astype(np.float64)

        sample_results = []
        for i in [0, 100, 500, 999]:
            if i < len(df):
                sample_results.append({
                    "index": i,
                    "story_id": str(df.iloc[i].get(EXPECTED_ID_COL, f"sample_{i}")),
                    "label": int(y[i]),
                    "feature_count": len(feature_cols),
                    "feature_mean": round(float(X[i].mean()), 4),
                    "feature_std": round(float(X[i].std()), 4),
                    "has_nan": bool(np.any(np.isnan(X[i]))),
                })
        report["samples"] = sample_results

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        lr = LogisticRegression(random_state=self.random_state, max_iter=1000)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        aucs, f1s, accs = [], [], []
        for train_idx, test_idx in skf.split(X_scaled, y):
            lr.fit(X_scaled[train_idx], y[train_idx])
            y_pred = lr.predict(X_scaled[test_idx])
            y_prob = lr.predict_proba(X_scaled[test_idx])[:, 1]
            try:
                aucs.append(float(roc_auc_score(y[test_idx], y_prob)))
            except ValueError:
                aucs.append(0.0)
            f1s.append(float(f1_score(y[test_idx], y_pred)))
            accs.append(float(accuracy_score(y[test_idx], y_pred)))
        report["model_performance"] = {
            "cv_folds": 5,
            "mean_auc": round(float(np.mean(aucs)), 4),
            "std_auc": round(float(np.std(aucs)), 4),
            "mean_f1": round(float(np.mean(f1s)), 4),
            "std_f1": round(float(np.std(f1s)), 4),
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "std_accuracy": round(float(np.std(accs)), 4),
            "n_samples": len(y),
            "n_features": len(feature_cols),
            "label_distribution": {
                "coherent": int(y.sum()),
                "incoherent": int(len(y) - y.sum()),
            },
        }

        pipeline_trace = {
            "stage_1_input": {"samples": len(df), "features": len(feature_cols)},
            "stage_2_scaling": {"method": "StandardScaler", "output_shape": list(X_scaled.shape)},
            "stage_3_model": {"algorithm": "LogisticRegression", "max_iter": 1000},
            "stage_4_output": {"predictions_shape": list(y_pred.shape), "probabilities_shape": list(y_prob.shape)},
            "pipeline_status": "COMPLETE",
        }
        report["pipeline_trace"] = pipeline_trace

        passed = report["model_performance"]["mean_auc"] > 0.5
        self.results["metadata"]["total_checks"] += 1
        if passed:
            self.results["metadata"]["passed_checks"] += 1
        else:
            self.results["metadata"]["failed_checks"] += 1

        self.results["pipeline_validation"] = report
        return report

    def validate_runtime_stability(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Runtime Stability Benchmarks ===")
        report = {"benchmarks": {}}
        feature_cols = [c for c in df.columns
                        if c not in (EXPECTED_ID_COL, EXPECTED_LABEL_COL)
                        and pd.api.types.is_numeric_dtype(df[c])]
        X = df[feature_cols].fillna(0).values.astype(np.float64)

        times = []
        for run in range(3):
            start = time.time()
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            lr = LogisticRegression(random_state=self.random_state, max_iter=1000)
            lr.fit(X_scaled, df[EXPECTED_LABEL_COL].values.astype(int))
            _ = lr.predict(X_scaled)
            elapsed = time.time() - start
            times.append(elapsed)

        report["benchmarks"] = {
            "fit_predict_full_data": {
                "runs": 3,
                "mean_seconds": round(float(np.mean(times)), 4),
                "std_seconds": round(float(np.std(times)), 4),
                "min_seconds": round(float(min(times)), 4),
                "max_seconds": round(float(max(times)), 4),
                "n_samples": len(df),
                "n_features": len(feature_cols),
            },
            "per_sample_us": round(float(np.mean(times) / len(df) * 1e6), 2),
            "stability": "STABLE" if float(np.std(times)) / float(np.mean(times)) < 0.1 else "UNSTABLE",
        }
        self.results["runtime_benchmarks"] = report
        return report

    def validate_module_compatibility(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Module Compatibility Matrix ===")
        report = {"matrix": {}, "cross_module_correlations": {}}
        module_groups = {}
        for module_name, module_def in MODULE_DEFINITIONS.items():
            cols = [c for c in module_def["expected_columns"] if c in df.columns]
            if cols:
                module_groups[module_name] = cols

        module_names = sorted(module_groups.keys())
        for m1 in module_names:
            for m2 in module_names:
                if m1 == m2:
                    continue
                key = f"{m1}_vs_{m2}"
                cols1 = module_groups[m1]
                cols2 = module_groups[m2]
                mean1 = df[cols1].mean(axis=1)
                mean2 = df[cols2].mean(axis=1)
                try:
                    corr = float(mean1.corr(mean2))
                except Exception:
                    corr = 0.0
                report["cross_module_correlations"][key] = round(corr, 4)

        high_corr = {
            k: v for k, v in report["cross_module_correlations"].items()
            if abs(v) > 0.8 and k.split("_vs_")[0] != k.split("_vs_")[1]
        }
        report["matrix"] = {
            "modules_compared": len(module_names),
            "high_correlation_pairs": len(high_corr),
            "high_correlation_details": high_corr,
            "modules_used": module_names,
        }
        self.results["compatibility_matrix"] = report
        return report

    def validate_external_system_report(self) -> Dict[str, Any]:
        logger.info("=== Shubhanshu System Report Validation ===")
        report = {"status": "SKIPPED", "details": {}}
        sys_path = self.results_dir / "day50_system_report.json"
        if not sys_path.exists():
            report["status"] = "FILE_NOT_FOUND"
            report["details"]["path"] = str(sys_path)
            self.results["external_system_report"] = report
            return report

        with open(sys_path) as f:
            data = json.load(f)

        checks = {}
        checks["system_name"] = {"value": data.get("system"), "expected": "final_coherence_system.py"}
        checks["configuration"] = {"value": data.get("configuration"), "expected": "Entropy + Graph (Best, Day 48)"}
        checks["n_features"] = {"value": data.get("n_features"), "expected": 21}
        checks["model"] = {"value": data.get("model"), "expected": "LogisticRegression"}
        checks["n_samples"] = {"value": data.get("n_samples"), "expected": 1000}

        metrics = data.get("metrics", {})
        checks["auc"] = {"value": metrics.get("auc"), "threshold": 0.99}
        checks["accuracy"] = {"value": metrics.get("accuracy"), "threshold": 0.99}

        pipeline_stages = data.get("pipeline_stages", [])
        checks["pipeline_stages_count"] = {"value": len(pipeline_stages), "expected": 8}

        passed = 0
        total = 0
        for check_name, check_data in checks.items():
            total += 1
            if "expected" in check_data:
                if check_data["value"] == check_data["expected"]:
                    passed += 1
                    checks[check_name]["status"] = "PASS"
                else:
                    checks[check_name]["status"] = "FAIL"
            elif "threshold" in check_data:
                if check_data["value"] is not None and check_data["value"] >= check_data["threshold"]:
                    passed += 1
                    checks[check_name]["status"] = "PASS"
                else:
                    checks[check_name]["status"] = "FAIL"

        report = {
            "status": "PASS" if passed == total else f"PARTIAL ({passed}/{total})",
            "checks": checks,
            "passed": passed,
            "total": total,
            "known_limitations": data.get("known_limitations", []),
            "features": data.get("features", []),
        }
        self.results["metadata"]["total_checks"] += total
        self.results["metadata"]["passed_checks"] += passed
        self.results["metadata"]["failed_checks"] += (total - passed)
        self.results["external_system_report"] = report
        return report

    def validate_external_predictions(self, unified_df: pd.DataFrame) -> Dict[str, Any]:
        logger.info("=== Shubhanshu Predictions Validation ===")
        report = {"status": "SKIPPED", "details": {}}
        pred_path = self.results_dir / "day50_full_predictions.csv"
        if not pred_path.exists():
            report["status"] = "FILE_NOT_FOUND"
            report["details"]["path"] = str(pred_path)
            self.results["external_predictions"] = report
            return report

        pred_df = pd.read_csv(pred_path)
        checks = {}

        checks["row_count"] = {"value": len(pred_df), "expected": len(unified_df)}
        checks["row_count"]["status"] = "PASS" if len(pred_df) == len(unified_df) else "FAIL"

        expected_cols = ["story_id", "true_label", "predicted_label", "coherence_prob", "confidence", "correct"]
        checks["columns"] = {"value": list(pred_df.columns), "expected": expected_cols}
        checks["columns"]["status"] = "PASS" if list(pred_df.columns) == expected_cols else "FAIL"

        unified_ids = set(unified_df[EXPECTED_ID_COL].astype(str))
        pred_ids = set(pred_df["story_id"].astype(str))
        overlap = len(unified_ids & pred_ids)
        checks["story_id_overlap"] = {"value": overlap, "expected": len(unified_df)}
        checks["story_id_overlap"]["status"] = "PASS" if overlap == len(unified_df) else "FAIL"

        unified_labels = unified_df[EXPECTED_LABEL_COL].values
        pred_labels = pred_df["true_label"].values
        label_match = np.array_equal(unified_labels, pred_labels)
        checks["label_consistency"] = {"value": label_match, "expected": True}
        checks["label_consistency"]["status"] = "PASS" if label_match else "FAIL"

        auc_val = None
        try:
            auc_val = roc_auc_score(pred_df["true_label"], pred_df["coherence_prob"])
        except Exception:
            pass
        checks["auc"] = {"value": round(auc_val, 4) if auc_val else None, "threshold": 0.99}
        checks["auc"]["status"] = "PASS" if auc_val and auc_val >= 0.99 else "FAIL"

        acc_val = float(pred_df["correct"].mean())
        checks["accuracy"] = {"value": round(acc_val, 4), "threshold": 0.99}
        checks["accuracy"]["status"] = "PASS" if acc_val >= 0.99 else "FAIL"

        passed = sum(1 for c in checks.values() if c.get("status") == "PASS")
        total = len(checks)

        report = {
            "status": "PASS" if passed == total else f"PARTIAL ({passed}/{total})",
            "checks": checks,
            "passed": passed,
            "total": total,
        }
        self.results["metadata"]["total_checks"] += total
        self.results["metadata"]["passed_checks"] += passed
        self.results["metadata"]["failed_checks"] += (total - passed)
        self.results["external_predictions"] = report
        return report

    def validate_quantum_features(self) -> Dict[str, Any]:
        logger.info("=== Bhaskar Quantum Features Validation ===")
        report = {"status": "SKIPPED", "details": {}}
        bq_path = Path("data/features/unified_quantum_features.csv")
        if not bq_path.exists():
            report["status"] = "FILE_NOT_FOUND"
            report["details"]["path"] = str(bq_path)
            self.results["quantum_features_validation"] = report
            return report

        bq_df = pd.read_csv(bq_path)
        checks = {}

        checks["row_count"] = {"value": len(bq_df), "expected": 1000}
        checks["row_count"]["status"] = "PASS" if len(bq_df) == 1000 else "FAIL"

        checks["has_label"] = {"value": "label" in bq_df.columns, "expected": True}
        checks["has_label"]["status"] = "PASS" if "label" in bq_df.columns else "FAIL"

        checks["has_story_id"] = {"value": "story_id" in bq_df.columns, "expected": True}
        checks["has_story_id"]["status"] = "PASS" if "story_id" in bq_df.columns else "FAIL"

        bq_cols = set(bq_df.columns) - {"story_id", "label"}
        unified_cols = set(self.load_unified_features().columns) - {"story_id", "label"}
        overlap = bq_cols & unified_cols
        checks["feature_overlap"] = {"value": len(overlap), "total_bq": len(bq_cols), "total_unified": len(unified_cols)}
        checks["feature_overlap"]["status"] = "PASS" if len(overlap) > 0 else "FAIL"

        nan_rate = float(bq_df[list(bq_cols)].isna().mean().mean())
        checks["nan_rate"] = {"value": round(nan_rate, 6), "threshold": 0.05}
        checks["nan_rate"]["status"] = "PASS" if nan_rate < 0.05 else "FAIL"

        passed = sum(1 for c in checks.values() if c.get("status") == "PASS")
        total = len(checks)

        report = {
            "status": "PASS" if passed == total else f"PARTIAL ({passed}/{total})",
            "checks": checks,
            "passed": passed,
            "total": total,
            "n_features": len(bq_cols),
            "overlapping_features": sorted(overlap),
        }
        self.results["metadata"]["total_checks"] += total
        self.results["metadata"]["passed_checks"] += passed
        self.results["metadata"]["failed_checks"] += (total - passed)
        self.results["quantum_features_validation"] = report
        return report

    def validate_graph_topology_features(self) -> Dict[str, Any]:
        logger.info("=== Graph Topology Features Validation ===")
        report = {"status": "SKIPPED", "details": {}}
        gt_path = Path("data/features/graph_topology_features.csv")
        if not gt_path.exists():
            report["status"] = "FILE_NOT_FOUND"
            report["details"]["path"] = str(gt_path)
            self.results["graph_topology_validation"] = report
            return report

        gt_df = pd.read_csv(gt_path)
        checks = {}

        checks["row_count"] = {"value": len(gt_df), "expected": 1000}
        checks["row_count"]["status"] = "PASS" if len(gt_df) == 1000 else "FAIL"

        checks["has_story_id"] = {"value": "story_id" in gt_df.columns, "expected": True}
        checks["has_story_id"]["status"] = "PASS" if "story_id" in gt_df.columns else "FAIL"

        expected_cols = [
            "story_id", "community_count", "modularity", "largest_community",
            "community_ratio", "component_count", "disconnected_nodes",
            "bridge_node_count", "component_ratio", "fragmentation_score",
            "graph_diameter", "avg_shortest_path", "graph_radius",
            "avg_eccentricity", "bridge_edge_count",
        ]
        missing = [c for c in expected_cols if c not in gt_df.columns]
        checks["columns"] = {"expected": len(expected_cols), "present": len(expected_cols) - len(missing), "missing": missing}
        checks["columns"]["status"] = "PASS" if not missing else "FAIL"

        unified_ids = set(self.load_unified_features()[EXPECTED_ID_COL].astype(str))
        gt_ids = set(gt_df["story_id"].astype(str))
        overlap = len(unified_ids & gt_ids)
        checks["story_id_overlap"] = {"value": overlap, "expected": len(unified_ids)}
        checks["story_id_overlap"]["status"] = "PASS" if overlap == len(unified_ids) else "FAIL"

        nan_rate = float(gt_df[[c for c in gt_df.columns if c != "story_id"]].isna().mean().mean())
        checks["nan_rate"] = {"value": round(nan_rate, 6), "threshold": 0.05}
        checks["nan_rate"]["status"] = "PASS" if nan_rate < 0.05 else "FAIL"

        passed = sum(1 for c in checks.values() if c.get("status") == "PASS")
        total = len(checks)

        report = {
            "status": "PASS" if passed == total else f"PARTIAL ({passed}/{total})",
            "checks": checks,
            "passed": passed,
            "total": total,
            "n_features": len([c for c in gt_df.columns if c != "story_id"]),
        }
        self.results["metadata"]["total_checks"] += total
        self.results["metadata"]["passed_checks"] += passed
        self.results["metadata"]["failed_checks"] += (total - passed)
        self.results["graph_topology_validation"] = report
        return report

    def run_full_validation(self) -> Dict[str, Any]:
        logger.info("=" * 70)
        logger.info("ARCHITECTURE VALIDATION — Day 50")
        logger.info("=" * 70)
        t_start = time.time()

        df = self.load_unified_features()
        self.validate_feature_synchronization(df)
        self.validate_interface_consistency(df)
        self.validate_inference_pipeline(df)
        self.validate_runtime_stability(df)
        self.validate_module_compatibility(df)
        self.validate_external_system_report()
        self.validate_external_predictions(df)
        self.validate_quantum_features()
        self.validate_graph_topology_features()

        elapsed = time.time() - t_start
        self.results["metadata"]["elapsed_seconds"] = round(elapsed, 2)
        self.results["metadata"]["timestamp_end"] = datetime.now().isoformat()

        total = self.results["metadata"]["total_checks"]
        passed = self.results["metadata"]["passed_checks"]
        failed = self.results["metadata"]["failed_checks"]
        self.results["metadata"]["pass_rate"] = f"{passed}/{total}" if total > 0 else "N/A"

        output_path = self.results_dir / "day50_architecture_validation.json"
        with open(output_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Results saved to {output_path}")

        checklist = self._generate_checklist(df)
        checklist_path = self.results_dir / "integration_checklist.json"
        with open(checklist_path, "w") as f:
            json.dump(checklist, f, indent=2, default=str)
        logger.info(f"Checklist saved to {checklist_path}")

        report_md = self._generate_markdown_report()
        report_path = self.results_dir / "day50_architecture_validation_report.md"
        with open(report_path, "w") as f:
            f.write(report_md)
        logger.info(f"Report saved to {report_path}")

        logger.info(f"\nValidation complete: {passed}/{total} checks passed ({failed} failed)")
        logger.info(f"Modules validated: {self.results['metadata']['modules_validated']}")
        logger.info(f"Total time: {elapsed:.1f}s")

        return self.results

    def _generate_checklist(self, df: pd.DataFrame) -> Dict[str, Any]:
        checklist = {}
        feature_cols = [c for c in df.columns if c not in (EXPECTED_ID_COL, EXPECTED_LABEL_COL)]

        checklist["feature_files"] = {}
        for name, path in self.feature_csvs.items():
            p = Path(path)
            checklist["feature_files"][name] = {
                "path": str(p),
                "exists": p.exists(),
                "status": "OK" if p.exists() else "MISSING",
            }

        checklist["modules"] = {}
        for module_name, module_def in MODULE_DEFINITIONS.items():
            present = [c for c in module_def["expected_columns"] if c in df.columns]
            checklist["modules"][module_name] = {
                "expected_columns": len(module_def["expected_columns"]),
                "present_columns": len(present),
                "status": "PASS" if len(present) == len(module_def["expected_columns"]) else "PARTIAL",
            }

        checklist["data_quality"] = {
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "nan_rate_overall": round(float(df[feature_cols].isna().mean().mean()), 6),
            "label_column_present": EXPECTED_LABEL_COL in df.columns,
            "id_column_present": EXPECTED_ID_COL in df.columns,
        }

        checklist["model_performance"] = self.results.get("pipeline_validation", {}).get("model_performance", {})
        checklist["overall_status"] = (
            "PASS"
            if checklist["data_quality"]["nan_rate_overall"] < 0.05
            else "WARNING"
        )
        return checklist

    def _generate_markdown_report(self) -> str:
        lines = [
            "# Architecture Validation Report — Day 50",
            "",
            f"**Generated:** {self.results['metadata']['timestamp']}",
            f"**Unified CSV:** `{self.results['metadata']['unified_csv']}`",
            "",
            "---",
            "",
            "## Summary",
            "",
            f"- **Modules validated:** {self.results['metadata']['modules_validated']}/{len(MODULE_DEFINITIONS)}",
            f"- **Checks passed:** {self.results['metadata']['passed_checks']}/{self.results['metadata']['total_checks']}",
            f"- **Checks failed:** {self.results['metadata']['failed_checks']}",
            f"- **Pass rate:** {self.results['metadata']['pass_rate']}",
            "",
        ]

        mv = self.results.get("module_validation", {}).get("modules", {})
        if mv:
            lines.extend(["## Module Feature Synchronization", ""])
            lines.append("| Module | Expected | Present | Missing | Status |")
            lines.append("|--------|----------|---------|---------|--------|")
            for m, v in mv.items():
                lines.append(
                    f"| {m} | {v['expected']} | {v['present']} | {v['missing_count']} | {v['status']} |"
                )
            lines.append("")

        iv = self.results.get("interface_validation", {}).get("summary", {})
        if iv:
            lines.extend(["## Interface Consistency", ""])
            lines.append(f"- **Total columns:** {iv.get('total_columns', 'N/A')}")
            lines.append(f"- **Numeric columns:** {iv.get('numeric_columns', 'N/A')}")
            lines.append(f"- **High NaN columns:** {iv.get('high_nan_columns', 'N/A')}")
            lines.append(f"- **Outlier columns:** {iv.get('outlier_columns', 'N/A')}")
            if iv.get("issues"):
                lines.append("- **Issues:**")
                for issue in iv["issues"][:10]:
                    lines.append(f"  - {issue}")
            lines.append("")

        mp = self.results.get("pipeline_validation", {}).get("model_performance", {})
        if mp:
            lines.extend(["## Inference Pipeline Performance", ""])
            lines.append(f"- **CV Folds:** {mp.get('cv_folds', 'N/A')}")
            lines.append(f"- **Mean AUC:** {mp.get('mean_auc', 'N/A')} +/- {mp.get('std_auc', 'N/A')}")
            lines.append(f"- **Mean F1:** {mp.get('mean_f1', 'N/A')} +/- {mp.get('std_f1', 'N/A')}")
            lines.append(f"- **Mean Accuracy:** {mp.get('mean_accuracy', 'N/A')} +/- {mp.get('std_accuracy', 'N/A')}")
            lines.append(f"- **Samples:** {mp.get('n_samples', 'N/A')}")
            lines.append(f"- **Features:** {mp.get('n_features', 'N/A')}")
            lines.append("")

        rb = self.results.get("runtime_benchmarks", {}).get("benchmarks", {})
        if rb:
            fp = rb.get("fit_predict_full_data", {})
            lines.extend(["## Runtime Stability", ""])
            lines.append(f"- **Mean time:** {fp.get('mean_seconds', 'N/A')}s")
            lines.append(f"- **Per-sample:** {rb.get('per_sample_us', 'N/A')}us")
            lines.append(f"- **Stability:** {rb.get('stability', 'N/A')}")
            lines.append("")

        cm = self.results.get("compatibility_matrix", {}).get("matrix", {})
        if cm:
            lines.extend(["## Module Compatibility", ""])
            lines.append(f"- **Modules compared:** {cm.get('modules_compared', 'N/A')}")
            lines.append(f"- **High-correlation pairs:** {cm.get('high_correlation_pairs', 'N/A')}")
            if cm.get("high_correlation_details"):
                lines.append("  - Details:")
                for pair, corr in cm["high_correlation_details"].items():
                    lines.append(f"    - {pair}: {corr}")
            lines.append("")

        lines.extend(["---", "", "## Conclusion", ""])
        total = self.results["metadata"]["total_checks"]
        passed = self.results["metadata"]["passed_checks"]
        if total > 0 and passed == total:
            lines.append("All architecture validation checks **PASSED**.")
        elif total > 0:
            lines.append(f"Architecture validation: {passed}/{total} checks passed.")
        else:
            lines.append("No checks performed.")
        lines.append("")

        return "\n".join(lines)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    validator = ArchitectureValidator()
    results = validator.run_full_validation()
    print(f"\nValidation complete. See results/architecture_integration/ for outputs.")


if __name__ == "__main__":
    main()
