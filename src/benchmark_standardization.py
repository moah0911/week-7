"""
Benchmark Standardization Module

Standardizes benchmark evaluation across the project:
- Validates experiments against protocol
- Converts results to standard format
- Computes improvements over baselines
- Generates compliance reports

Protocol version: 1.0
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BenchmarkStandardization:
    """
    Standardizes benchmark evaluation across the project.

    Attributes
    ----------
    protocol_version : str
        Version of the benchmark protocol.
    datasets : dict
        Official dataset definitions.
    metrics : dict
        Required and optional metrics.
    baselines : dict
        Reference baseline results.
    """

    def __init__(self, protocol_version: str = "v1"):
        """
        Initialize BenchmarkStandardization.

        Parameters
        ----------
        protocol_version : str
            Version of the benchmark protocol.
        """
        self.protocol_version = protocol_version
        self.datasets = self._define_datasets()
        self.metrics = self._define_metrics()
        self.baselines = self._define_baselines()
        self.feature_groups = self._define_feature_groups()

    def _define_datasets(self) -> Dict[str, Dict]:
        """
        Define official datasets.

        Returns
        -------
        dict with dataset definitions
        """
        return {
            "rocstories": {
                "domain": "narrative",
                "n_samples": 1000,
                "n_coherent": 500,
                "n_incoherent": 500,
                "avg_sentences": 5.0,
                "source": "ROCStories cloze-style stories",
            },
            "dcwiki": {
                "domain": "factual",
                "n_samples": 1000,
                "n_coherent": 500,
                "n_incoherent": 500,
                "avg_sentences": 5.0,
                "source": "Wikipedia paragraphs",
            },
            "dcchat": {
                "domain": "conversational",
                "n_samples": 1000,
                "n_coherent": 500,
                "n_incoherent": 500,
                "avg_sentences": 5.0,
                "source": "Chat conversations",
            },
        }

    def _define_metrics(self) -> Dict[str, List[str]]:
        """
        Define required and optional metrics.

        Returns
        -------
        dict with metric categories
        """
        return {
            "primary": ["roc_auc", "f1_score"],
            "secondary": ["accuracy", "precision", "recall", "brier_score", "log_loss"],
            "calibration": ["ece", "mce"],
            "ranking": ["mrr", "ndcg_5", "precision_at_5"],
            "all": [
                "roc_auc", "f1_score", "accuracy", "precision", "recall",
                "brier_score", "log_loss", "ece", "mce",
            ],
        }

    def _define_baselines(self) -> Dict[str, Dict[str, float]]:
        """
        Define reference baselines from master_results.json.

        Returns
        -------
        dict with baseline results
        """
        return {
            "entity_grid": {
                "roc_auc": 0.8068,
                "f1_score": 0.7709,
                "accuracy": 0.789,
                "type": "external_baseline",
                "description": "Entity overlap score (spaCy NER + noun-chunk Jaccard) - 1,000 paragraphs, 5-fold CV",
            },
            "sbert_global": {
                "roc_auc": 0.9999,
                "f1_score": 0.998,
                "accuracy": 0.998,
                "type": "embedding_baseline",
                "description": "SBERT global cosine similarity (all-mpnet-base-v2)",
            },
            "sbert_consecutive": {
                "roc_auc": 0.9993,
                "f1_score": 0.9934,
                "accuracy": 0.9934,
                "type": "embedding_baseline",
                "description": "SBERT consecutive cosine similarity",
            },
            "interaction_entropy": {
                "roc_auc": 0.9969,
                "f1_score": 0.978,
                "accuracy": 0.978,
                "type": "single_feature",
                "description": "Interaction entropy single feature",
            },
            "von_neumann_entropy": {
                "roc_auc": 0.929,
                "f1_score": 0.8821,
                "accuracy": 0.881,
                "type": "single_feature",
                "description": "Von Neumann entropy single feature",
            },
            "graph_density": {
                "roc_auc": 0.9877,
                "f1_score": 0.9449,
                "accuracy": 0.943,
                "type": "single_feature",
                "description": "Graph density single feature",
            },
            "graph_coherence_score": {
                "roc_auc": 0.978,
                "f1_score": 0.9425,
                "accuracy": 0.943,
                "type": "single_feature",
                "description": "Graph coherence score single feature",
            },
            "quantum_pipeline_neighbor": {
                "roc_auc": 0.9934,
                "f1_score": 0.9589,
                "accuracy": 0.96,
                "type": "single_feature",
                "description": "Quantum pipeline (neighbor score)",
            },
            "quantum_pipeline_full": {
                "roc_auc": 0.979,
                "f1_score": 0.9211,
                "accuracy": 0.92,
                "type": "fixed_formula",
                "description": "Quantum pipeline (full formula)",
            },
            "handcrafted_formula": {
                "roc_auc": 0.9886,
                "f1_score": 0.9629,
                "accuracy": 0.964,
                "type": "fixed_formula",
                "description": "Handcrafted formula",
            },
            "no_entanglement": {
                "roc_auc": 0.2333,
                "f1_score": 0.0,
                "accuracy": 0.0,
                "type": "ablation",
                "description": "No entanglement ablation",
            },
        }

    def _define_feature_groups(self) -> Dict[str, Dict]:
        """
        Define feature groups from fusion results.

        Returns
        -------
        dict with feature group definitions
        """
        return {
            "classical": {
                "n_features": 3,
                "features": ["coherence_score", "neighbor_score", "n_shifts"],
                "description": "Classical coherence features",
            },
            "entropy": {
                "n_features": 5,
                "features": [
                    "von_neumann_entropy", "interaction_entropy",
                    "structural_entropy", "normalized_entropy",
                    "entropy_coherence_score",
                ],
                "description": "Entropy-based features",
            },
            "graph_j": {
                "n_features": 4,
                "features": [
                    "graph_coherence_score", "graph_density",
                    "pagerank_max", "degree_centrality_max",
                ],
                "description": "Graph features (Jayasri)",
            },
            "graph_b": {
                "n_features": 7,
                "features": [
                    "graph_coherence_score", "spectral_entropy", "fiedler_value",
                    "contradiction_score", "topic_velocity", "graph_density",
                    "pagerank_max",
                ],
                "description": "Graph features (Bhaskar)",
            },
        }

    def validate_experiment(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate that experiment follows protocol.

        Parameters
        ----------
        results : dict
            Experiment results to validate.

        Returns
        -------
        dict with validation results (compliant, warnings, errors)
        """
        validation = {
            "compliant": True,
            "warnings": [],
            "errors": [],
            "checks_passed": 0,
            "checks_failed": 0,
        }

        # Normalize metric names (handle "f1" -> "f1_score" mapping)
        normalized_results = dict(results)
        if "f1" in normalized_results and "f1_score" not in normalized_results:
            normalized_results["f1_score"] = normalized_results["f1"]

        # Check for required primary metrics
        for metric in self.metrics["primary"]:
            if metric not in normalized_results:
                validation["errors"].append(f"Missing primary metric: {metric}")
                validation["compliant"] = False
                validation["checks_failed"] += 1
            else:
                validation["checks_passed"] += 1

        # Check for confidence intervals
        has_ci = "auc_ci_lo" in results and "auc_ci_hi" in results
        if not has_ci:
            validation["warnings"].append("Missing confidence intervals (auc_ci_lo, auc_ci_hi)")
        else:
            validation["checks_passed"] += 1

        # Check for sample size
        if "n_samples" in results:
            n = results["n_samples"]
            if n < 500:
                validation["warnings"].append(f"Small sample size: {n} (recommended >= 500)")
            else:
                validation["checks_passed"] += 1
        else:
            validation["warnings"].append("Missing n_samples")

        # Check for feature count
        if "n_features" in results:
            validation["checks_passed"] += 1
        else:
            validation["warnings"].append("Missing n_features")

        # Check metric ranges
        if "roc_auc" in normalized_results:
            auc = normalized_results["roc_auc"]
            if auc < 0 or auc > 1:
                validation["errors"].append(f"roc_auc out of range [0, 1]: {auc}")
                validation["compliant"] = False
                validation["checks_failed"] += 1
            elif auc == 1.0:
                validation["warnings"].append("Perfect AUC=1.0 - verify no data leakage")
                validation["checks_passed"] += 1
            else:
                validation["checks_passed"] += 1

        if "f1_score" in normalized_results:
            f1 = normalized_results["f1_score"]
            if f1 < 0 or f1 > 1:
                validation["errors"].append(f"f1_score out of range [0, 1]: {f1}")
                validation["compliant"] = False
                validation["checks_failed"] += 1
            else:
                validation["checks_passed"] += 1

        return validation

    def standardize_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert results to standard format.

        Parameters
        ----------
        results : dict
            Raw experiment results.

        Returns
        -------
        dict with standardized format
        """
        standardized = {
            "protocol_version": self.protocol_version,
            "timestamp": datetime.now().isoformat(),
            "results": results,
            "validation": self.validate_experiment(results),
            "improvements": {},
        }

        # Compute improvements over baselines
        if "roc_auc" in results and "f1_score" in results:
            standardized["improvements"] = self.compute_improvement_over_baselines(
                results["roc_auc"], results["f1_score"]
            )

        return standardized

    def compute_improvement_over_baselines(
        self, system_auc: float, system_f1: float
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute improvement over reference baselines.

        Parameters
        ----------
        system_auc : float
            System ROC-AUC score.
        system_f1 : float
            System F1 score.

        Returns
        -------
        dict with improvements over each baseline
        """
        improvements = {}
        for name, baseline in self.baselines.items():
            improvements[name] = {
                "auc_improvement": float(system_auc - baseline["roc_auc"]),
                "f1_improvement": float(system_f1 - baseline["f1_score"]),
                "auc_ratio": float(system_auc / baseline["roc_auc"]) if baseline["roc_auc"] > 0 else 0.0,
            }
        return improvements

    def load_reference_results(
        self, master_json_path: str, fusion_csv_path: str
    ) -> Dict[str, Any]:
        """
        Load reference results from Shubhanshu's files.

        Parameters
        ----------
        master_json_path : str
            Path to master_results.json.
        fusion_csv_path : str
            Path to day29_fusion_results.csv.

        Returns
        -------
        dict with reference results
        """
        with open(master_json_path, "r") as f:
            master_results = json.load(f)

        fusion_df = pd.read_csv(fusion_csv_path)

        return {
            "master_results": master_results,
            "fusion_results": fusion_df.to_dict("records"),
            "fusion_summary": {
                "n_configs": len(fusion_df),
                "best_auc": float(fusion_df["roc_auc"].max()),
                "best_f1": float(fusion_df["f1"].max()),
                "mean_auc": float(fusion_df["roc_auc"].mean()),
                "mean_f1": float(fusion_df["f1"].mean()),
            },
        }

    def validate_all_systems(
        self, fusion_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validate all systems from fusion results.

        Parameters
        ----------
        fusion_results : list of dict
            List of system results from fusion CSV.

        Returns
        -------
        dict with validation results for all systems
        """
        all_validations = {}
        compliant_count = 0
        warning_count = 0
        error_count = 0

        for result in fusion_results:
            config = result.get("config", "unknown")
            validation = self.validate_experiment(result)
            all_validations[config] = validation

            if validation["compliant"]:
                compliant_count += 1
            warning_count += len(validation["warnings"])
            error_count += len(validation["errors"])

        return {
            "n_systems": len(fusion_results),
            "n_compliant": compliant_count,
            "n_warnings": warning_count,
            "n_errors": error_count,
            "validations": all_validations,
        }

    def generate_compliance_report(
        self,
        fusion_results: List[Dict[str, Any]],
        master_results: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate compliance report against protocol.

        Parameters
        ----------
        fusion_results : list of dict
            List of system results from fusion CSV.
        master_results : dict, optional
            Master results from master_results.json.

        Returns
        -------
        str with markdown formatted report
        """
        lines = []
        lines.append("# Benchmark Protocol Compliance Report")
        lines.append("")
        lines.append(f"**Protocol Version:** {self.protocol_version}")
        lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # Protocol overview
        lines.append("## 1. Protocol Overview")
        lines.append("")
        lines.append("### 1.1 Datasets")
        lines.append("")
        lines.append("| Dataset | Domain | Samples | Avg Sentences |")
        lines.append("|---------|--------|---------|---------------|")
        for name, info in self.datasets.items():
            lines.append(f"| {name} | {info['domain']} | {info['n_samples']} | {info['avg_sentences']} |")
        lines.append("")

        lines.append("### 1.2 Primary Metrics")
        lines.append("")
        for metric in self.metrics["primary"]:
            lines.append(f"- {metric}")
        lines.append("")

        lines.append("### 1.3 Reference Baselines")
        lines.append("")
        lines.append("| System | ROC-AUC | F1 | Type |")
        lines.append("|--------|---------|-----|------|")
        for name, baseline in self.baselines.items():
            if baseline["type"] != "ablation":
                lines.append(f"| {name} | {baseline['roc_auc']:.4f} | {baseline['f1_score']:.4f} | {baseline['type']} |")
        lines.append("")

        lines.append("---")
        lines.append("")

        # System validation
        lines.append("## 2. System Validation")
        lines.append("")

        validation_summary = self.validate_all_systems(fusion_results)
        lines.append(f"- **Total systems:** {validation_summary['n_systems']}")
        lines.append(f"- **Compliant systems:** {validation_summary['n_compliant']}")
        lines.append(f"- **Total warnings:** {validation_summary['n_warnings']}")
        lines.append(f"- **Total errors:** {validation_summary['n_errors']}")
        lines.append("")

        # Results table
        lines.append("### 2.1 System Results")
        lines.append("")
        lines.append("| Config | Features | ROC-AUC | F1 | Accuracy | CI (lo) | CI (hi) | Compliant |")
        lines.append("|--------|----------|---------|-----|----------|---------|---------|-----------|")

        for result in fusion_results:
            config = result.get("config", "unknown")
            n_feat = result.get("n_features", "N/A")
            auc = result.get("roc_auc", 0)
            f1 = result.get("f1", 0)
            acc = result.get("accuracy", 0)
            ci_lo = result.get("auc_ci_lo", "N/A")
            ci_hi = result.get("auc_ci_hi", "N/A")
            validation = validation_summary["validations"].get(config, {})
            compliant = "Yes" if validation.get("compliant", False) else "No"

            ci_lo_str = f"{ci_lo:.4f}" if isinstance(ci_lo, float) else str(ci_lo)
            ci_hi_str = f"{ci_hi:.4f}" if isinstance(ci_hi, float) else str(ci_hi)

            lines.append(
                f"| {config} | {n_feat} | {auc:.4f} | {f1:.4f} | {acc:.4f} | "
                f"{ci_lo_str} | {ci_hi_str} | {compliant} |"
            )
        lines.append("")

        lines.append("---")
        lines.append("")

        # Improvement analysis
        lines.append("## 3. Improvement Over Baselines")
        lines.append("")

        best_result = max(fusion_results, key=lambda x: x.get("roc_auc", 0))
        best_auc = best_result.get("roc_auc", 0)
        best_f1 = best_result.get("f1", 0)
        improvements = self.compute_improvement_over_baselines(best_auc, best_f1)

        lines.append(f"**Best System:** {best_result.get('config', 'unknown')}")
        lines.append(f"- ROC-AUC: {best_auc:.4f}")
        lines.append(f"- F1: {best_f1:.4f}")
        lines.append("")

        lines.append("| Baseline | AUC Improvement | F1 Improvement | AUC Ratio |")
        lines.append("|----------|-----------------|----------------|-----------|")
        for name, imp in improvements.items():
            lines.append(
                f"| {name} | {imp['auc_improvement']:+.4f} | "
                f"{imp['f1_improvement']:+.4f} | {imp['auc_ratio']:.4f} |"
            )
        lines.append("")

        lines.append("---")
        lines.append("")

        # Feature group analysis
        lines.append("## 4. Feature Group Analysis")
        lines.append("")

        if master_results and "ablation" in master_results:
            ablation = master_results["ablation"]
            lines.append("| Feature Group | LR AUC | RF AUC | Features | Gain vs Classical |")
            lines.append("|---------------|--------|--------|----------|-------------------|")
            for group_name, group_data in ablation.items():
                lr_auc = group_data.get("lr_auc", "N/A")
                rf_auc = group_data.get("rf_auc", "N/A")
                n_feat = group_data.get("features_used", "N/A")
                gain = group_data.get("gain_over_baseline", "N/A")

                lr_str = f"{lr_auc:.4f}" if isinstance(lr_auc, float) else str(lr_auc)
                rf_str = f"{rf_auc:.4f}" if isinstance(rf_auc, float) else str(rf_auc)
                gain_str = f"{gain:+.4f}" if isinstance(gain, float) else str(gain)

                lines.append(f"| {group_name} | {lr_str} | {rf_str} | {n_feat} | {gain_str} |")
            lines.append("")

        lines.append("---")
        lines.append("")

        # Warnings and recommendations
        lines.append("## 5. Warnings and Recommendations")
        lines.append("")

        if validation_summary["n_warnings"] > 0:
            lines.append("### 5.1 Warnings")
            lines.append("")
            for config, validation in validation_summary["validations"].items():
                if validation["warnings"]:
                    lines.append(f"**{config}:**")
                    for warning in validation["warnings"]:
                        lines.append(f"- {warning}")
            lines.append("")
        else:
            lines.append("No warnings detected.")
            lines.append("")

        if validation_summary["n_errors"] > 0:
            lines.append("### 5.2 Errors")
            lines.append("")
            for config, validation in validation_summary["validations"].items():
                if validation["errors"]:
                    lines.append(f"**{config}:**")
                    for error in validation["errors"]:
                        lines.append(f"- {error}")
            lines.append("")

        # Recommendations
        lines.append("### 5.3 Recommendations")
        lines.append("")
        lines.append("1. **Perfect AUC detection:** Systems with AUC=1.0 should verify no data leakage")
        lines.append("2. **Confidence intervals:** All systems should report 95% CI")
        lines.append("3. **Statistical tests:** Use paired t-tests for system comparisons")
        lines.append("4. **Reproducibility:** Run experiments with multiple seeds (10+)")
        lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("*Report generated by BenchmarkStandardization v1.0*")

        return "\n".join(lines)

    def generate_standardized_json(
        self,
        fusion_results: List[Dict[str, Any]],
        master_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate standardized JSON output.

        Parameters
        ----------
        fusion_results : list of dict
            List of system results from fusion CSV.
        master_results : dict, optional
            Master results from master_results.json.

        Returns
        -------
        dict with standardized results
        """
        validation_summary = self.validate_all_systems(fusion_results)

        best_result = max(fusion_results, key=lambda x: x.get("roc_auc", 0))
        best_auc = best_result.get("roc_auc", 0)
        best_f1 = best_result.get("f1", 0)

        standardized = {
            "protocol_version": self.protocol_version,
            "timestamp": datetime.now().isoformat(),
            "benchmark_setup": {
                "n_paragraphs": 1000,
                "cv_strategy": "5-fold stratified CV",
                "primary_metrics": self.metrics["primary"],
                "random_seed": 42,
            },
            "reference_baselines": self.baselines,
            "systems": [],
            "validation_summary": {
                "n_systems": validation_summary["n_systems"],
                "n_compliant": validation_summary["n_compliant"],
                "n_warnings": validation_summary["n_warnings"],
                "n_errors": validation_summary["n_errors"],
            },
            "best_system": {
                "config": best_result.get("config", "unknown"),
                "roc_auc": best_auc,
                "f1_score": best_f1,
                "n_features": best_result.get("n_features", 0),
            },
            "improvements": self.compute_improvement_over_baselines(best_auc, best_f1),
        }

        # Add all systems
        for result in fusion_results:
            system = {
                "config": result.get("config", "unknown"),
                "n_features": result.get("n_features", 0),
                "roc_auc": result.get("roc_auc", 0),
                "f1_score": result.get("f1", 0),
                "accuracy": result.get("accuracy", 0),
                "precision": result.get("precision", 0),
                "recall": result.get("recall", 0),
                "auc_ci_lo": result.get("auc_ci_lo", None),
                "auc_ci_hi": result.get("auc_ci_hi", None),
            }
            standardized["systems"].append(system)

        # Add master results summary if available
        if master_results:
            standardized["master_results_summary"] = {
                "dataset": master_results.get("dataset", {}),
                "entropy_analysis": master_results.get("entropy", {}),
                "ablation": master_results.get("ablation", {}),
                "generalization": master_results.get("generalization", {}),
                "systems_comparison": master_results.get("systems_comparison", {}),
                "entity_grid_baseline": master_results.get("entity_grid_baseline", {}),
            }

        return standardized


def load_and_validate(
    master_json_path: str, fusion_csv_path: str, output_dir: str = "results/benchmark_standardization"
) -> Tuple[Dict[str, Any], str]:
    """
    Load reference results, validate, and generate reports.

    Parameters
    ----------
    master_json_path : str
        Path to master_results.json.
    fusion_csv_path : str
        Path to day29_fusion_results.csv.
    output_dir : str
        Output directory for reports.

    Returns
    -------
    tuple of (standardized_results, compliance_report)
    """
    import os

    os.makedirs(output_dir, exist_ok=True)

    standardizer = BenchmarkStandardization(protocol_version="v1")

    # Load reference results
    reference = standardizer.load_reference_results(master_json_path, fusion_csv_path)
    fusion_results = reference["fusion_results"]
    master_results = reference["master_results"]

    # Generate compliance report
    compliance_report = standardizer.generate_compliance_report(fusion_results, master_results)

    # Generate standardized JSON
    standardized = standardizer.generate_standardized_json(fusion_results, master_results)

    # Save reports
    report_path = os.path.join(output_dir, "compliance_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(compliance_report)
    logger.info(f"Compliance report saved to {report_path}")

    json_path = os.path.join(output_dir, "standardized_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(standardized, f, indent=2, default=str)
    logger.info(f"Standardized results saved to {json_path}")

    return standardized, compliance_report
