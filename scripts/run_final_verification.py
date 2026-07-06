"""
Final Experimental Verification — Day 54
Checks all outputs, validates reproducibility, checks for missing files,
inconsistent metrics, and formatting issues.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_ARTIFACTS = {
    "results/architecture_integration/day50_architecture_validation.json": "Day 50 architecture validation",
    "results/architecture_integration/integration_checklist.json": "Day 50 integration checklist",
    "results/architecture_integration/day50_architecture_validation_report.md": "Day 50 validation report",
    "results/architecture_integration/day50_full_predictions.csv": "Day 50 full predictions",
    "results/architecture_integration/day50_system_report.json": "Day 50 system report",
    "results/benchmark_standardization/final_benchmark_results.json": "Day 51 benchmark results",
    "results/benchmark_standardization/final_benchmark_results.csv": "Day 51 benchmark CSV",
    "results/benchmark_standardization/final_benchmark_report.md": "Day 51 benchmark report",
    "results/benchmark_standardization/day51_optimized_predictions.csv": "Day 51 optimized predictions",
    "results/benchmark_standardization/day51_optimization_report.json": "Day 51 optimization report",
    "results/statistical_significance/statistical_certification.json": "Day 52 statistical certification",
    "results/statistical_significance/statistical_certification_report.md": "Day 52 certification report",
    "results/statistical_significance/significance_pairs.csv": "Day 52 significance pairs CSV",
    "results/statistical_significance/reproducibility_results.csv": "Day 52 reproducibility CSV",
    "publications/evidence_package/MANIFEST.json": "Publication evidence manifest",
    "publications/evidence_package/results/publication_summary.json": "Publication summary",
    "publications/evidence_package/docs/day52_explanation_report.pdf": "Day 52 explanation report",
    "publications/evidence_package/supplementary/day52_explainability_results.csv": "Day 52 explainability results",
    "publications/evidence_package/supplementary/prediction_summary.json": "Prediction summary",
    "publications/evidence_package/tables/final_ablation_summary.csv": "Final ablation summary",
    "publications/evidence_package/tables/final_model_comparison.csv": "Final model comparison",
    "publications/evidence_package/supplementary/final_statistics.csv": "Final feature statistics",
    "publications/evidence_package/supplementary/final_feature_importance.csv": "Final feature importance",
    "publications/evidence_package/supplementary/final_results_summary.csv": "Final results summary",
    "publications/evidence_package/supplementary/hybrid_quantum_model.pkl": "Hybrid quantum model",
    "publications/evidence_package/supplementary/hybrid_scaler.pkl": "Hybrid scaler",
    "data/features/unified_quantum_features.csv": "Unified quantum features",
    "data/features/graph_topology_features.csv": "Graph topology features",
    "publications/evidence_package/supplementary/graph_validation_results.csv": "Graph validation results",
    "publications/evidence_package/supplementary/community_evolution.csv": "Community evolution",
}

REQUIRED_RESULTS_DIRS = [
    "results/architecture_integration",
    "results/benchmark_standardization",
    "results/statistical_significance",
    "results/external_benchmark",
    "results/reproducibility",
    "results/robustness_certification",
    "results/literature_comparison",
    "results/week7",
    "publications/evidence_package",
]


class FinalVerification:
    def __init__(self, project_root: str = "."):
        self.root = Path(project_root)
        self.results_dir = self.root / "results"
        self.issues: List[Dict[str, str]] = []
        self.checks: List[Dict[str, Any]] = []

    def check_file_exists(self, rel_path: str, description: str) -> bool:
        full_path = self.root / rel_path
        exists = full_path.exists()
        self.checks.append({
            "check": f"file_exists: {rel_path}",
            "description": description,
            "status": "PASS" if exists else "FAIL",
        })
        if not exists:
            self.issues.append({"type": "missing_file", "path": rel_path, "description": description})
        return exists

    def check_json_valid(self, rel_path: str) -> bool:
        full_path = self.root / rel_path
        if not full_path.exists():
            return False
        try:
            with open(full_path) as f:
                json.load(f)
            self.checks.append({"check": f"json_valid: {rel_path}", "status": "PASS"})
            return True
        except Exception as e:
            self.checks.append({"check": f"json_valid: {rel_path}", "status": "FAIL", "error": str(e)})
            self.issues.append({"type": "invalid_json", "path": rel_path, "error": str(e)})
            return False

    def check_csv_valid(self, rel_path: str, min_rows: int = 1, min_cols: int = 1) -> bool:
        full_path = self.root / rel_path
        if not full_path.exists():
            return False
        try:
            df = pd.read_csv(full_path)
            valid = len(df) >= min_rows and len(df.columns) >= min_cols
            self.checks.append({
                "check": f"csv_valid: {rel_path}",
                "status": "PASS" if valid else "FAIL",
                "rows": len(df),
                "cols": len(df.columns),
            })
            if not valid:
                self.issues.append({"type": "invalid_csv", "path": rel_path,
                                    "rows": len(df), "cols": len(df.columns)})
            return valid
        except Exception as e:
            self.checks.append({"check": f"csv_valid: {rel_path}", "status": "FAIL", "error": str(e)})
            self.issues.append({"type": "invalid_csv", "path": rel_path, "error": str(e)})
            return False

    def check_metric_consistency(self) -> None:
        logger.info("Checking metric consistency across reports...")
        spec_path = self.root / "results/statistical_significance/statistical_certification.json"
        if spec_path.exists():
            with open(spec_path) as f:
                data = json.load(f)
            full_repro = data.get("full_integrated_reproducibility", {})
            if full_repro:
                mean_auc = full_repro.get("overall_mean_auc")
                if mean_auc is not None and mean_auc < 0.5:
                    self.issues.append({"type": "metric_anomaly",
                                        "detail": f"Full integrated AUC={mean_auc} < 0.5"})
                self.checks.append({
                    "check": "metric_consistency: full_integrated_auc",
                    "status": "PASS" if mean_auc is not None and mean_auc >= 0.5 else "FAIL",
                    "value": mean_auc,
                })

        arch_path = self.root / "results/architecture_integration/day50_architecture_validation.json"
        if arch_path.exists():
            with open(arch_path) as f:
                data = json.load(f)
            mp = data.get("pipeline_validation", {}).get("model_performance", {})
            auc = mp.get("mean_auc")
            if auc is not None and auc < 0.5:
                self.issues.append({"type": "metric_anomaly",
                                    "detail": f"Architecture validation AUC={auc} < 0.5"})
            self.checks.append({
                "check": "metric_consistency: architecture_validation_auc",
                "status": "PASS" if auc is not None and auc >= 0.5 else "FAIL",
                "value": auc,
            })

    def check_reproducibility(self) -> None:
        logger.info("Checking reproducibility across modules...")
        repro_path = self.root / "results/statistical_significance/reproducibility_results.csv"
        if repro_path.exists():
            df = pd.read_csv(repro_path)
            for _, row in df.iterrows():
                cv = row.get("cv_percent", 100)
                status = "PASS" if cv < 5.0 else "FAIL"
                self.checks.append({
                    "check": f"reproducibility: {row.get('model', 'unknown')}",
                    "status": status,
                    "cv_percent": cv,
                })
                if cv >= 5.0:
                    self.issues.append({"type": "reproducibility_warning",
                                        "model": row.get("model"), "cv_percent": cv})

    def run_verification(self) -> Dict[str, Any]:
        logger.info("=" * 70)
        logger.info("FINAL EXPERIMENTAL VERIFICATION — Day 54")
        logger.info("=" * 70)

        for rel_path, desc in EXPECTED_ARTIFACTS.items():
            self.check_file_exists(rel_path, desc)

        for rel_path in EXPECTED_ARTIFACTS:
            if rel_path.endswith(".json"):
                self.check_json_valid(rel_path)
            elif rel_path.endswith(".csv"):
                self.check_csv_valid(rel_path)

        for d in REQUIRED_RESULTS_DIRS:
            full = self.root / d
            self.checks.append({
                "check": f"dir_exists: {d}",
                "status": "PASS" if full.exists() else "FAIL",
            })

        self.check_metric_consistency()
        self.check_reproducibility()

        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["status"] == "PASS")
        failed = sum(1 for c in self.checks if c["status"] == "FAIL")

        report = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "total_checks": total,
                "passed": passed,
                "failed": failed,
                "pass_rate": f"{passed}/{total}" if total > 0 else "N/A",
            },
            "checks": self.checks,
            "issues": self.issues,
            "issue_count": {
                "missing_files": sum(1 for i in self.issues if i["type"] == "missing_file"),
                "invalid_json": sum(1 for i in self.issues if i["type"] == "invalid_json"),
                "invalid_csv": sum(1 for i in self.issues if i["type"] == "invalid_csv"),
                "metric_anomalies": sum(1 for i in self.issues if i["type"] == "metric_anomaly"),
                "reproducibility_warnings": sum(1 for i in self.issues if i["type"] == "reproducibility_warning"),
            },
        }

        output_path = self.results_dir / "verification_report.json"
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Verification JSON saved to {output_path}")

        checklist = self._generate_checklist()
        checklist_path = self.results_dir / "project_checklist.md"
        with open(checklist_path, "w") as f:
            f.write(checklist)
        logger.info(f"Project checklist saved to {checklist_path}")

        report_md = self._generate_report()
        report_md_path = self.results_dir / "verification_report.md"
        with open(report_md_path, "w") as f:
            f.write(report_md)
        logger.info(f"Verification report saved to {report_md_path}")

        logger.info(f"\nVerification complete: {passed}/{total} checks passed ({failed} failed)")
        return report

    def _generate_checklist(self) -> str:
        lines = [
            "# Project Checklist — Day 54",
            "",
            f"**Generated:** {datetime.now().isoformat()}",
            "",
            "---",
            "",
            "## Artifact Checklist",
            "",
            "| File | Status | Description |",
            "|------|--------|-------------|",
        ]
        for rel_path, desc in EXPECTED_ARTIFACTS.items():
            full = self.root / rel_path
            status = "PASS" if full.exists() else "FAIL"
            lines.append(f"| `{rel_path}` | {status} | {desc} |")
        lines.append("")

        lines.extend(["## Results Directory Checklist", "", "| Directory | Status |", "|-----------|--------|"])
        for d in REQUIRED_RESULTS_DIRS:
            full = self.root / d
            lines.append(f"| `{d}/` | {'PASS' if full.exists() else 'FAIL'} |")
        lines.append("")

        lines.extend(["## Metric Consistency", ""])
        for c in self.checks:
            if c["check"].startswith("metric_consistency"):
                lines.append(f"- **{c['check']}:** {c['status']} (value={c.get('value', 'N/A')})")
        lines.append("")

        lines.extend(["## Reproducibility", ""])
        for c in self.checks:
            if c["check"].startswith("reproducibility"):
                lines.append(f"- **{c['check']}:** {c['status']} (CV={c.get('cv_percent', 'N/A')}%)")
        lines.append("")

        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["status"] == "PASS")
        lines.extend([
            "---",
            "",
            f"**Overall:** {passed}/{total} checks passed",
            "",
        ])
        return "\n".join(lines)

    def _generate_report(self) -> str:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["status"] == "PASS")
        failed = sum(1 for c in self.checks if c["status"] == "FAIL")
        lines = [
            "# Final Verification Report — Day 54",
            "",
            f"**Generated:** {datetime.now().isoformat()}",
            f"**Checks:** {passed}/{total} passed ({failed} failed)",
            "",
            "---",
            "",
            "## Failed Checks",
            "",
        ]
        failed_checks = [c for c in self.checks if c["status"] == "FAIL"]
        if failed_checks:
            for c in failed_checks:
                lines.append(f"- **{c['check']}**: {c.get('error', 'failed')}")
        else:
            lines.append("- None")
        lines.append("")

        lines.extend(["## Issues", ""])
        if self.issues:
            for issue in self.issues:
                lines.append(f"- [{issue['type']}] {issue.get('path', issue.get('detail', ''))} — {issue.get('error', issue.get('description', ''))}")
        else:
            lines.append("- None")
        lines.append("")

        lines.extend([
            "---",
            "",
            "## Conclusion",
            "",
        ])
        if failed == 0:
            lines.append("All verification checks **PASSED**.")
        else:
            lines.append(f"{failed} check(s) failed. Review issues above.")
        lines.append("")
        return "\n".join(lines)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    verifier = FinalVerification()
    results = verifier.run_verification()
    print("\nVerification complete. See results/verification_report.md for details.")


if __name__ == "__main__":
    main()
