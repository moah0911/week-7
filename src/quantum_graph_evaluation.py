"""
Quantum Graph Evaluation Module

Evaluates Bhaskar's quantum graph features for coherence prediction:
- Runs ablation study across 8 feature configurations
- Computes feature importance for quantum features
- Compares with baseline and existing feature sets
- Generates comprehensive evaluation report
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class QuantumGraphEvaluator:
    """
    Evaluates quantum graph features for coherence prediction.

    Attributes
    ----------
    data_dir : str
        Directory containing fused_features.csv
    results_dir : str
        Directory for output results
    random_state : int
        Random seed for reproducibility
    """

    def __init__(
        self,
        data_dir: str = "archive/week-6",
        results_dir: str = "results/quantum_graph",
        random_state: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state

        # Feature groups
        self.feature_groups = {
            "baseline": [
                "neighbor_score",
                "coherence_score",
                "n_shifts",
            ],
            "entropy": [
                "von_neumann_entropy",
                "interaction_entropy",
                "structural_entropy",
                "normalized_entropy",
                "entropy_coherence_score",
            ],
            "graph_j": [
                "graph_density",
                "graph_coherence_score",
                "community_count",
                "degree_centrality_max",
                "fragmentation_score",
                "component_ratio",
                "component_count",
                "graph_radius",
                "disconnected_nodes",
                "graph_diameter",
                "largest_community",
                "community_ratio",
                "avg_shortest_path",
                "pagerank_max",
                "modularity",
                "bridge_edge_count",
            ],
            "graph_b": [
                "b_graph_coherence_score",
                "spectral_entropy",
                "fiedler_value",
                "contradiction_score",
                "topic_velocity",
            ],
            "quantum_graph": [
                "quantum_density",
                "quantum_connectivity",
                "quantum_entropy",
                "quantum_centrality",
                "quantum_spectral_gap",
            ],
        }

        # Experiment configurations
        self.experiments = [
            {
                "name": "Baseline (3 features)",
                "id": "baseline_only",
                "groups": ["baseline"],
            },
            {
                "name": "Entropy (5 features)",
                "id": "entropy_only",
                "groups": ["entropy"],
            },
            {
                "name": "Graph-B (5 features)",
                "id": "graph_b_only",
                "groups": ["graph_b"],
            },
            {
                "name": "Quantum Graph (5 features)",
                "id": "quantum_only",
                "groups": ["quantum_graph"],
            },
            {
                "name": "Baseline + Quantum (8 features)",
                "id": "baseline_quantum",
                "groups": ["baseline", "quantum_graph"],
            },
            {
                "name": "Entropy + Quantum (10 features)",
                "id": "entropy_quantum",
                "groups": ["entropy", "quantum_graph"],
            },
            {
                "name": "Graph-B + Quantum (10 features)",
                "id": "graph_b_quantum",
                "groups": ["graph_b", "quantum_graph"],
            },
            {
                "name": "Full (34 features)",
                "id": "full",
                "groups": [
                    "baseline",
                    "entropy",
                    "graph_j",
                    "graph_b",
                    "quantum_graph",
                ],
            },
        ]

        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    def load_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load fused_features.csv with all features.

        Returns
        -------
        X : pd.DataFrame
            Feature matrix (1000 x 34)
        y : pd.Series
            Labels (1000,)
        """
        filepath = self.data_dir / "fused_features.csv"
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        df = pd.read_csv(filepath)
        logger.info(f"Loaded {filepath}: {df.shape[0]} samples, {df.shape[1]} columns")

        # Separate features and labels
        feature_cols = []
        for group_features in self.feature_groups.values():
            feature_cols.extend(group_features)

        # Verify all features exist
        missing = [f for f in feature_cols if f not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        X = df[feature_cols]
        y = df["label"]

        logger.info(f"Features: {X.shape[1]}, Labels: {y.sum()} positive, {len(y) - y.sum()} negative")
        return X, y

    def evaluate_feature_set(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """
        Evaluate a specific feature set with LogisticRegression and RandomForest.

        Parameters
        ----------
        X : pd.DataFrame
            Full feature matrix
        y : pd.Series
            Labels
        feature_names : List[str]
            Features to evaluate

        Returns
        -------
        dict with evaluation results
        """
        X_subset = X[feature_names].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_subset)

        results = {}

        # Logistic Regression
        lr = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            C=1.0,
        )
        lr_auc_scores = cross_val_score(
            lr, X_scaled, y, cv=self.cv, scoring="roc_auc"
        )
        lr_f1_scores = cross_val_score(
            lr, X_scaled, y, cv=self.cv, scoring="f1"
        )
        results["logistic_regression"] = {
            "auc_mean": float(lr_auc_scores.mean()),
            "auc_std": float(lr_auc_scores.std()),
            "f1_mean": float(lr_f1_scores.mean()),
            "f1_std": float(lr_f1_scores.std()),
            "auc_folds": lr_auc_scores.tolist(),
            "f1_folds": lr_f1_scores.tolist(),
        }

        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf_auc_scores = cross_val_score(
            rf, X_scaled, y, cv=self.cv, scoring="roc_auc"
        )
        rf_f1_scores = cross_val_score(
            rf, X_scaled, y, cv=self.cv, scoring="f1"
        )
        results["random_forest"] = {
            "auc_mean": float(rf_auc_scores.mean()),
            "auc_std": float(rf_auc_scores.std()),
            "f1_mean": float(rf_f1_scores.mean()),
            "f1_std": float(rf_f1_scores.std()),
            "auc_folds": rf_auc_scores.tolist(),
            "f1_folds": rf_f1_scores.tolist(),
        }

        return results

    def run_ablation_study(self) -> pd.DataFrame:
        """
        Run ablation study comparing all 8 feature configurations.

        Returns
        -------
        pd.DataFrame with ablation results
        """
        logger.info("Running ablation study with 8 experiments...")
        X, y = self.load_data()

        results = []
        for exp in self.experiments:
            logger.info(f"  Evaluating: {exp['name']}")
            feature_names = []
            for group in exp["groups"]:
                feature_names.extend(self.feature_groups[group])

            eval_results = self.evaluate_feature_set(X, y, feature_names)

            results.append(
                {
                    "experiment": exp["name"],
                    "experiment_id": exp["id"],
                    "n_features": len(feature_names),
                    "groups": exp["groups"],
                    "lr_auc": eval_results["logistic_regression"]["auc_mean"],
                    "lr_auc_std": eval_results["logistic_regression"]["auc_std"],
                    "lr_f1": eval_results["logistic_regression"]["f1_mean"],
                    "lr_f1_std": eval_results["logistic_regression"]["f1_std"],
                    "rf_auc": eval_results["random_forest"]["auc_mean"],
                    "rf_auc_std": eval_results["random_forest"]["auc_std"],
                    "rf_f1": eval_results["random_forest"]["f1_mean"],
                    "rf_f1_std": eval_results["random_forest"]["f1_std"],
                }
            )

        df = pd.DataFrame(results)

        # Add gain vs baseline
        baseline_lr = df.loc[df["experiment_id"] == "baseline_only", "lr_auc"].iloc[0]
        baseline_rf = df.loc[df["experiment_id"] == "baseline_only", "rf_auc"].iloc[0]
        df["lr_gain"] = df["lr_auc"] - baseline_lr
        df["rf_gain"] = df["rf_auc"] - baseline_rf

        return df

    def compute_feature_importance(self) -> Dict[str, Any]:
        """
        Compute importance of quantum graph features using feature importance and permutation importance.

        Returns
        -------
        dict with importance rankings
        """
        logger.info("Computing feature importance...")
        X, y = self.load_data()

        # Train on all features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.values)

        # Random Forest feature importance
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf.fit(X_scaled, y)

        # Get importance for each feature group
        importance_by_group = {}
        for group_name, features in self.feature_groups.items():
            feature_indices = [list(X.columns).index(f) for f in features]
            group_importance = rf.feature_importances_[feature_indices].mean()
            importance_by_group[group_name] = float(group_importance)

        # Feature importance for all features
        all_importance = {}
        for i, col in enumerate(X.columns):
            all_importance[col] = float(rf.feature_importances_[i])

        # Sort by importance
        sorted_features = sorted(all_importance.items(), key=lambda x: x[1], reverse=True)

        return {
            "group_importance": importance_by_group,
            "feature_importance": all_importance,
            "top_features": sorted_features[:10],
        }

    def run_all(self) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline.

        Returns
        -------
        dict with all results
        """
        logger.info("=" * 60)
        logger.info("QUANTUM GRAPH FEATURE EVALUATION")
        logger.info("=" * 60)

        # Run ablation study
        ablation_df = self.run_ablation_study()

        # Compute feature importance
        importance = self.compute_feature_importance()

        # Compile results
        results = {
            "timestamp": datetime.now().isoformat(),
            "ablation_results": ablation_df.to_dict(orient="records"),
            "feature_importance": importance,
            "summary": self._generate_summary(ablation_df, importance),
        }

        # Save results
        self._save_results(results, ablation_df)

        # Generate report
        report = self._generate_report(ablation_df, importance)
        report_path = self.results_dir / "quantum_graph_report.md"
        with open(report_path, "w") as f:
            f.write(report)
        logger.info(f"Report saved to {report_path}")

        return results

    def _generate_summary(
        self, ablation_df: pd.DataFrame, importance: Dict
    ) -> Dict[str, Any]:
        """Generate summary statistics."""
        best_lr_idx = ablation_df["lr_auc"].idxmax()
        best_rf_idx = ablation_df["rf_auc"].idxmax()

        baseline_lr = ablation_df.loc[
            ablation_df["experiment_id"] == "baseline_only", "lr_auc"
        ].iloc[0]
        quantum_only_lr = ablation_df.loc[
            ablation_df["experiment_id"] == "quantum_only", "lr_auc"
        ].iloc[0]

        return {
            "best_lr_experiment": ablation_df.loc[best_lr_idx, "experiment"],
            "best_lr_auc": float(ablation_df.loc[best_lr_idx, "lr_auc"]),
            "best_rf_experiment": ablation_df.loc[best_rf_idx, "experiment"],
            "best_rf_auc": float(ablation_df.loc[best_rf_idx, "rf_auc"]),
            "quantum_only_improvement": float(quantum_only_lr - baseline_lr),
            "best_group": max(
                importance["group_importance"],
                key=importance["group_importance"].get,
            ),
        }

    def _save_results(self, results: Dict, ablation_df: pd.DataFrame):
        """Save results to JSON and CSV."""
        # JSON
        json_path = self.results_dir / "quantum_graph_results.json"
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {json_path}")

        # CSV
        csv_path = self.results_dir / "ablation_results.csv"
        ablation_df.to_csv(csv_path, index=False)
        logger.info(f"Ablation results saved to {csv_path}")

    def _generate_report(self, ablation_df: pd.DataFrame, importance: Dict) -> str:
        """Generate markdown report."""
        summary = self._generate_summary(ablation_df, importance)

        lines = [
            "# Quantum Graph Feature Evaluation Report",
            "",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Ablation Study Results",
            "",
            "| Feature Set | # Features | LR AUC | RF AUC | LR Gain | RF Gain |",
            "|-------------|------------|--------|--------|---------|---------|",
        ]

        for _, row in ablation_df.iterrows():
            gain_str = f"+{row['lr_gain']:.4f}" if row['lr_gain'] >= 0 else f"{row['lr_gain']:.4f}"
            rf_gain_str = f"+{row['rf_gain']:.4f}" if row['rf_gain'] >= 0 else f"{row['rf_gain']:.4f}"
            lines.append(
                f"| {row['experiment']} | {row['n_features']} | "
                f"{row['lr_auc']:.4f} ({row['lr_auc_std']:.4f}) | "
                f"{row['rf_auc']:.4f} ({row['rf_auc_std']:.4f}) | "
                f"{gain_str} | {rf_gain_str} |"
            )

        lines.extend([
            "",
            "## Feature Importance by Group",
            "",
            "| Group | Importance |",
            "|-------|------------|",
        ])

        sorted_groups = sorted(
            importance["group_importance"].items(),
            key=lambda x: x[1],
            reverse=True,
        )
        for group, imp in sorted_groups:
            lines.append(f"| {group} | {imp:.4f} |")

        lines.extend([
            "",
            "## Top 10 Features",
            "",
            "| Rank | Feature | Importance |",
            "|------|---------|------------|",
        ])

        for i, (feat, imp) in enumerate(importance["top_features"], 1):
            lines.append(f"| {i} | {feat} | {imp:.4f} |")

        lines.extend([
            "",
            "## Summary",
            "",
            f"- **Best LR Experiment:** {summary['best_lr_experiment']} (AUC={summary['best_lr_auc']:.4f})",
            f"- **Best RF Experiment:** {summary['best_rf_experiment']} (AUC={summary['best_rf_auc']:.4f})",
            f"- **Quantum-Only Improvement vs Baseline:** {summary['quantum_only_improvement']:+.4f}",
            f"- **Most Important Group:** {summary['best_group']}",
            "",
        ])

        return "\n".join(lines)


def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    evaluator = QuantumGraphEvaluator()
    results = evaluator.run_all()
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {evaluator.results_dir}")


if __name__ == "__main__":
    main()
