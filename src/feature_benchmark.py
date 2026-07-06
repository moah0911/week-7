"""
Feature Benchmark Module

Comprehensive evaluation of graph features for coherence prediction:
- Individual feature analysis (ROC-AUC, Cohen's d, Spearman r)
- Feature set comparison (Baseline, Graph-Advanced, Graph-Structural, Combined)
- Ablation study (incremental feature addition)
- Feature ranking by predictive usefulness
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score

logger = logging.getLogger(__name__)


class FeatureBenchmarkLoader:
    """
    Loads and merges feature CSV files.
    """

    def __init__(self):
        self.feature_sets = {
            "Baseline": [
                "coherence_score",
                "neighbor_score",
                "von_neumann_entropy",
                "interaction_entropy",
            ],
            "Graph-Advanced": [
                "graph_coherence_score",
                "spectral_entropy",
                "fiedler_value",
                "contradiction_score",
                "local_coherence_score",
                "final_agscf_score",
                "topic_velocity",
            ],
            "Graph-Structural": [
                "graph_density",
                "pagerank_max",
                "degree_centrality_max",
            ],
        }

    def load_all_features(
        self,
        pipeline_csv: str = "data/features/pipeline_scores_with_entropy.csv",
        graph_advanced_csv: str = "data/features/bhaskar_graph_features_v2.csv",
        graph_structural_csv: str = "data/features/graph_scores.csv",
    ) -> pd.DataFrame:
        """
        Load all feature CSV files and merge them.

        Returns
        -------
        Merged DataFrame with all features and labels
        """
        dfs = []

        try:
            df_pipeline = pd.read_csv(pipeline_csv)
            logger.info(f"Loaded {pipeline_csv}: {len(df_pipeline)} rows")
            dfs.append(df_pipeline)
        except Exception as e:
            logger.error(f"Could not load {pipeline_csv}: {e}")
            raise

        try:
            df_advanced = pd.read_csv(graph_advanced_csv)
            logger.info(f"Loaded {graph_advanced_csv}: {len(df_advanced)} rows")
            dfs.append(df_advanced)
        except Exception as e:
            logger.error(f"Could not load {graph_advanced_csv}: {e}")
            raise

        try:
            df_structural = pd.read_csv(graph_structural_csv)
            logger.info(f"Loaded {graph_structural_csv}: {len(df_structural)} rows")
            dfs.append(df_structural)
        except Exception as e:
            logger.error(f"Could not load {graph_structural_csv}: {e}")
            raise

        merged = dfs[0]
        for i in range(1, len(dfs)):
            if "story_id" in merged.columns and "story_id" in dfs[i].columns:
                merged = pd.merge(merged, dfs[i], on="story_id", how="inner")
                logger.info(f"After merge {i}: {len(merged)} rows")

        return merged

    def get_feature_sets(self) -> Dict[str, List[str]]:
        """Return feature set mapping."""
        return self.feature_sets.copy()

    def get_all_graph_features(self) -> List[str]:
        """Return list of all graph features (Graph-Advanced + Graph-Structural)."""
        return self.feature_sets["Graph-Advanced"] + self.feature_sets["Graph-Structural"]

    def prepare_features(
        self,
        df: pd.DataFrame,
        feature_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare feature matrix and labels.

        Returns
        -------
        X : feature matrix
        y : labels
        valid_features : list of valid feature names
        """
        valid_features = [f for f in feature_names if f in df.columns]
        X = df[valid_features].values.astype(np.float64)
        y = df["label"].values.astype(np.int64)

        nan_mask = np.isnan(X)
        if nan_mask.any():
            logger.warning(f"Found {nan_mask.sum()} NaN values, replacing with 0")
            X = np.nan_to_num(X, nan=0.0)

        return X, y, valid_features


class SingleFeatureAnalyzer:
    """
    Analyzes individual features for predictive power.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def compute_roc_auc(
        self,
        X_feature: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """
        Compute ROC-AUC using single-feature LogisticRegression with 5-fold CV.
        """
        X_feature = np.asarray(X_feature, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(y, dtype=np.int64)

        if len(np.unique(y)) < 2:
            return 0.5

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_feature)

        clf = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            class_weight="balanced",
        )

        try:
            y_proba = cross_val_predict(clf, X_scaled, y, cv=5, method="predict_proba")[:, 1]
            return float(roc_auc_score(y, y_proba))
        except Exception as e:
            logger.error(f"ROC-AUC computation failed: {e}")
            return 0.5

    def compute_cohens_d(
        self,
        X_feature: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """
        Compute Cohen's d effect size between two groups.

        Cohen's d = (mean1 - mean2) / pooled_std
        """
        X_feature = np.asarray(X_feature, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        group1 = X_feature[y == 1]
        group0 = X_feature[y == 0]

        if len(group0) == 0 or len(group1) == 0:
            return 0.0

        mean1 = np.mean(group1)
        mean0 = np.mean(group0)
        std1 = np.std(group1, ddof=1)
        std0 = np.std(group0, ddof=1)

        n1 = len(group1)
        n0 = len(group0)

        pooled_std = np.sqrt(
            ((n1 - 1) * std1**2 + (n0 - 1) * std0**2) / (n1 + n0 - 2)
        )

        if pooled_std < 1e-10:
            return 0.0

        return float((mean1 - mean0) / pooled_std)

    def compute_spearman_r(
        self,
        X_feature: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """
        Compute Spearman rank correlation with label.
        """
        X_feature = np.asarray(X_feature, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        rho, _ = stats.spearmanr(X_feature, y)
        return float(rho) if not np.isnan(rho) else 0.0

    def analyze_feature(
        self,
        X_feature: np.ndarray,
        y: np.ndarray,
        feature_name: str,
    ) -> Dict[str, Any]:
        """
        Complete analysis of a single feature.

        Returns
        -------
        dict with roc_auc, cohens_d, spearman_r, feature_name
        """
        return {
            "feature_name": feature_name,
            "roc_auc": self.compute_roc_auc(X_feature, y),
            "cohens_d": self.compute_cohens_d(X_feature, y),
            "spearman_r": self.compute_spearman_r(X_feature, y),
        }

    def analyze_all_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Analyze all features individually.

        Returns
        -------
        list of dicts with analysis results for each feature
        """
        results = []
        for i, name in enumerate(feature_names):
            logger.info(f"Analyzing feature: {name}")
            result = self.analyze_feature(X[:, i], y, name)
            results.append(result)
        return results


class FeatureSetComparator:
    """
    Compares different feature sets using classifiers.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def evaluate_feature_set(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        classifier_name: str = "random_forest",
    ) -> Dict[str, Any]:
        """
        Evaluate a feature set using cross-validation.

        Returns
        -------
        dict with roc_auc, f1_score, feature_importance
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        if classifier_name == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                class_weight="balanced",
            )
        elif classifier_name == "logistic_regression":
            clf = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight="balanced",
            )
        else:
            raise ValueError(f"Unknown classifier: {classifier_name}")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        y_proba = cross_val_predict(clf, X_scaled, y, cv=5, method="predict_proba")[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y, y_proba))
        f1 = float(f1_score(y, y_pred, zero_division=0))

        clf.fit(X_scaled, y)
        importances = clf.feature_importances_ if hasattr(clf, "feature_importances_") else None

        feature_importance = {}
        if importances is not None:
            for i, name in enumerate(feature_names):
                feature_importance[name] = float(importances[i])

        return {
            "roc_auc": roc_auc,
            "f1_score": f1,
            "n_features": len(feature_names),
            "feature_names": feature_names,
            "feature_importance": feature_importance,
        }


class AblationAnalyzer:
    """
    Performs ablation study by incrementally adding feature sets.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.comparator = FeatureSetComparator(random_state=random_state)

    def run_ablation(
        self,
        df: pd.DataFrame,
        baseline_features: List[str],
        feature_groups: Dict[str, List[str]],
        y: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Run ablation study.

        Parameters
        ----------
        df : DataFrame with all features
        baseline_features : list of baseline feature names
        feature_groups : dict of {group_name: feature_names}
        y : labels

        Returns
        -------
        list of dicts with ablation results
        """
        results = []

        valid_baseline = [f for f in baseline_features if f in df.columns]
        X_baseline = df[valid_baseline].values.astype(np.float64)

        baseline_result = self.comparator.evaluate_feature_set(
            X_baseline, y, valid_baseline
        )
        results.append({
            "configuration": "Baseline",
            "features": valid_baseline,
            "n_features": len(valid_baseline),
            "roc_auc": baseline_result["roc_auc"],
            "f1_score": baseline_result["f1_score"],
            "delta_auc": 0.0,
        })

        for group_name, group_features in feature_groups.items():
            valid_group = [f for f in group_features if f in df.columns]
            valid_all = valid_baseline + valid_group

            X_all = df[valid_all].values.astype(np.float64)

            result = self.comparator.evaluate_feature_set(X_all, y, valid_all)

            delta_auc = result["roc_auc"] - baseline_result["roc_auc"]

            results.append({
                "configuration": f"Baseline + {group_name}",
                "features": valid_all,
                "n_features": len(valid_all),
                "roc_auc": result["roc_auc"],
                "f1_score": result["f1_score"],
                "delta_auc": delta_auc,
            })

        all_features = valid_baseline.copy()
        for group_features in feature_groups.values():
            all_features.extend([f for f in group_features if f not in all_features])

        X_all = df[all_features].values.astype(np.float64)
        result = self.comparator.evaluate_feature_set(X_all, y, all_features)
        delta_auc = result["roc_auc"] - baseline_result["roc_auc"]

        results.append({
            "configuration": "Baseline + All Graph",
            "features": all_features,
            "n_features": len(all_features),
            "roc_auc": result["roc_auc"],
            "f1_score": result["f1_score"],
            "delta_auc": delta_auc,
        })

        return results


class FeatureRanker:
    """
    Ranks features by predictive usefulness.
    """

    def __init__(self):
        pass

    def rank_by_roc_auc(
        self,
        analysis_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Rank features by ROC-AUC score.

        Returns
        -------
        sorted list of dicts with feature_name and roc_auc, descending
        """
        ranked = sorted(analysis_results, key=lambda x: x["roc_auc"], reverse=True)
        for i, item in enumerate(ranked):
            item["rank"] = i + 1
        return ranked

    def rank_by_abs_cohens_d(
        self,
        analysis_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Rank features by absolute Cohen's d.

        Returns
        -------
        sorted list of dicts with feature_name and cohens_d, descending
        """
        ranked = sorted(
            analysis_results,
            key=lambda x: abs(x["cohens_d"]),
            reverse=True,
        )
        for i, item in enumerate(ranked):
            item["rank"] = i + 1
        return ranked

    def rank_by_abs_spearman(
        self,
        analysis_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Rank features by absolute Spearman correlation.

        Returns
        -------
        sorted list of dicts with feature_name and spearman_r, descending
        """
        ranked = sorted(
            analysis_results,
            key=lambda x: abs(x["spearman_r"]),
            reverse=True,
        )
        for i, item in enumerate(ranked):
            item["rank"] = i + 1
        return ranked


class FeatureBenchmark:
    """
    Main orchestrator for feature benchmarking.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.loader = FeatureBenchmarkLoader()
        self.analyzer = SingleFeatureAnalyzer(random_state=random_state)
        self.set_comparator = FeatureSetComparator(random_state=random_state)
        self.ablation_analyzer = AblationAnalyzer(random_state=random_state)
        self.ranker = FeatureRanker()

    def run_individual_analysis(
        self,
        df: pd.DataFrame,
        graph_features: List[str],
        y: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Run Scenario 1: Individual feature analysis.
        """
        logger.info("Running individual feature analysis...")
        valid_features = [f for f in graph_features if f in df.columns]
        X = df[valid_features].values.astype(np.float64)
        return self.analyzer.analyze_all_features(X, y, valid_features)

    def run_set_comparison(
        self,
        df: pd.DataFrame,
        feature_sets: Dict[str, List[str]],
        y: np.ndarray,
    ) -> Dict[str, Dict]:
        """
        Run Scenario 2: Feature set comparison.
        """
        logger.info("Running feature set comparison...")
        results = {}
        for set_name, features in feature_sets.items():
            valid_features = [f for f in features if f in df.columns]
            if not valid_features:
                logger.warning(f"No valid features for set: {set_name}")
                continue
            X = df[valid_features].values.astype(np.float64)
            result = self.set_comparator.evaluate_feature_set(X, y, valid_features)
            results[set_name] = result
        return results

    def run_ablation(
        self,
        df: pd.DataFrame,
        baseline_features: List[str],
        feature_groups: Dict[str, List[str]],
        y: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Run Scenario 3: Ablation study.
        """
        logger.info("Running ablation study...")
        return self.ablation_analyzer.run_ablation(
            df, baseline_features, feature_groups, y
        )

    def run_full_benchmark(
        self,
        pipeline_csv: str = "data/features/pipeline_scores_with_entropy.csv",
        graph_advanced_csv: str = "data/features/bhaskar_graph_features_v2.csv",
        graph_structural_csv: str = "data/features/graph_scores.csv",
    ) -> Dict[str, Any]:
        """
        Run complete feature benchmark.

        Returns
        -------
        comprehensive benchmark results
        """
        logger.info("Starting full feature benchmark...")

        df = self.loader.load_all_features(pipeline_csv, graph_advanced_csv, graph_structural_csv)
        logger.info(f"Merged DataFrame: {len(df)} rows, {len(df.columns)} cols")

        y = df["label"].values.astype(np.int64)
        feature_sets = self.loader.get_feature_sets()
        all_graph_features = self.loader.get_all_graph_features()

        individual_results = self.run_individual_analysis(df, all_graph_features, y)

        set_results = self.run_set_comparison(df, feature_sets, y)

        ablation_results = self.run_ablation(
            df,
            feature_sets["Baseline"],
            {
                "Graph-Advanced": feature_sets["Graph-Advanced"],
                "Graph-Structural": feature_sets["Graph-Structural"],
            },
            y,
        )

        auc_ranking = self.ranker.rank_by_roc_auc(individual_results)
        cohens_d_ranking = self.ranker.rank_by_abs_cohens_d(individual_results)
        spearman_ranking = self.ranker.rank_by_abs_spearman(individual_results)

        metadata = {
            "n_samples": len(y),
            "n_coherent": int(y.sum()),
            "n_incoherent": int((1 - y).sum()),
            "n_graph_features": len(all_graph_features),
            "feature_sets": feature_sets,
        }

        return {
            "metadata": metadata,
            "individual_analysis": individual_results,
            "set_comparison": set_results,
            "ablation_study": ablation_results,
            "auc_ranking": auc_ranking,
            "cohens_d_ranking": cohens_d_ranking,
            "spearman_ranking": spearman_ranking,
        }

    def generate_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate text report from benchmark results.
        """
        lines = []
        lines.append("=" * 80)
        lines.append("FEATURE BENCHMARK RESULTS")
        lines.append("=" * 80)
        lines.append("")

        meta = results.get("metadata", {})
        lines.append(f"Total samples: {meta.get('n_samples', 'N/A')}")
        lines.append(f"Coherent: {meta.get('n_coherent', 'N/A')}")
        lines.append(f"Incoherent: {meta.get('n_incoherent', 'N/A')}")
        lines.append(f"Graph features evaluated: {meta.get('n_graph_features', 'N/A')}")
        lines.append("")

        lines.append("-" * 80)
        lines.append("SCENARIO 1: INDIVIDUAL FEATURE RANKING")
        lines.append("-" * 80)
        header = f"{'Rank':<6} {'Feature':<30} {'ROC-AUC':>10} {'Cohen d':>10} {'Spearman':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for item in results.get("auc_ranking", []):
            lines.append(
                f"{item['rank']:<6} "
                f"{item['feature_name']:<30} "
                f"{item['roc_auc']:>10.4f} "
                f"{item['cohens_d']:>10.4f} "
                f"{item['spearman_r']:>10.4f}"
            )
        lines.append("")

        lines.append("-" * 80)
        lines.append("SCENARIO 2: FEATURE SET COMPARISON")
        lines.append("-" * 80)
        header = f"{'Feature Set':<20} {'Features':>10} {'ROC-AUC':>10} {'F1-Score':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for set_name, result in results.get("set_comparison", {}).items():
            lines.append(
                f"{set_name:<20} "
                f"{result['n_features']:>10} "
                f"{result['roc_auc']:>10.4f} "
                f"{result['f1_score']:>10.4f}"
            )
        lines.append("")

        lines.append("-" * 80)
        lines.append("SCENARIO 3: ABLATION STUDY")
        lines.append("-" * 80)
        header = f"{'Configuration':<35} {'Features':>10} {'ROC-AUC':>10} {'Delta':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for item in results.get("ablation_study", []):
            lines.append(
                f"{item['configuration']:<35} "
                f"{item['n_features']:>10} "
                f"{item['roc_auc']:>10.4f} "
                f"{item['delta_auc']:>+10.4f}"
            )
        lines.append("")

        lines.append("-" * 80)
        lines.append("KEY FINDINGS")
        lines.append("-" * 80)

        set_comp = results.get("set_comparison", {})
        baseline_auc = set_comp.get("Baseline", {}).get("roc_auc", 0)
        advanced_auc = set_comp.get("Graph-Advanced", {}).get("roc_auc", 0)
        structural_auc = set_comp.get("Graph-Structural", {}).get("roc_auc", 0)
        combined_auc = set_comp.get("Combined", {}).get("roc_auc", 0)

        if baseline_auc > 0:
            advanced_delta = advanced_auc - baseline_auc
            structural_delta = structural_auc - baseline_auc
            combined_delta = combined_auc - baseline_auc

            lines.append(f"1. Graph-Advanced features: {advanced_delta:+.4f} AUC vs Baseline")
            lines.append(f"2. Graph-Structural features: {structural_delta:+.4f} AUC vs Baseline")
            lines.append(f"3. Combined features: {combined_delta:+.4f} AUC vs Baseline")

        auc_ranking = results.get("auc_ranking", [])
        if auc_ranking:
            best = auc_ranking[0]
            lines.append(f"4. Best individual graph feature: {best['feature_name']} (ROC-AUC: {best['roc_auc']:.4f})")

        lines.append("")
        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")

        return report
