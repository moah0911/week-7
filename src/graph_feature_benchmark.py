"""
Graph Feature Benchmark Module

Evaluates graph features for coherence prediction:
- Density, centrality, PageRank, modularity, fragmentation, community count
- Measures predictive usefulness of each feature
- Determines which graph signals actually matter
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

logger = logging.getLogger(__name__)


class GraphFeatureLoader:
    """
    Loads and merges graph feature CSV files.
    """

    def __init__(self):
        self.feature_categories = {
            "density": ["density_graph", "graph_density"],
            "centrality": ["degree_centrality_max", "avg_degree"],
            "pagerank": ["pagerank_max"],
            "modularity": ["modularity"],
            "fragmentation": [
                "component_count",
                "disconnected_nodes",
                "bridge_node_count",
                "component_ratio",
                "fragmentation_score",
            ],
            "community": ["communities", "largest_community"],
        }

    def load_all_features(
        self,
        graph_features_csv: str = "data/features/graph_features.csv",
        community_csv: str = "data/features/community_features.csv",
        graph_scores_csv: str = "data/features/graph_scores.csv",
        graph_score_csv: str = "data/features/graph_score.csv",
        fragmentation_csv: str = "data/features/fragmentation_features.csv",
    ) -> pd.DataFrame:
        """
        Load all feature CSV files and merge them.

        Parameters
        ----------
        graph_features_csv : path to graph_features.csv
        community_csv : path to community_features.csv
        graph_scores_csv : path to graph_scores.csv
        graph_score_csv : path to graph_score.csv
        fragmentation_csv : path to fragmentation_features.csv

        Returns
        -------
        Merged DataFrame with all features
        """
        dataframes = []

        try:
            df_graph = pd.read_csv(graph_features_csv)
            logger.info(f"Loaded graph_features.csv: {len(df_graph)} rows, {len(df_graph.columns)} cols")
            dataframes.append(df_graph)
        except Exception as e:
            logger.warning(f"Could not load {graph_features_csv}: {e}")

        try:
            df_community = pd.read_csv(community_csv)
            logger.info(f"Loaded community_features.csv: {len(df_community)} rows, {len(df_community.columns)} cols")
            dataframes.append(df_community)
        except Exception as e:
            logger.warning(f"Could not load {community_csv}: {e}")

        try:
            df_graph_scores = pd.read_csv(graph_scores_csv)
            logger.info(f"Loaded graph_scores.csv: {len(df_graph_scores)} rows, {len(df_graph_scores.columns)} cols")
            dataframes.append(df_graph_scores)
        except Exception as e:
            logger.warning(f"Could not load {graph_scores_csv}: {e}")

        try:
            df_graph_score = pd.read_csv(graph_score_csv)
            logger.info(f"Loaded graph_score.csv: {len(df_graph_score)} rows, {len(df_graph_score.columns)} cols")
            dataframes.append(df_graph_score)
        except Exception as e:
            logger.warning(f"Could not load {graph_score_csv}: {e}")

        try:
            df_fragmentation = pd.read_csv(fragmentation_csv)
            logger.info(f"Loaded fragmentation_features.csv: {len(df_fragmentation)} rows, {len(df_fragmentation.columns)} cols")
            dataframes.append(df_fragmentation)
        except Exception as e:
            logger.warning(f"Could not load {fragmentation_csv}: {e}")

        if not dataframes:
            raise ValueError("No feature files could be loaded")

        merged = self.merge_features(dataframes)
        return merged

    def merge_features(self, dataframes: List[pd.DataFrame], on: str = "story_id") -> pd.DataFrame:
        """
        Merge multiple DataFrames on story_id.

        Parameters
        ----------
        dataframes : list of DataFrames to merge
        on : column name to merge on

        Returns
        -------
        Merged DataFrame
        """
        if len(dataframes) == 0:
            raise ValueError("No dataframes to merge")

        merged = dataframes[0]
        for i in range(1, len(dataframes)):
            df = dataframes[i]
            if on in merged.columns and on in df.columns:
                merged = pd.merge(merged, df, on=on, how="outer", suffixes=("", f"_{i}"))
            else:
                logger.warning(f"Cannot merge dataframe {i}: '{on}' not found in both")

        return merged

    def validate_feature_matrix(self, df: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Validate and extract feature matrix.

        Parameters
        ----------
        df : DataFrame with features
        feature_cols : list of feature column names

        Returns
        -------
        X : validated feature matrix
        valid_features : list of valid feature names
        """
        valid_features = [col for col in feature_cols if col in df.columns]
        X = df[valid_features].values.astype(np.float64)

        nan_count = np.isnan(X).sum()
        inf_count = np.isinf(X).sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values, replacing with 0")
            X = np.nan_to_num(X, nan=0.0)
        if inf_count > 0:
            logger.warning(f"Found {inf_count} Inf values, replacing with 0")
            X = np.nan_to_num(X, posinf=0.0, neginf=0.0)

        constant_features = []
        for i, col in enumerate(valid_features):
            if np.std(X[:, i]) < 1e-10:
                constant_features.append(col)
        if constant_features:
            logger.warning(f"Constant features found: {constant_features}")

        return X, valid_features

    def get_feature_categories(self) -> Dict[str, List[str]]:
        """Return feature category mapping."""
        return self.feature_categories.copy()


class SingleFeatureEvaluator:
    """
    Evaluates each feature individually for predictive power.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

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

    def evaluate_feature(
        self,
        X_feature: np.ndarray,
        y: np.ndarray,
        feature_name: str,
    ) -> Dict[str, Any]:
        """
        Evaluate a single feature's predictive power.

        Parameters
        ----------
        X_feature : 1D array of feature values
        y : binary labels (0/1)
        feature_name : name of the feature

        Returns
        -------
        dict with AUC, F1, accuracy, correlation metrics
        """
        X_feature = np.asarray(X_feature, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(y, dtype=np.int64)

        if len(np.unique(y)) < 2:
            return {"error": "Only one class present", "feature_name": feature_name}

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_feature)

        clf = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            class_weight="balanced",
        )

        try:
            y_proba = cross_val_predict(
                clf, X_scaled, y, cv=5, method="predict_proba"
            )[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            auc = float(roc_auc_score(y, y_proba))
            f1 = float(f1_score(y, y_pred, zero_division=0))
            acc = float(accuracy_score(y, y_pred))

            correlations = self._compute_correlations(X_feature.flatten(), y)
            cohens_d = self.compute_cohens_d(X_feature.flatten(), y)

            return {
                "feature_name": feature_name,
                "roc_auc": auc,
                "f1_score": f1,
                "accuracy": acc,
                "cohens_d": cohens_d,
                "pearson": correlations["pearson"],
                "spearman": correlations["spearman"],
                "kendall": correlations["kendall"],
                "n_samples": len(y),
                "n_coherent": int(y.sum()),
                "n_incoherent": int((1 - y).sum()),
            }
        except Exception as e:
            logger.error(f"Failed to evaluate feature {feature_name}: {e}")
            return {
                "feature_name": feature_name,
                "error": str(e),
                "roc_auc": 0.5,
                "f1_score": 0.0,
                "accuracy": 0.5,
            }

    def evaluate_all_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Dict]:
        """
        Evaluate all features individually.

        Parameters
        ----------
        X : feature matrix (n_samples, n_features)
        y : binary labels
        feature_names : list of feature names

        Returns
        -------
        dict of {feature_name: evaluation_results}
        """
        results = {}
        for i, name in enumerate(feature_names):
            logger.info(f"Evaluating feature: {name}")
            results[name] = self.evaluate_feature(X[:, i], y, name)
        return results

    def compute_correlation_with_labels(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Dict]:
        """
        Compute correlation between each feature and labels.

        Returns
        -------
        dict of {feature_name: {pearson, spearman, kendall}}
        """
        correlations = {}
        for i, name in enumerate(feature_names):
            correlations[name] = self._compute_correlations(X[:, i], y)
        return correlations

    def _compute_correlations(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute Pearson, Spearman, and Kendall correlations."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        pearson, _ = stats.pearsonr(x, y)
        spearman, _ = stats.spearmanr(x, y)
        kendall, _ = stats.kendalltau(x, y)

        return {
            "pearson": float(pearson) if not np.isnan(pearson) else 0.0,
            "spearman": float(spearman) if not np.isnan(spearman) else 0.0,
            "kendall": float(kendall) if not np.isnan(kendall) else 0.0,
        }


class FeatureCorrelationAnalyzer:
    """
    Analyzes inter-feature correlations to identify redundancy.
    """

    def __init__(self):
        pass

    def compute_correlation_matrix(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> pd.DataFrame:
        """
        Compute correlation matrix between features.

        Returns
        -------
        DataFrame with correlation matrix
        """
        df = pd.DataFrame(X, columns=feature_names)
        corr_matrix = df.corr()
        return corr_matrix

    def identify_redundant_features(
        self,
        corr_matrix: pd.DataFrame,
        threshold: float = 0.9,
    ) -> List[Tuple[str, str, float]]:
        """
        Identify pairs of highly correlated features.

        Parameters
        ----------
        corr_matrix : correlation matrix
        threshold : correlation threshold for redundancy

        Returns
        -------
        list of (feature1, feature2, correlation) tuples
        """
        redundant = []
        features = corr_matrix.columns.tolist()

        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) >= threshold:
                    redundant.append((features[i], features[j], float(corr)))

        return redundant

    def compute_feature_variance(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """
        Compute variance for each feature.

        Returns
        -------
        dict of {feature_name: variance}
        """
        variances = {}
        for i, name in enumerate(feature_names):
            var = float(np.var(X[:, i]))
            variances[name] = var
        return variances

    def get_low_variance_features(
        self,
        variances: Dict[str, float],
        threshold: float = 1e-6,
    ) -> List[str]:
        """Return features with variance below threshold."""
        return [name for name, var in variances.items() if var < threshold]


class FeatureImportanceRanker:
    """
    Ranks features by predictive power.
    """

    def __init__(self):
        pass

    def rank_by_auc(
        self,
        evaluation_results: Dict[str, Dict],
    ) -> List[Tuple[str, float]]:
        """
        Rank features by ROC-AUC score.

        Returns
        -------
        sorted list of (feature_name, auc) tuples, descending
        """
        rankings = []
        for name, result in evaluation_results.items():
            if "error" not in result:
                rankings.append((name, result.get("roc_auc", 0.5)))

        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def rank_by_correlation(
        self,
        correlation_results: Dict[str, Dict],
        method: str = "spearman",
    ) -> List[Tuple[str, float]]:
        """
        Rank features by correlation strength with labels.

        Parameters
        ----------
        correlation_results : dict from SingleFeatureEvaluator.compute_correlation_with_labels
        method : 'pearson', 'spearman', or 'kendall'

        Returns
        -------
        sorted list of (feature_name, abs_correlation) tuples, descending
        """
        rankings = []
        for name, corr in correlation_results.items():
            value = abs(corr.get(method, 0.0))
            rankings.append((name, value))

        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def generate_final_ranking(
        self,
        auc_ranking: List[Tuple[str, float]],
        correlation_ranking: List[Tuple[str, float]],
    ) -> List[Dict[str, Any]]:
        """
        Generate combined ranking from AUC and correlation.

        Returns
        -------
        list of dicts with feature_name, auc_rank, corr_rank, combined_score
        """
        auc_ranks = {name: rank + 1 for rank, (name, _) in enumerate(auc_ranking)}
        corr_ranks = {name: rank + 1 for rank, (name, _) in enumerate(correlation_ranking)}

        all_features = set(auc_ranks.keys()) | set(corr_ranks.keys())
        combined = []

        for name in all_features:
            auc_rank = auc_ranks.get(name, len(auc_ranks) + 1)
            corr_rank = corr_ranks.get(name, len(corr_ranks) + 1)
            combined_score = (auc_rank + corr_rank) / 2.0

            combined.append({
                "feature_name": name,
                "auc_rank": auc_rank,
                "corr_rank": corr_rank,
                "combined_score": combined_score,
            })

        combined.sort(key=lambda x: x["combined_score"])
        return combined


class GraphFeatureBenchmark:
    """
    Main benchmark orchestrator for graph feature evaluation.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.loader = GraphFeatureLoader()
        self.evaluator = SingleFeatureEvaluator(random_state=random_state)
        self.correlation_analyzer = FeatureCorrelationAnalyzer()
        self.ranker = FeatureImportanceRanker()

    def run_single_feature_benchmark(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        """
        Run comprehensive single-feature benchmark.

        Returns
        -------
        dict with evaluation_results, correlation_results, rankings
        """
        logger.info("Running single-feature benchmark...")

        evaluation_results = self.evaluator.evaluate_all_features(X, y, feature_names)

        correlation_results = self.evaluator.compute_correlation_with_labels(X, y, feature_names)

        auc_ranking = self.ranker.rank_by_auc(evaluation_results)
        spearman_ranking = self.ranker.rank_by_correlation(correlation_results, method="spearman")
        final_ranking = self.ranker.generate_final_ranking(auc_ranking, spearman_ranking)

        return {
            "evaluation_results": evaluation_results,
            "correlation_results": correlation_results,
            "auc_ranking": auc_ranking,
            "spearman_ranking": spearman_ranking,
            "final_ranking": final_ranking,
        }

    def run_category_benchmark(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        category_mapping: Dict[str, List[str]],
    ) -> Dict[str, Dict]:
        """
        Run benchmark grouped by feature categories.

        Returns
        -------
        dict of {category: {mean_auc, best_feature, features}}
        """
        logger.info("Running category benchmark...")

        single_results = self.evaluator.evaluate_all_features(X, y, feature_names)

        category_results = {}
        for category, features in category_mapping.items():
            valid_features = [f for f in features if f in feature_names]
            if not valid_features:
                continue

            aucs = []
            best_feature = None
            best_auc = 0.0

            for feat in valid_features:
                if feat in single_results and "error" not in single_results[feat]:
                    auc = single_results[feat]["roc_auc"]
                    aucs.append(auc)
                    if auc > best_auc:
                        best_auc = auc
                        best_feature = feat

            category_results[category] = {
                "features": valid_features,
                "n_features": len(valid_features),
                "mean_auc": float(np.mean(aucs)) if aucs else 0.5,
                "best_feature": best_feature,
                "best_auc": best_auc,
            }

        return category_results

    def run_full_benchmark(
        self,
        graph_features_csv: str = "data/features/graph_features.csv",
        community_csv: str = "data/features/community_features.csv",
        graph_scores_csv: str = "data/features/graph_scores.csv",
        graph_score_csv: str = "data/features/graph_score.csv",
        fragmentation_csv: str = "data/features/fragmentation_features.csv",
    ) -> Dict[str, Any]:
        """
        Run complete graph feature benchmark.

        Returns
        -------
        comprehensive benchmark results
        """
        logger.info("Starting full graph feature benchmark...")

        merged_df = self.loader.load_all_features(
            graph_features_csv, community_csv, graph_scores_csv, graph_score_csv, fragmentation_csv
        )
        logger.info(f"Merged DataFrame: {len(merged_df)} rows, {len(merged_df.columns)} cols")

        if "label" not in merged_df.columns:
            raise ValueError("No 'label' column found in merged data")

        y = merged_df["label"].values.astype(np.int64)

        all_feature_cols = [col for col in merged_df.columns if col not in ["story_id", "label", "sentences"]]
        X, valid_features = self.loader.validate_feature_matrix(merged_df, all_feature_cols)
        logger.info(f"Valid features: {len(valid_features)}")

        single_results = self.run_single_feature_benchmark(X, y, valid_features)

        category_results = self.run_category_benchmark(X, y, valid_features, self.loader.get_feature_categories())

        corr_matrix = self.correlation_analyzer.compute_correlation_matrix(X, valid_features)
        redundant = self.correlation_analyzer.identify_redundant_features(corr_matrix, threshold=0.9)
        variances = self.correlation_analyzer.compute_feature_variance(X, valid_features)
        low_var = self.correlation_analyzer.get_low_variance_features(variances)

        metadata = {
            "n_samples": len(y),
            "n_coherent": int(y.sum()),
            "n_incoherent": int((1 - y).sum()),
            "n_features": len(valid_features),
            "feature_names": valid_features,
        }

        return {
            "metadata": metadata,
            "single_feature_results": single_results,
            "category_results": category_results,
            "correlation_matrix": corr_matrix,
            "redundant_features": redundant,
            "variances": variances,
            "low_variance_features": low_var,
        }

    def generate_report(
        self,
        results: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate text report from benchmark results.

        Returns
        -------
        formatted report string
        """
        lines = []
        lines.append("=" * 70)
        lines.append("GRAPH FEATURE BENCHMARK REPORT")
        lines.append("=" * 70)
        lines.append("")

        meta = results.get("metadata", {})
        lines.append(f"Total samples: {meta.get('n_samples', 'N/A')}")
        lines.append(f"Coherent: {meta.get('n_coherent', 'N/A')}")
        lines.append(f"Incoherent: {meta.get('n_incoherent', 'N/A')}")
        lines.append(f"Features evaluated: {meta.get('n_features', 'N/A')}")
        lines.append("")

        lines.append("-" * 80)
        lines.append("SINGLE FEATURE RANKING (by ROC-AUC)")
        lines.append("-" * 80)
        header = f"{'Rank':<6} {'Feature':<30} {'AUC':>8} {'Cohen d':>10} {'Spearman':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        final_ranking = results.get("single_feature_results", {}).get("final_ranking", [])
        eval_results = results.get("single_feature_results", {}).get("evaluation_results", {})

        for i, item in enumerate(final_ranking[:20], 1):
            name = item["feature_name"]
            res = eval_results.get(name, {})
            auc = res.get("roc_auc", 0.5)
            cohens_d = res.get("cohens_d", 0.0)
            spearman = res.get("spearman", 0.0)
            lines.append(f"{i:<6} {name:<30} {auc:>8.4f} {cohens_d:>10.4f} {spearman:>10.4f}")
        lines.append("")

        lines.append("-" * 70)
        lines.append("CATEGORY ANALYSIS")
        lines.append("-" * 70)
        header = f"{'Category':<20} {'Features':>10} {'Mean AUC':>10} {'Best Feature':<25}"
        lines.append(header)
        lines.append("-" * len(header))

        for cat, res in results.get("category_results", {}).items():
            lines.append(
                f"{cat:<20} {res['n_features']:>10} {res['mean_auc']:>10.4f} {res['best_feature'] or 'N/A':<25}"
            )
        lines.append("")

        redundant = results.get("redundant_features", [])
        if redundant:
            lines.append("-" * 70)
            lines.append("REDUNDANT FEATURE PAIRS (correlation > 0.9)")
            lines.append("-" * 70)
            for f1, f2, corr in redundant[:10]:
                lines.append(f"  {f1} <-> {f2}: {corr:.4f}")
            lines.append("")

        lines.append("=" * 70)
        lines.append("END OF REPORT")
        lines.append("=" * 70)

        report = "\n".join(lines)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")

        return report
