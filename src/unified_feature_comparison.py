"""Unified Feature Comparison for coherence prediction models.

This module provides UnifiedFeatureComparison, FeatureContributionAnalyzer,
and FeatureSetBenchmark for comparing different feature sets and analyzing
their contributions to coherence prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import OrderedDict
import json


class UnifiedFeatureComparison:
    """Compares different feature sets for coherence prediction."""
    
    def __init__(self, feature_sets: Dict[str, pd.DataFrame], labels: pd.Series,
                 feature_names: Optional[Dict[str, List[str]]] = None):
        """
        Initialize UnifiedFeatureComparison.
        
        Args:
            feature_sets: Dict mapping feature set name to DataFrame of features
            labels: True labels
            feature_names: Optional dict mapping feature set name to list of feature names
        """
        self.feature_sets = feature_sets
        self.labels = labels.values if hasattr(labels, 'values') else labels
        self.feature_names = feature_names or {}
        
        self._validate_feature_sets()
    
    def _validate_feature_sets(self):
        """Validate that all feature sets have the same number of examples."""
        n_examples = len(self.labels)
        for name, features in self.feature_sets.items():
            if len(features) != n_examples:
                raise ValueError(f"Feature set '{name}' has {len(features)} examples, expected {n_examples}")
    
    def get_feature_set_summary(self) -> pd.DataFrame:
        """
        Get summary statistics for each feature set.
        
        Returns:
            DataFrame with summary statistics
        """
        summaries = []
        
        for name, features in self.feature_sets.items():
            if isinstance(features, pd.DataFrame):
                n_features = features.shape[1]
                feature_names = features.columns.tolist()
            else:
                n_features = features.shape[1] if features.ndim > 1 else 1
                feature_names = self.feature_names.get(name, [f'feature_{i}' for i in range(n_features)])
            
            summary = {
                'feature_set': name,
                'n_features': n_features,
                'n_examples': len(features),
                'feature_names': feature_names
            }
            
            if isinstance(features, pd.DataFrame):
                summary['mean_values'] = features.mean().to_dict()
                summary['std_values'] = features.std().to_dict()
            else:
                summary['mean_values'] = {f'feature_{i}': float(np.mean(features[:, i])) 
                                         for i in range(n_features)}
                summary['std_values'] = {f'feature_{i}': float(np.std(features[:, i])) 
                                        for i in range(n_features)}
            
            summaries.append(summary)
        
        return pd.DataFrame(summaries)
    
    def compute_feature_correlations(self) -> Dict[str, pd.DataFrame]:
        """
        Compute correlations between features within each feature set.
        
        Returns:
            Dict mapping feature set name to correlation matrix DataFrame
        """
        correlations = {}
        
        for name, features in self.feature_sets.items():
            if isinstance(features, pd.DataFrame):
                corr_matrix = features.corr()
            else:
                corr_matrix = pd.DataFrame(np.corrcoef(features.T))
                if self.feature_names and name in self.feature_names:
                    corr_matrix.columns = self.feature_names[name]
                    corr_matrix.index = self.feature_names[name]
            
            correlations[name] = corr_matrix
        
        return correlations
    
    def compute_feature_overlap(self) -> pd.DataFrame:
        """
        Compute overlap between feature sets (common features).
        
        Returns:
            DataFrame with overlap information
        """
        overlap_data = []
        
        feature_set_names = list(self.feature_sets.keys())
        
        for i in range(len(feature_set_names)):
            for j in range(i + 1, len(feature_set_names)):
                name1 = feature_set_names[i]
                name2 = feature_set_names[j]
                
                features1 = self.feature_sets[name1]
                features2 = self.feature_sets[name2]
                
                if isinstance(features1, pd.DataFrame) and isinstance(features2, pd.DataFrame):
                    common_features = set(features1.columns) & set(features2.columns)
                    n_common = len(common_features)
                else:
                    n_common = 0
                    common_features = set()
                
                overlap_data.append({
                    'feature_set_1': name1,
                    'feature_set_2': name2,
                    'n_common_features': n_common,
                    'common_features': list(common_features) if common_features else []
                })
        
        return pd.DataFrame(overlap_data)


class FeatureContributionAnalyzer:
    """Analyzes the contribution of different feature groups."""
    
    def __init__(self, features: pd.DataFrame, labels: pd.Series,
                 feature_groups: Optional[Dict[str, List[str]]] = None):
        """
        Initialize FeatureContributionAnalyzer.
        
        Args:
            features: Feature DataFrame
            labels: True labels
            feature_groups: Optional dict mapping group name to list of feature names
        """
        self.features = features
        self.labels = labels.values if hasattr(labels, 'values') else labels
        self.feature_groups = feature_groups or {}
        
        if not self.feature_groups and isinstance(features, pd.DataFrame):
            self.feature_groups = {'all': features.columns.tolist()}
    
    def analyze_group_contributions(self) -> Dict:
        """
        Analyze contribution of each feature group.
        
        Returns:
            Dict with group contribution analysis
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
        
        results = {}
        
        for group_name, feature_list in self.feature_groups.items():
            if isinstance(self.features, pd.DataFrame):
                group_features = self.features[feature_list]
            else:
                feature_indices = [i for i, name in enumerate(self.features.columns) 
                                 if name in feature_list]
                group_features = self.features.iloc[:, feature_indices]
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(group_features)
            
            model = LogisticRegression(max_iter=1000, random_state=42)
            
            cv_scores = cross_val_score(model, X_scaled, self.labels, cv=5, scoring='roc_auc')
            
            model.fit(X_scaled, self.labels)
            feature_importance = np.abs(model.coef_[0])
            
            results[group_name] = {
                'n_features': len(feature_list),
                'mean_auc': float(np.mean(cv_scores)),
                'std_auc': float(np.std(cv_scores)),
                'feature_importance': dict(zip(feature_list, feature_importance.tolist())),
                'feature_list': feature_list
            }
        
        return results
    
    def compute_feature_importance_ranking(self) -> pd.DataFrame:
        """
        Compute feature importance ranking across all features.
        
        Returns:
            DataFrame with feature importance rankings
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
        if isinstance(self.features, pd.DataFrame):
            feature_names = self.features.columns.tolist()
            X = self.features.values
        else:
            feature_names = [f'feature_{i}' for i in range(self.features.shape[1])]
            X = self.features
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_scaled, self.labels)
        
        importance = np.abs(model.coef_[0])
        
        ranking = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        ranking['rank'] = range(1, len(ranking) + 1)
        
        return ranking
    
    def analyze_feature_redundancy(self) -> Dict:
        """
        Analyze redundancy between features.
        
        Returns:
            Dict with redundancy analysis
        """
        if isinstance(self.features, pd.DataFrame):
            corr_matrix = self.features.corr()
        else:
            corr_matrix = pd.DataFrame(np.corrcoef(self.features.T))
        
        high_corr_pairs = []
        n_features = corr_matrix.shape[0]
        
        for i in range(n_features):
            for j in range(i + 1, n_features):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) > 0.7:
                    high_corr_pairs.append({
                        'feature_1': corr_matrix.index[i],
                        'feature_2': corr_matrix.columns[j],
                        'correlation': float(corr)
                    })
        
        return {
            'n_high_corr_pairs': len(high_corr_pairs),
            'high_corr_pairs': high_corr_pairs,
            'mean_abs_correlation': float(np.mean(np.abs(corr_matrix.values[np.triu_indices(n_features, k=1)])))
        }


class FeatureSetBenchmark:
    """Benchmarks different feature sets for coherence prediction."""
    
    def __init__(self, feature_sets: Dict[str, pd.DataFrame], labels: pd.Series):
        """
        Initialize FeatureSetBenchmark.
        
        Args:
            feature_sets: Dict mapping feature set name to DataFrame of features
            labels: True labels
        """
        self.feature_sets = feature_sets
        self.labels = labels.values if hasattr(labels, 'values') else labels
    
    def benchmark_all_feature_sets(self) -> pd.DataFrame:
        """
        Benchmark all feature sets.
        
        Returns:
            DataFrame with benchmark results
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
        
        results = []
        
        for name, features in self.feature_sets.items():
            if isinstance(features, pd.DataFrame):
                X = features.values
            else:
                X = features
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            model = LogisticRegression(max_iter=1000, random_state=42)
            
            cv_scores = cross_val_score(model, X_scaled, self.labels, cv=5, scoring='roc_auc')
            
            results.append({
                'feature_set': name,
                'n_features': X.shape[1],
                'mean_auc': float(np.mean(cv_scores)),
                'std_auc': float(np.std(cv_scores)),
                'min_auc': float(np.min(cv_scores)),
                'max_auc': float(np.max(cv_scores))
            })
        
        return pd.DataFrame(results)
    
    def compare_feature_sets(self, baseline_name: str, comparison_names: List[str]) -> pd.DataFrame:
        """
        Compare feature sets against a baseline.
        
        Args:
            baseline_name: Name of baseline feature set
            comparison_names: Names of feature sets to compare
            
        Returns:
            DataFrame with comparison results
        """
        if baseline_name not in self.feature_sets:
            raise ValueError(f"Baseline feature set '{baseline_name}' not found")
        
        benchmark_df = self.benchmark_all_feature_sets()
        
        baseline_row = benchmark_df[benchmark_df['feature_set'] == baseline_name]
        if baseline_row.empty:
            raise ValueError(f"Baseline '{baseline_name}' not found in benchmark results")
        
        baseline_auc = baseline_row['mean_auc'].values[0]
        
        comparisons = []
        for comp_name in comparison_names:
            if comp_name not in self.feature_sets:
                continue
            
            comp_row = benchmark_df[benchmark_df['feature_set'] == comp_name]
            if comp_row.empty:
                continue
            
            comp_auc = comp_row['mean_auc'].values[0]
            auc_diff = comp_auc - baseline_auc
            relative_improvement = (auc_diff / baseline_auc) * 100 if baseline_auc > 0 else 0
            
            comparisons.append({
                'feature_set': comp_name,
                'baseline': baseline_name,
                'baseline_auc': float(baseline_auc),
                'comparison_auc': float(comp_auc),
                'auc_difference': float(auc_diff),
                'relative_improvement_pct': float(relative_improvement)
            })
        
        return pd.DataFrame(comparisons)
    
    def analyze_feature_set_synergy(self) -> Dict:
        """
        Analyze synergy between feature sets when combined.
        
        Returns:
            Dict with synergy analysis
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
        
        feature_set_names = list(self.feature_sets.keys())
        synergy_results = {}
        
        for i in range(len(feature_set_names)):
            for j in range(i + 1, len(feature_set_names)):
                name1 = feature_set_names[i]
                name2 = feature_set_names[j]
                
                features1 = self.feature_sets[name1]
                features2 = self.feature_sets[name2]
                
                if isinstance(features1, pd.DataFrame) and isinstance(features2, pd.DataFrame):
                    combined = pd.concat([features1, features2], axis=1)
                else:
                    combined = np.hstack([features1, features2])
                
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(combined)
                
                model = LogisticRegression(max_iter=1000, random_state=42)
                cv_scores = cross_val_score(model, X_scaled, self.labels, cv=5, scoring='roc_auc')
                
                combined_auc = float(np.mean(cv_scores))
                
                scaler1 = StandardScaler()
                X1_scaled = scaler1.fit_transform(features1)
                model1 = LogisticRegression(max_iter=1000, random_state=42)
                cv_scores1 = cross_val_score(model1, X1_scaled, self.labels, cv=5, scoring='roc_auc')
                auc1 = float(np.mean(cv_scores1))
                
                scaler2 = StandardScaler()
                X2_scaled = scaler2.fit_transform(features2)
                model2 = LogisticRegression(max_iter=1000, random_state=42)
                cv_scores2 = cross_val_score(model2, X2_scaled, self.labels, cv=5, scoring='roc_auc')
                auc2 = float(np.mean(cv_scores2))
                
                expected_auc = max(auc1, auc2)
                synergy = combined_auc - expected_auc
                
                synergy_results[f"{name1}+{name2}"] = {
                    'auc_set1': auc1,
                    'auc_set2': auc2,
                    'auc_combined': combined_auc,
                    'synergy': float(synergy),
                    'synergy_pct': float((synergy / expected_auc) * 100) if expected_auc > 0 else 0
                }
        
        return synergy_results


class UnifiedComparisonPipeline:
    """Complete pipeline for unified feature comparison."""
    
    def __init__(self, feature_sets: Dict[str, pd.DataFrame], labels: pd.Series,
                 feature_groups: Optional[Dict[str, Dict[str, List[str]]]] = None):
        """
        Initialize UnifiedComparisonPipeline.
        
        Args:
            feature_sets: Dict mapping feature set name to DataFrame of features
            labels: True labels
            feature_groups: Optional dict mapping feature set name to group definitions
        """
        self.feature_sets = feature_sets
        self.labels = labels
        self.feature_groups = feature_groups or {}
    
    def run_full_comparison(self) -> Dict:
        """
        Run complete unified feature comparison.
        
        Returns:
            Dict with all comparison results
        """
        comparison = UnifiedFeatureComparison(self.feature_sets, self.labels)
        
        benchmark = FeatureSetBenchmark(self.feature_sets, self.labels)
        benchmark_results = benchmark.benchmark_all_feature_sets()
        synergy_results = benchmark.analyze_feature_set_synergy()
        
        contribution_analyses = {}
        for name, features in self.feature_sets.items():
            groups = self.feature_groups.get(name, None)
            analyzer = FeatureContributionAnalyzer(features, self.labels, groups)
            contribution_analyses[name] = {
                'group_contributions': analyzer.analyze_group_contributions(),
                'feature_ranking': analyzer.compute_feature_importance_ranking().to_dict('records'),
                'redundancy': analyzer.analyze_feature_redundancy()
            }
        
        correlations = comparison.compute_feature_correlations()
        correlation_summaries = {}
        for name, corr in correlations.items():
            if isinstance(corr, pd.DataFrame):
                upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                correlation_summaries[name] = {
                    'mean_correlation': float(upper_tri.stack().mean()) if not upper_tri.stack().empty else 0.0,
                    'max_correlation': float(upper_tri.stack().max()) if not upper_tri.stack().empty else 0.0,
                    'n_high_corr_pairs': int((upper_tri.stack().abs() > 0.7).sum()) if not upper_tri.stack().empty else 0
                }
        
        return {
            'benchmark_results': benchmark_results.to_dict('records'),
            'synergy_results': synergy_results,
            'contribution_analyses': contribution_analyses,
            'correlation_summaries': correlation_summaries
        }
    
    def generate_report(self, results: Dict) -> str:
        """
        Generate human-readable report from comparison results.
        
        Args:
            results: Results from run_full_comparison
            
        Returns:
            Report string
        """
        lines = ["=" * 60]
        lines.append("UNIFIED FEATURE COMPARISON REPORT")
        lines.append("=" * 60)
        
        lines.append("\n1. BENCHMARK RESULTS")
        lines.append("-" * 40)
        for benchmark in results['benchmark_results']:
            lines.append(f"\n{benchmark['feature_set']}:")
            lines.append(f"  Features: {benchmark['n_features']}")
            lines.append(f"  AUC: {benchmark['mean_auc']:.4f} +/- {benchmark['std_auc']:.4f}")
        
        lines.append("\n2. SYNERGY ANALYSIS")
        lines.append("-" * 40)
        for pair_name, synergy in results['synergy_results'].items():
            lines.append(f"\n{pair_name}:")
            lines.append(f"  AUC Set 1: {synergy['auc_set1']:.4f}")
            lines.append(f"  AUC Set 2: {synergy['auc_set2']:.4f}")
            lines.append(f"  AUC Combined: {synergy['auc_combined']:.4f}")
            lines.append(f"  Synergy: {synergy['synergy']:.4f} ({synergy['synergy_pct']:.2f}%)")
        
        lines.append("\n3. CORRELATION ANALYSIS")
        lines.append("-" * 40)
        for name, corr_summary in results['correlation_summaries'].items():
            lines.append(f"\n{name}:")
            lines.append(f"  Mean Correlation: {corr_summary['mean_correlation']:.4f}")
            lines.append(f"  Max Correlation: {corr_summary['max_correlation']:.4f}")
            lines.append(f"  High Correlation Pairs: {corr_summary['n_high_corr_pairs']}")
        
        lines.append("\n4. TOP FEATURES BY IMPORTANCE")
        lines.append("-" * 40)
        for name, analysis in results['contribution_analyses'].items():
            lines.append(f"\n{name}:")
            ranking = analysis['feature_ranking'][:5]
            for feat in ranking:
                lines.append(f"  {feat['feature']}: {feat['importance']:.4f}")
        
        lines.append("\n5. FEATURE REDUNDANCY")
        lines.append("-" * 40)
        for name, analysis in results['contribution_analyses'].items():
            redundancy = analysis['redundancy']
            lines.append(f"\n{name}:")
            lines.append(f"  High Correlation Pairs: {redundancy['n_high_corr_pairs']}")
            lines.append(f"  Mean Absolute Correlation: {redundancy['mean_abs_correlation']:.4f}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
