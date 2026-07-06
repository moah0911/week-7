"""Failure Case Analysis for coherence prediction models.

This module provides FailureAnalyzer, ErrorPatternDetector, and PredictionDifficultyAnalyzer
for identifying and analyzing prediction failures, error patterns, and difficult examples.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import Counter
import re


class FailureAnalyzer:
    """Analyzes prediction failures to understand model weaknesses."""
    
    def __init__(self, feature_sets: Dict[str, pd.DataFrame], labels: pd.Series,
                 predictions: Dict[str, np.ndarray], probabilities: Dict[str, np.ndarray]):
        """
        Initialize FailureAnalyzer.
        
        Args:
            feature_sets: Dict mapping feature set name to DataFrame of features
            labels: True labels
            predictions: Dict mapping feature set name to predicted labels
            probabilities: Dict mapping feature set name to predicted probabilities
        """
        self.feature_sets = feature_sets
        self.labels = labels.values if hasattr(labels, 'values') else labels
        self.predictions = predictions
        self.probabilities = probabilities
    
    def find_closest_to_boundary(self, feature_set_name: str, n: int = 10) -> Dict:
        """
        Find examples closest to decision boundary (probability near 0.5).
        
        Args:
            feature_set_name: Name of feature set to analyze
            n: Number of examples to return
            
        Returns:
            Dict with indices, distances, true labels, predictions
        """
        if feature_set_name not in self.probabilities:
            raise ValueError(f"Feature set '{feature_set_name}' not found")
        
        probs = self.probabilities[feature_set_name]
        if probs.ndim > 1:
            probs = probs[:, 1]
        
        distance_to_boundary = np.abs(probs - 0.5)
        closest_indices = np.argsort(distance_to_boundary)[:n]
        
        return {
            'indices': closest_indices.tolist(),
            'distances': distance_to_boundary[closest_indices].tolist(),
            'probabilities': probs[closest_indices].tolist(),
            'true_labels': self.labels[closest_indices].tolist(),
            'predictions': self.predictions[feature_set_name][closest_indices].tolist(),
            'feature_set': feature_set_name
        }
    
    def find_high_confidence_wrong(self, feature_set_name: str, n: int = 10,
                                    threshold: float = 0.7) -> Dict:
        """
        Find examples with high confidence but wrong predictions.
        
        Args:
            feature_set_name: Name of feature set to analyze
            n: Number of examples to return
            threshold: Probability threshold for high confidence
            
        Returns:
            Dict with indices, probabilities, true labels
        """
        if feature_set_name not in self.probabilities:
            raise ValueError(f"Feature set '{feature_set_name}' not found")
        
        probs = self.probabilities[feature_set_name]
        preds = self.predictions[feature_set_name]
        
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        wrong_mask = preds != self.labels
        high_conf_mask = (probs_pos > threshold) | (probs_pos < (1 - threshold))
        failure_mask = wrong_mask & high_conf_mask
        
        failure_indices = np.where(failure_mask)[0]
        
        if len(failure_indices) > n:
            failure_indices = failure_indices[:n]
        
        return {
            'indices': failure_indices.tolist(),
            'probabilities': probs_pos[failure_indices].tolist(),
            'true_labels': self.labels[failure_indices].tolist(),
            'predictions': preds[failure_indices].tolist(),
            'feature_set': feature_set_name
        }
    
    def find_low_confidence_correct(self, feature_set_name: str, n: int = 10,
                                     threshold: float = 0.3) -> Dict:
        """
        Find examples with low confidence but correct predictions.
        
        Args:
            feature_set_name: Name of feature set to analyze
            n: Number of examples to return
            threshold: Probability threshold for low confidence
            
        Returns:
            Dict with indices, probabilities, true labels
        """
        if feature_set_name not in self.probabilities:
            raise ValueError(f"Feature set '{feature_set_name}' not found")
        
        probs = self.probabilities[feature_set_name]
        preds = self.predictions[feature_set_name]
        
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        correct_mask = preds == self.labels
        low_conf_mask = (probs_pos > (0.5 - threshold)) & (probs_pos < (0.5 + threshold))
        success_mask = correct_mask & low_conf_mask
        
        success_indices = np.where(success_mask)[0]
        
        if len(success_indices) > n:
            success_indices = success_indices[:n]
        
        return {
            'indices': success_indices.tolist(),
            'probabilities': probs_pos[success_indices].tolist(),
            'true_labels': self.labels[success_indices].tolist(),
            'predictions': preds[success_indices].tolist(),
            'feature_set': feature_set_name
        }
    
    def compute_failure_statistics(self, feature_set_name: str) -> Dict:
        """
        Compute comprehensive failure statistics for a feature set.
        
        Args:
            feature_set_name: Name of feature set to analyze
            
        Returns:
            Dict with failure statistics
        """
        probs = self.probabilities[feature_set_name]
        preds = self.predictions[feature_set_name]
        
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        wrong_mask = preds != self.labels
        correct_mask = ~wrong_mask
        
        n_total = len(self.labels)
        n_wrong = np.sum(wrong_mask)
        n_correct = np.sum(correct_mask)
        
        if n_total == 0:
            return {'error': 'No examples'}
        
        error_rate = n_wrong / n_total
        
        error_probs = probs_pos[wrong_mask] if n_wrong > 0 else np.array([])
        correct_probs = probs_pos[correct_mask] if n_correct > 0 else np.array([])
        
        stats = {
            'feature_set': feature_set_name,
            'n_total': n_total,
            'n_correct': int(n_correct),
            'n_wrong': int(n_wrong),
            'error_rate': float(error_rate),
            'accuracy': float(1 - error_rate)
        }
        
        if len(error_probs) > 0:
            stats['error_mean_prob'] = float(np.mean(error_probs))
            stats['error_std_prob'] = float(np.std(error_probs))
        else:
            stats['error_mean_prob'] = 0.0
            stats['error_std_prob'] = 0.0
        
        if len(correct_probs) > 0:
            stats['correct_mean_prob'] = float(np.mean(correct_probs))
            stats['correct_std_prob'] = float(np.std(correct_probs))
        else:
            stats['correct_mean_prob'] = 0.0
            stats['correct_std_prob'] = 0.0
        
        high_conf_wrong = np.sum(wrong_mask & ((probs_pos > 0.7) | (probs_pos < 0.3)))
        stats['high_confidence_wrong'] = int(high_conf_wrong)
        stats['high_confidence_wrong_rate'] = float(high_conf_wrong / n_total) if n_total > 0 else 0.0
        
        return stats
    
    def analyze_failure_patterns(self) -> pd.DataFrame:
        """
        Analyze failure patterns across all feature sets.
        
        Returns:
            DataFrame with failure statistics for each feature set
        """
        all_stats = []
        for fs_name in self.predictions.keys():
            stats = self.compute_failure_statistics(fs_name)
            all_stats.append(stats)
        
        return pd.DataFrame(all_stats)
    
    def find_consistent_failures(self) -> Dict:
        """
        Find examples that are consistently misclassified across multiple feature sets.
        
        Returns:
            Dict with consistent failure analysis
        """
        n_examples = len(self.labels)
        failure_counts = np.zeros(n_examples)
        
        for fs_name, preds in self.predictions.items():
            failure_counts += (preds != self.labels).astype(int)
        
        n_feature_sets = len(self.predictions)
        consistent_mask = failure_counts == n_feature_sets
        high_failure_mask = failure_counts >= (n_feature_sets // 2 + 1)
        
        consistent_indices = np.where(consistent_mask)[0]
        high_failure_indices = np.where(high_failure_mask)[0]
        
        return {
            'n_total_examples': n_examples,
            'n_feature_sets': n_feature_sets,
            'n_consistent_failures': int(np.sum(consistent_mask)),
            'n_high_failure_rate': int(np.sum(high_failure_mask)),
            'consistent_failure_rate': float(np.mean(consistent_mask)),
            'consistent_indices': consistent_indices.tolist(),
            'high_failure_indices': high_failure_indices.tolist(),
            'failure_distribution': {
                'full_failure': int(np.sum(failure_counts == n_feature_sets)),
                'most_failure': int(np.sum(failure_counts >= (n_feature_sets // 2 + 1))),
                'some_failure': int(np.sum((failure_counts > 0) & (failure_counts < (n_feature_sets // 2 + 1)))),
                'no_failure': int(np.sum(failure_counts == 0))
            }
        }
    
    def get_feature_analysis_for_failures(self, feature_set_name: str, n: int = 10) -> Dict:
        """
        Get feature analysis for the most problematic examples.
        
        Args:
            feature_set_name: Name of feature set to analyze
            n: Number of examples to analyze
            
        Returns:
            Dict with feature analysis for failures
        """
        if feature_set_name not in self.feature_sets:
            raise ValueError(f"Feature set '{feature_set_name}' not found")
        
        probs = self.probabilities[feature_set_name]
        preds = self.predictions[feature_set_name]
        
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        wrong_mask = preds != self.labels
        failure_indices = np.where(wrong_mask)[0]
        
        if len(failure_indices) > n:
            failure_indices = failure_indices[:n]
        
        features = self.feature_sets[feature_set_name]
        if isinstance(features, pd.DataFrame):
            features_array = features.values
            feature_names = features.columns.tolist()
        else:
            features_array = features
            feature_names = [f'feature_{i}' for i in range(features_array.shape[1])]
        
        failure_features = features_array[failure_indices]
        
        feature_stats = {}
        for i, fname in enumerate(feature_names):
            feat_values = failure_features[:, i]
            feature_stats[fname] = {
                'mean': float(np.mean(feat_values)),
                'std': float(np.std(feat_values)),
                'min': float(np.min(feat_values)),
                'max': float(np.max(feat_values))
            }
        
        return {
            'feature_set': feature_set_name,
            'n_failures': len(failure_indices),
            'failure_indices': failure_indices.tolist(),
            'feature_stats': feature_stats
        }


class ErrorPatternDetector:
    """Detects patterns in prediction errors."""
    
    def __init__(self, labels: pd.Series, predictions: np.ndarray, 
                 probabilities: np.ndarray, metadata: Optional[pd.DataFrame] = None):
        """
        Initialize ErrorPatternDetector.
        
        Args:
            labels: True labels
            predictions: Predicted labels
            probabilities: Predicted probabilities
            metadata: Optional DataFrame with additional info about examples
        """
        self.labels = labels.values if hasattr(labels, 'values') else labels
        self.predictions = predictions
        self.probabilities = probabilities
        self.metadata = metadata
    
    def detect_label_bias(self) -> Dict:
        """
        Detect if model has bias toward certain labels.
        
        Returns:
            Dict with label bias analysis
        """
        unique_labels, label_counts = np.unique(self.labels, return_counts=True)
        unique_preds, pred_counts = np.unique(self.predictions, return_counts=True)
        
        label_distribution = dict(zip(unique_labels.tolist(), label_counts.tolist()))
        pred_distribution = dict(zip(unique_preds.tolist(), pred_counts.tolist()))
        
        error_by_label = {}
        for label in unique_labels:
            mask = self.labels == label
            n_total = np.sum(mask)
            n_wrong = np.sum((self.predictions[mask] != label))
            error_by_label[int(label)] = {
                'n_total': int(n_total),
                'n_wrong': int(n_wrong),
                'error_rate': float(n_wrong / n_total) if n_total > 0 else 0.0
            }
        
        return {
            'label_distribution': label_distribution,
            'prediction_distribution': pred_distribution,
            'error_by_label': error_by_label,
            'label_imbalance_ratio': float(np.max(label_counts) / np.min(label_counts)) if np.min(label_counts) > 0 else float('inf')
        }
    
    def detect_confidence_patterns(self) -> Dict:
        """
        Detect patterns in prediction confidence.
        
        Returns:
            Dict with confidence pattern analysis
        """
        probs = self.probabilities
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        correct_mask = self.predictions == self.labels
        
        confidence_ranges = [
            (0.0, 0.2, 'very_low'),
            (0.2, 0.4, 'low'),
            (0.4, 0.6, 'medium'),
            (0.6, 0.8, 'high'),
            (0.8, 1.0, 'very_high')
        ]
        
        range_stats = {}
        for low, high, name in confidence_ranges:
            mask = (probs_pos >= low) & (probs_pos < high)
            n_total = np.sum(mask)
            if n_total > 0:
                n_correct = np.sum(correct_mask[mask])
                range_stats[name] = {
                    'count': int(n_total),
                    'accuracy': float(n_correct / n_total),
                    'mean_confidence': float(np.mean(probs_pos[mask]))
                }
            else:
                range_stats[name] = {'count': 0, 'accuracy': 0.0, 'mean_confidence': 0.0}
        
        return {
            'confidence_distribution': range_stats,
            'mean_confidence': float(np.mean(probs_pos)),
            'std_confidence': float(np.std(probs_pos))
        }
    
    def detect_systematic_errors(self) -> Dict:
        """
        Detect systematic error patterns (e.g., always predicting one class).
        
        Returns:
            Dict with systematic error analysis
        """
        unique_preds, pred_counts = np.unique(self.predictions, return_counts=True)
        n_total = len(self.predictions)
        
        dominant_pred_idx = np.argmax(pred_counts)
        dominant_pred = unique_preds[dominant_pred_idx]
        dominant_count = pred_counts[dominant_pred_idx]
        
        is_systematic = dominant_count > (n_total * 0.6)
        
        error_mask = self.predictions != self.labels
        error_preds = self.predictions[error_mask]
        
        if len(error_preds) > 0:
            unique_error_preds, error_pred_counts = np.unique(error_preds, return_counts=True)
            error_prediction_distribution = dict(zip(unique_error_preds.tolist(), error_pred_counts.tolist()))
        else:
            error_prediction_distribution = {}
        
        return {
            'is_systematic': bool(is_systematic),
            'dominant_prediction': int(dominant_pred),
            'dominant_prediction_rate': float(dominant_count / n_total),
            'error_prediction_distribution': error_prediction_distribution,
            'n_errors': int(np.sum(error_mask)),
            'error_rate': float(np.mean(error_mask))
        }
    
    def analyze_all_patterns(self) -> Dict:
        """
        Run all pattern detection analyses.
        
        Returns:
            Dict with all pattern analyses
        """
        return {
            'label_bias': self.detect_label_bias(),
            'confidence_patterns': self.detect_confidence_patterns(),
            'systematic_errors': self.detect_systematic_errors()
        }


class PredictionDifficultyAnalyzer:
    """Analyzes prediction difficulty based on example characteristics."""
    
    def __init__(self, features: pd.DataFrame, labels: pd.Series,
                 predictions: np.ndarray, probabilities: np.ndarray):
        """
        Initialize PredictionDifficultyAnalyzer.
        
        Args:
            features: Feature DataFrame
            labels: True labels
            predictions: Predicted labels
            probabilities: Predicted probabilities
        """
        self.features = features
        self.labels = labels.values if hasattr(labels, 'values') else labels
        self.predictions = predictions
        self.probabilities = probabilities
    
    def compute_feature_complexity(self) -> Dict:
        """
        Compute feature-based complexity metrics for examples.
        
        Returns:
            Dict with complexity metrics
        """
        if isinstance(self.features, pd.DataFrame):
            features_array = self.features.values
        else:
            features_array = self.features
        
        feature_ranges = np.ptp(features_array, axis=0)
        feature_stds = np.std(features_array, axis=0)
        
        example_complexity = np.mean(np.abs(features_array - np.mean(features_array, axis=0)) / (feature_stds + 1e-10), axis=1)
        
        return {
            'example_complexity': example_complexity,
            'mean_complexity': float(np.mean(example_complexity)),
            'std_complexity': float(np.std(example_complexity)),
            'feature_ranges': feature_ranges.tolist(),
            'feature_stds': feature_stds.tolist()
        }
    
    def classify_difficulty(self, n_bins: int = 5) -> Dict:
        """
        Classify examples by difficulty based on probability distance from 0.5.
        
        Args:
            n_bins: Number of difficulty bins
            
        Returns:
            Dict with difficulty classification
        """
        probs = self.probabilities
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        difficulty = np.abs(probs_pos - 0.5)
        
        bins = np.linspace(0, 0.5, n_bins + 1)
        bin_indices = np.digitize(difficulty, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        bin_names = ['hardest', 'hard', 'medium', 'easy', 'easiest'][:n_bins]
        if n_bins > 5:
            bin_names = [f'bin_{i}' for i in range(n_bins)]
        
        difficulty_groups = {}
        for i, name in enumerate(bin_names):
            mask = bin_indices == i
            n_total = np.sum(mask)
            if n_total > 0:
                n_correct = np.sum(self.predictions[mask] == self.labels[mask])
                difficulty_groups[name] = {
                    'count': int(n_total),
                    'accuracy': float(n_correct / n_total),
                    'mean_difficulty': float(np.mean(difficulty[mask]))
                }
            else:
                difficulty_groups[name] = {'count': 0, 'accuracy': 0.0, 'mean_difficulty': 0.0}
        
        return {
            'difficulty_scores': difficulty,
            'difficulty_groups': difficulty_groups,
            'mean_difficulty': float(np.mean(difficulty))
        }
    
    def find_hardest_examples(self, n: int = 10) -> Dict:
        """
        Find the n hardest examples to classify.
        
        Args:
            n: Number of examples to return
            
        Returns:
            Dict with hardest examples
        """
        probs = self.probabilities
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        difficulty = np.abs(probs_pos - 0.5)
        hardest_indices = np.argsort(difficulty)[:n]
        
        return {
            'indices': hardest_indices.tolist(),
            'difficulty': difficulty[hardest_indices].tolist(),
            'probabilities': probs_pos[hardest_indices].tolist(),
            'true_labels': self.labels[hardest_indices].tolist(),
            'predictions': self.predictions[hardest_indices].tolist()
        }
    
    def analyze_feature_importance_for_difficulty(self) -> Dict:
        """
        Analyze which features are most important for difficult examples.
        
        Returns:
            Dict with feature importance analysis
        """
        probs = self.probabilities
        if probs.ndim > 1:
            probs_pos = probs[:, 1]
        else:
            probs_pos = probs
        
        difficulty = np.abs(probs_pos - 0.5)
        
        if isinstance(self.features, pd.DataFrame):
            features_array = self.features.values
            feature_names = self.features.columns.tolist()
        else:
            features_array = self.features
            feature_names = [f'feature_{i}' for i in range(features_array.shape[1])]
        
        correlations = []
        for i in range(features_array.shape[1]):
            corr = np.corrcoef(features_array[:, i], difficulty)[0, 1]
            correlations.append(abs(corr))
        
        feature_importance = dict(zip(feature_names, correlations))
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'feature_importance': feature_importance,
            'top_features': sorted_features[:5],
            'bottom_features': sorted_features[-5:]
        }


class FailureCasePipeline:
    """Complete pipeline for failure case analysis."""
    
    def __init__(self, feature_sets: Dict[str, pd.DataFrame], labels: pd.Series,
                 predictions: Dict[str, np.ndarray], probabilities: Dict[str, np.ndarray],
                 metadata: Optional[pd.DataFrame] = None):
        """
        Initialize FailureCasePipeline.
        
        Args:
            feature_sets: Dict mapping feature set name to DataFrame of features
            labels: True labels
            predictions: Dict mapping feature set name to predicted labels
            probabilities: Dict mapping feature set name to predicted probabilities
            metadata: Optional DataFrame with additional info about examples
        """
        self.feature_sets = feature_sets
        self.labels = labels
        self.predictions = predictions
        self.probabilities = probabilities
        self.metadata = metadata
    
    def run_full_analysis(self) -> Dict:
        """
        Run complete failure case analysis.
        
        Returns:
            Dict with all analysis results
        """
        failure_analyzer = FailureAnalyzer(
            self.feature_sets, self.labels, self.predictions, self.probabilities
        )
        
        failure_stats = failure_analyzer.analyze_failure_patterns()
        consistent_failures = failure_analyzer.find_consistent_failures()
        
        pattern_analyses = {}
        for fs_name, preds in self.predictions.items():
            probs = self.probabilities[fs_name]
            detector = ErrorPatternDetector(self.labels, preds, probs, self.metadata)
            pattern_analyses[fs_name] = detector.analyze_all_patterns()
        
        difficulty_analyses = {}
        for fs_name, features in self.feature_sets.items():
            preds = self.predictions[fs_name]
            probs = self.probabilities[fs_name]
            analyzer = PredictionDifficultyAnalyzer(features, self.labels, preds, probs)
            difficulty_analyses[fs_name] = {
                'complexity': analyzer.compute_feature_complexity(),
                'difficulty': analyzer.classify_difficulty(),
                'feature_importance': analyzer.analyze_feature_importance_for_difficulty()
            }
        
        return {
            'failure_statistics': failure_stats.to_dict('records'),
            'consistent_failures': consistent_failures,
            'pattern_analyses': pattern_analyses,
            'difficulty_analyses': difficulty_analyses
        }
    
    def generate_report(self, results: Dict) -> str:
        """
        Generate human-readable report from analysis results.
        
        Args:
            results: Results from run_full_analysis
            
        Returns:
            Report string
        """
        lines = ["=" * 60]
        lines.append("FAILURE CASE ANALYSIS REPORT")
        lines.append("=" * 60)
        
        lines.append("\n1. FAILURE STATISTICS BY FEATURE SET")
        lines.append("-" * 40)
        for fs_stat in results['failure_statistics']:
            lines.append(f"\n{fs_stat['feature_set']}:")
            lines.append(f"  Accuracy: {fs_stat['accuracy']:.4f}")
            lines.append(f"  Error Rate: {fs_stat['error_rate']:.4f}")
            lines.append(f"  High Confidence Wrong: {fs_stat['high_confidence_wrong_rate']:.4f}")
        
        lines.append("\n2. CONSISTENT FAILURES")
        lines.append("-" * 40)
        cf = results['consistent_failures']
        lines.append(f"  Total Examples: {cf['n_total_examples']}")
        lines.append(f"  Consistent Failures (all wrong): {cf['n_consistent_failures']} ({cf['consistent_failure_rate']:.2%})")
        lines.append(f"  High Failure Rate (>50% wrong): {cf['n_high_failure_rate']}")
        
        lines.append("\n  Failure Distribution:")
        for category, count in cf['failure_distribution'].items():
            lines.append(f"    {category}: {count}")
        
        lines.append("\n3. PREDICTION DIFFICULTY")
        lines.append("-" * 40)
        for fs_name, analysis in results['difficulty_analyses'].items():
            lines.append(f"\n{fs_name}:")
            diff = analysis['difficulty']
            lines.append(f"  Mean Difficulty: {diff['mean_difficulty']:.4f}")
            lines.append("  Difficulty Groups:")
            for group, stats in diff['difficulty_groups'].items():
                lines.append(f"    {group}: {stats['count']} examples, accuracy={stats['accuracy']:.4f}")
        
        lines.append("\n4. TOP FEATURES FOR DIFFICULTY")
        lines.append("-" * 40)
        for fs_name, analysis in results['difficulty_analyses'].items():
            lines.append(f"\n{fs_name}:")
            fi = analysis['feature_importance']
            lines.append("  Top features correlated with difficulty:")
            for fname, score in fi['top_features']:
                lines.append(f"    {fname}: {score:.4f}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
    
    def analyze_corruption_sensitivity(
        self, 
        datasets: List[str], 
        n_samples: int = 500,
        corruption_types: List[str] = ['shuffle', 'swap_adjacent', 'random_insertion']
    ) -> Dict:
        """
        Analyze model sensitivity to sentence-level corruptions.
        
        Args:
            datasets: List of dataset names to analyze
            n_samples: Number of samples per dataset
            corruption_types: List of corruption types to test
            
        Returns:
            Dict with corruption sensitivity analysis results
        """
        from src.corruption_generator import CorruptionGenerator
        from src.dataset_loader import DatasetLoader
        from src.feature_extractor import CoherenceFeatureExtractor
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
        loader = DatasetLoader()
        extractor = CoherenceFeatureExtractor()
        generator = CorruptionGenerator(seed=42)
        
        corruption_results = {}
        
        for dataset_name in datasets:
            print(f"\n  Loading {dataset_name} for corruption analysis...")
            
            if dataset_name == 'rocstories':
                examples = loader.load('rocstories', split='test')
            elif dataset_name == 'DCwiki':
                examples = loader.load('discoeval', split='test', task='DCwiki')
            elif dataset_name == 'DCchat':
                examples = loader.load('discoeval', split='test', task='DCchat')
            else:
                continue
            
            import random
            random.seed(42)
            if len(examples) > n_samples:
                examples = random.sample(examples, n_samples)
            
            original_features = []
            original_labels = []
            for ex in examples:
                features = extractor.extract_features_single(ex.sentences)
                original_features.append(features)
                original_labels.append(ex.label)
            
            original_features = np.array(original_features)
            original_labels = np.array(original_labels)
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(original_features)
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X_scaled, original_labels)
            
            original_preds = model.predict(X_scaled)
            original_accuracy = float(np.mean(original_preds == original_labels))
            
            dataset_corruption_results = {}
            
            for corruption_type in corruption_types:
                corrupted_features = []
                corrupted_labels = []
                example_indices = []
                
                for idx, ex in enumerate(examples):
                    if corruption_type == 'shuffle':
                        corrupted = generator.shuffle_sentences(ex.sentences, seed=42+idx)
                    elif corruption_type == 'swap_adjacent':
                        corrupted = generator.swap_adjacent(ex.sentences)
                    elif corruption_type == 'random_insertion':
                        corrupted = generator.random_insertion(ex.sentences)
                    else:
                        continue
                    
                    corrupted_features.append(extractor.extract_features_single(corrupted.sentences))
                    corrupted_labels.append(ex.label)
                    example_indices.append(idx)
                
                if not corrupted_features:
                    continue
                
                corrupted_features = np.array(corrupted_features)
                corrupted_labels = np.array(corrupted_labels)
                
                X_corrupted_scaled = scaler.transform(corrupted_features)
                corrupted_preds = model.predict(X_corrupted_scaled)
                corrupted_accuracy = float(np.mean(corrupted_preds == corrupted_labels))
                
                accuracy_drop = original_accuracy - corrupted_accuracy
                
                per_example_correct = (corrupted_preds == corrupted_labels)
                original_per_example_correct = (original_preds[example_indices] == original_labels[example_indices])
                accuracy_drops_per_example = original_per_example_correct.astype(float) - per_example_correct.astype(float)
                
                most_sensitive_idx = np.argsort(accuracy_drops_per_example)[::-1][:20]
                most_sensitive_examples = []
                for i in most_sensitive_idx:
                    if accuracy_drops_per_example[i] > 0:
                        most_sensitive_examples.append({
                            'example_index': example_indices[i],
                            'accuracy_drop': float(accuracy_drops_per_example[i])
                        })
                
                dataset_corruption_results[corruption_type] = {
                    'original_accuracy': original_accuracy,
                    'corrupted_accuracy': corrupted_accuracy,
                    'accuracy_drop': accuracy_drop,
                    'n_examples': len(corrupted_labels),
                    'most_sensitive_examples': most_sensitive_examples
                }
            
            corruption_results[dataset_name] = dataset_corruption_results
        
        most_sensitive_corruption = None
        max_drop = -1
        for dataset_name, results in corruption_results.items():
            for corruption_type, stats in results.items():
                if stats['accuracy_drop'] > max_drop:
                    max_drop = stats['accuracy_drop']
                    most_sensitive_corruption = corruption_type
        
        least_sensitive_corruption = None
        min_drop = float('inf')
        for dataset_name, results in corruption_results.items():
            for corruption_type, stats in results.items():
                if stats['accuracy_drop'] < min_drop:
                    min_drop = stats['accuracy_drop']
                    least_sensitive_corruption = corruption_type
        
        return {
            'corruption_results': corruption_results,
            'overall_sensitivity': {
                'most_sensitive_corruption': most_sensitive_corruption,
                'least_sensitive_corruption': least_sensitive_corruption,
                'mean_accuracy_drop': float(np.mean([
                    stats['accuracy_drop'] 
                    for dataset_results in corruption_results.values() 
                    for stats in dataset_results.values()
                ]))
            }
        }
    
    def analyze_graph_failures(
        self, 
        graph_csv: str = 'data/features/bhaskar_graph_features_v2.csv',
        story_ids: Optional[pd.Series] = None
    ) -> Dict:
        """
        Analyze graph features for prediction failures.
        
        Args:
            graph_csv: Path to graph features CSV file
            story_ids: Series of story IDs matching the examples
            
        Returns:
            Dict with graph failure analysis results
        """
        graph_df = pd.read_csv(graph_csv)
        
        graph_features = [
            'graph_coherence_score', 'spectral_entropy', 'fiedler_value',
            'contradiction_score', 'topic_velocity', 'graph_density',
            'pagerank_max', 'communities', 'avg_shortest_path', 'modularity', 'fragmentation'
        ]
        
        if story_ids is not None and len(story_ids) == len(self.labels):
            graph_df = graph_df[graph_df['story_id'].isin(story_ids)].reset_index(drop=True)
        
        correct_mask = np.zeros(len(self.labels), dtype=bool)
        incorrect_mask = np.zeros(len(self.labels), dtype=bool)
        
        for fs_name, preds in self.predictions.items():
            correct_mask |= (preds == self.labels)
            incorrect_mask |= (preds != self.labels)
        
        correct_indices = np.where(correct_mask)[0]
        incorrect_indices = np.where(incorrect_mask)[0]
        
        correct_features = graph_df.iloc[correct_indices] if len(correct_indices) <= len(graph_df) else graph_df
        incorrect_features = graph_df.iloc[incorrect_indices] if len(incorrect_indices) <= len(graph_df) else graph_df
        
        feature_comparison = {}
        for feature in graph_features:
            if feature in graph_df.columns:
                correct_mean = float(correct_features[feature].mean()) if len(correct_features) > 0 else 0.0
                correct_std = float(correct_features[feature].std()) if len(correct_features) > 0 else 0.0
                incorrect_mean = float(incorrect_features[feature].mean()) if len(incorrect_features) > 0 else 0.0
                incorrect_std = float(incorrect_features[feature].std()) if len(incorrect_features) > 0 else 0.0
                
                feature_comparison[feature] = {
                    'correct_mean': correct_mean,
                    'correct_std': correct_std,
                    'incorrect_mean': incorrect_mean,
                    'incorrect_std': incorrect_std,
                    'difference': incorrect_mean - correct_mean
                }
        
        failure_correlations = {}
        if 'label' in graph_df.columns:
            labels_aligned = self.labels[:len(graph_df)]
            for feature in graph_features:
                if feature in graph_df.columns and len(graph_df) == len(labels_aligned):
                    feature_values = graph_df[feature].values
                    failure_labels = (self.predictions[list(self.predictions.keys())[0]][:len(graph_df)] != labels_aligned).astype(int)
                    
                    if len(feature_values) == len(failure_labels):
                        corr = np.corrcoef(feature_values, failure_labels)[0, 1]
                        failure_correlations[feature] = float(corr) if not np.isnan(corr) else 0.0
        
        graph_failure_patterns = {
            'high_fragmentation_failures': [],
            'low_coherence_failures': []
        }
        
        if 'fragmentation' in graph_df.columns and 'label' in graph_df.columns:
            high_frag_mask = graph_df['fragmentation'] > 2
            if high_frag_mask.sum() > 0:
                high_frag_indices = np.where(high_frag_mask)[0]
                for idx in high_frag_indices[:10]:
                    if idx < len(self.labels):
                        pred = self.predictions[list(self.predictions.keys())[0]][idx]
                        true = self.labels[idx]
                        if pred != true:
                            graph_failure_patterns['high_fragmentation_failures'].append({
                                'index': int(idx),
                                'fragmentation': float(graph_df.iloc[idx]['fragmentation']),
                                'true_label': int(true),
                                'predicted_label': int(pred)
                            })
        
        if 'graph_coherence_score' in graph_df.columns and 'label' in graph_df.columns:
            low_coh_mask = graph_df['graph_coherence_score'] < 0.4
            if low_coh_mask.sum() > 0:
                low_coh_indices = np.where(low_coh_mask)[0]
                for idx in low_coh_indices[:10]:
                    if idx < len(self.labels):
                        pred = self.predictions[list(self.predictions.keys())[0]][idx]
                        true = self.labels[idx]
                        if pred != true:
                            graph_failure_patterns['low_coherence_failures'].append({
                                'index': int(idx),
                                'graph_coherence_score': float(graph_df.iloc[idx]['graph_coherence_score']),
                                'true_label': int(true),
                                'predicted_label': int(pred)
                            })
        
        return {
            'graph_feature_comparison': feature_comparison,
            'feature_correlations_with_failure': failure_correlations,
            'graph_failure_patterns': graph_failure_patterns,
            'n_graph_examples': len(graph_df),
            'n_matched_correct': len(correct_indices),
            'n_matched_incorrect': len(incorrect_indices)
        }
    
    def generate_markdown_report(self, results: Dict) -> str:
        """
        Generate human-readable markdown report from analysis results.
        
        Args:
            results: Results from run_full_analysis and additional analyses
            
        Returns:
            Markdown report string
        """
        lines = []
        lines.append("# Failure Case Analysis Report")
        lines.append("")
        lines.append("**Datasets:** ROCStories, DCwiki, DCchat")
        lines.append("**Samples per Dataset:** 500")
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("## Executive Summary")
        lines.append("")
        lines.append("This report presents a comprehensive failure case analysis for coherence prediction models.")
        lines.append("The analysis identifies prediction failures, corruption-sensitive cases, and graph-based failure patterns.")
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("## 1. Hardest Examples")
        lines.append("")
        
        lines.append("### 1.1 Prediction Difficulty Distribution")
        lines.append("")
        lines.append("| Dataset | Mean Difficulty | Hardest % | Easiest % |")
        lines.append("|---------|-----------------|-----------|-----------|")
        
        for fs_name, analysis in results.get('difficulty_analyses', {}).items():
            diff = analysis['difficulty']
            groups = diff['difficulty_groups']
            hardest_pct = groups.get('hardest', {}).get('count', 0) / max(1, sum(g.get('count', 0) for g in groups.values())) * 100
            easiest_pct = groups.get('easiest', {}).get('count', 0) / max(1, sum(g.get('count', 0) for g in groups.values())) * 100
            lines.append(f"| {fs_name} | {diff['mean_difficulty']:.4f} | {hardest_pct:.1f}% | {easiest_pct:.1f}% |")
        
        lines.append("")
        
        lines.append("### 1.2 Difficulty Groups")
        lines.append("")
        for fs_name, analysis in results.get('difficulty_analyses', {}).items():
            lines.append(f"**{fs_name}:**")
            groups = analysis['difficulty']['difficulty_groups']
            for group_name, stats in groups.items():
                if stats['count'] > 0:
                    lines.append(f"- {group_name}: {stats['count']} examples, accuracy={stats['accuracy']:.4f}")
            lines.append("")
        
        lines.append("---")
        lines.append("")
        
        lines.append("## 2. Worst Predictions")
        lines.append("")
        
        lines.append("### 2.1 High Confidence Wrong Predictions")
        lines.append("")
        lines.append("| Dataset | Count | Percentage |")
        lines.append("|---------|-------|------------|")
        
        for fs_stat in results.get('failure_statistics', []):
            n_wrong = fs_stat.get('high_confidence_wrong', 0)
            rate = fs_stat.get('high_confidence_wrong_rate', 0.0)
            lines.append(f"| {fs_stat['feature_set']} | {n_wrong} | {rate:.2%} |")
        
        lines.append("")
        
        lines.append("### 2.2 Failure Statistics")
        lines.append("")
        lines.append("| Dataset | Accuracy | Error Rate | High Conf. Wrong |")
        lines.append("|---------|----------|------------|------------------|")
        
        for fs_stat in results.get('failure_statistics', []):
            lines.append(f"| {fs_stat['feature_set']} | {fs_stat['accuracy']:.4f} | {fs_stat['error_rate']:.4f} | {fs_stat['high_confidence_wrong_rate']:.4f} |")
        
        lines.append("")
        
        lines.append("### 2.3 Consistent Failures")
        lines.append("")
        cf = results.get('consistent_failures', {})
        lines.append(f"- **Total Examples:** {cf.get('n_total_examples', 0)}")
        lines.append(f"- **Consistent Failures (all wrong):** {cf.get('n_consistent_failures', 0)} ({cf.get('consistent_failure_rate', 0):.2%})")
        lines.append(f"- **High Failure Rate (>50% wrong):** {cf.get('n_high_failure_rate', 0)}")
        lines.append("")
        
        lines.append("**Failure Distribution:**")
        for category, count in cf.get('failure_distribution', {}).items():
            lines.append(f"- {category}: {count}")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("## 3. Corruption-Sensitive Cases")
        lines.append("")
        
        corruption_analysis = results.get('corruption_analysis', {})
        if corruption_analysis:
            lines.append("### 3.1 Accuracy Drop by Corruption Type")
            lines.append("")
            lines.append("| Corruption Type | ROCStories | DCwiki | DCchat | Mean |")
            lines.append("|-----------------|------------|--------|--------|------|")
            
            corruption_results = corruption_analysis.get('corruption_results', {})
            corruption_types = set()
            for dataset_results in corruption_results.values():
                corruption_types.update(dataset_results.keys())
            
            for corruption_type in sorted(corruption_types):
                drops = []
                row = [corruption_type.replace('_', ' ').title()]
                for dataset in ['rocstories', 'DCwiki', 'DCchat']:
                    if dataset in corruption_results and corruption_type in corruption_results[dataset]:
                        drop = corruption_results[dataset][corruption_type]['accuracy_drop']
                        drops.append(drop)
                        row.append(f"{drop:.4f}")
                    else:
                        row.append("N/A")
                mean_drop = np.mean(drops) if drops else 0.0
                row.append(f"{mean_drop:.4f}")
                lines.append("| " + " | ".join(row) + " |")
            
            lines.append("")
            
            lines.append("### 3.2 Overall Sensitivity")
            lines.append("")
            overall = corruption_analysis.get('overall_sensitivity', {})
            lines.append(f"- **Most Sensitive Corruption:** {overall.get('most_sensitive_corruption', 'N/A')}")
            lines.append(f"- **Least Sensitive Corruption:** {overall.get('least_sensitive_corruption', 'N/A')}")
            lines.append(f"- **Mean Accuracy Drop:** {overall.get('mean_accuracy_drop', 0.0):.4f}")
            
            lines.append("")
            lines.append("### 3.3 Most Corruption-Sensitive Examples")
            lines.append("")
            lines.append("| Dataset | Corruption Type | Example Index | Accuracy Drop |")
            lines.append("|---------|-----------------|---------------|---------------|")
            
            for dataset_name, dataset_results in corruption_results.items():
                for corruption_type, stats in dataset_results.items():
                    for example in stats.get('most_sensitive_examples', [])[:5]:
                        lines.append(f"| {dataset_name} | {corruption_type} | {example['example_index']} | {example['accuracy_drop']:.4f} |")
        else:
            lines.append("*Corruption analysis not available.*")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("## 4. Graph Failure Cases")
        lines.append("")
        
        graph_analysis = results.get('graph_failure_analysis', {})
        if graph_analysis:
            lines.append("### 4.1 Graph Feature Comparison")
            lines.append("")
            lines.append("| Feature | Correct (mean) | Incorrect (mean) | Difference | Correlation |")
            lines.append("|---------|----------------|------------------|------------|-------------|")
            
            feature_comparison = graph_analysis.get('graph_feature_comparison', {})
            correlations = graph_analysis.get('feature_correlations_with_failure', {})
            
            for feature, stats in feature_comparison.items():
                corr = correlations.get(feature, 0.0)
                lines.append(f"| {feature} | {stats['correct_mean']:.4f} | {stats['incorrect_mean']:.4f} | {stats['difference']:.4f} | {corr:.4f} |")
            
            lines.append("")
            
            lines.append("### 4.2 Graph-Based Failure Patterns")
            lines.append("")
            patterns = graph_analysis.get('graph_failure_patterns', {})
            
            high_frag = patterns.get('high_fragmentation_failures', [])
            if high_frag:
                lines.append(f"**High Fragmentation Failures (fragmentation > 2):** {len(high_frag)} examples")
                for example in high_frag[:5]:
                    lines.append(f"- Index {example['index']}: fragmentation={example['fragmentation']:.1f}, true={example['true_label']}, predicted={example['predicted_label']}")
            
            low_coh = patterns.get('low_coherence_failures', [])
            if low_coh:
                lines.append(f"**Low Coherence Score Failures (score < 0.4):** {len(low_coh)} examples")
                for example in low_coh[:5]:
                    lines.append(f"- Index {example['index']}: coherence={example['graph_coherence_score']:.4f}, true={example['true_label']}, predicted={example['predicted_label']}")
            
            lines.append("")
            lines.append("### 4.3 Graph Analysis Summary")
            lines.append("")
            lines.append(f"- **Total Graph Examples:** {graph_analysis.get('n_graph_examples', 0)}")
            lines.append(f"- **Matched Correct Predictions:** {graph_analysis.get('n_matched_correct', 0)}")
            lines.append(f"- **Matched Incorrect Predictions:** {graph_analysis.get('n_matched_incorrect', 0)}")
        else:
            lines.append("*Graph failure analysis not available.*")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("## 5. Key Findings")
        lines.append("")
        
        lines.append("### 5.1 Model Limitations")
        lines.append("")
        
        failure_stats = results.get('failure_statistics', [])
        if failure_stats:
            worst_dataset = min(failure_stats, key=lambda x: x.get('accuracy', 0))
            lines.append(f"1. **Worst Performing Dataset:** {worst_dataset['feature_set']} (accuracy={worst_dataset['accuracy']:.4f})")
            
            high_conf_wrong = max(failure_stats, key=lambda x: x.get('high_confidence_wrong_rate', 0))
            lines.append(f"2. **Highest High-Confidence Errors:** {high_conf_wrong['feature_set']} ({high_conf_wrong['high_confidence_wrong_rate']:.2%})")
        
        cf = results.get('consistent_failures', {})
        if cf.get('consistent_failure_rate', 0) > 0.1:
            lines.append(f"3. **Consistent Failures:** {cf['consistent_failure_rate']:.2%} of examples fail across all feature sets")
        
        lines.append("")
        
        lines.append("### 5.2 Feature Importance for Failures")
        lines.append("")
        
        for fs_name, analysis in results.get('difficulty_analyses', {}).items():
            fi = analysis.get('feature_importance', {})
            top_features = fi.get('top_features', [])
            if top_features:
                lines.append(f"**{fs_name}:**")
                for fname, score in top_features[:3]:
                    lines.append(f"- {fname}: {score:.4f}")
        
        lines.append("")
        
        lines.append("### 5.3 Recommendations")
        lines.append("")
        lines.append("1. Focus on improving predictions for the hardest examples")
        lines.append("2. Address corruption sensitivity, especially for shuffle and topic drift")
        lines.append("3. Leverage graph features (fragmentation, coherence score) for failure detection")
        lines.append("4. Investigate consistent failures across all feature sets")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        lines.append("*Report generated by FailureCasePipeline*")
        
        return "\n".join(lines)
