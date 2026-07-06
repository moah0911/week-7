"""Unit tests for failure_analysis.py module.

Tests the FailureAnalyzer, ErrorPatternDetector, PredictionDifficultyAnalyzer,
and FailureCasePipeline classes.
"""

import pytest
import numpy as np
import pandas as pd
from src.failure_analysis import (
    FailureAnalyzer,
    ErrorPatternDetector,
    PredictionDifficultyAnalyzer,
    FailureCasePipeline
)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    
    n_examples = 100
    n_features = 5
    
    features1 = pd.DataFrame(
        np.random.randn(n_examples, n_features),
        columns=[f'feat_{i}' for i in range(n_features)]
    )
    features2 = pd.DataFrame(
        np.random.randn(n_examples, n_features),
        columns=[f'feat_{i}' for i in range(n_features)]
    )
    
    labels = pd.Series(np.random.randint(0, 2, n_examples))
    
    predictions1 = labels.copy()
    predictions1[:10] = 1 - predictions1[:10]
    
    predictions2 = labels.copy()
    predictions2[:15] = 1 - predictions2[:15]
    
    probs1 = np.random.rand(n_examples, 2)
    probs1 = probs1 / probs1.sum(axis=1, keepdims=True)
    probs1[:10] = [0.8, 0.2] if labels.iloc[0] == 0 else [0.2, 0.8]
    
    probs2 = np.random.rand(n_examples, 2)
    probs2 = probs2 / probs2.sum(axis=1, keepdims=True)
    probs2[:15] = [0.7, 0.3] if labels.iloc[0] == 0 else [0.3, 0.7]
    
    return {
        'feature_sets': {'fs1': features1, 'fs2': features2},
        'labels': labels,
        'predictions': {'fs1': predictions1.values, 'fs2': predictions2.values},
        'probabilities': {'fs1': probs1, 'fs2': probs2}
    }


@pytest.fixture
def simple_data():
    """Create simpler data for basic tests."""
    labels = pd.Series([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    predictions = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    probabilities = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.2, 0.8],
        [0.4, 0.6],
        [0.6, 0.4],
        [0.7, 0.3],
        [0.3, 0.7],
        [0.4, 0.6],
        [0.5, 0.5]
    ])
    
    features = pd.DataFrame({
        'feat1': [0.1, 0.2, 0.8, 0.9, 0.5, 0.3, 0.1, 0.7, 0.4, 0.6],
        'feat2': [0.9, 0.8, 0.2, 0.1, 0.5, 0.7, 0.9, 0.3, 0.6, 0.4]
    })
    
    return {
        'features': features,
        'labels': labels,
        'predictions': predictions,
        'probabilities': probabilities
    }


class TestFailureAnalyzer:
    """Tests for FailureAnalyzer class."""
    
    def test_init(self, sample_data):
        """Test FailureAnalyzer initialization."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        assert len(analyzer.feature_sets) == 2
        assert len(analyzer.labels) == 100
    
    def test_find_closest_to_boundary(self, sample_data):
        """Test finding examples closest to decision boundary."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        result = analyzer.find_closest_to_boundary('fs1', n=5)
        
        assert 'indices' in result
        assert 'distances' in result
        assert 'probabilities' in result
        assert len(result['indices']) == 5
        assert result['feature_set'] == 'fs1'
    
    def test_find_closest_to_boundary_invalid_feature_set(self, sample_data):
        """Test with invalid feature set name."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        with pytest.raises(ValueError):
            analyzer.find_closest_to_boundary('invalid_fs')
    
    def test_find_high_confidence_wrong(self, sample_data):
        """Test finding high confidence wrong predictions."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        result = analyzer.find_high_confidence_wrong('fs1', n=10, threshold=0.7)
        
        assert 'indices' in result
        assert 'probabilities' in result
        assert 'true_labels' in result
        assert 'predictions' in result
        assert result['feature_set'] == 'fs1'
    
    def test_find_low_confidence_correct(self, sample_data):
        """Test finding low confidence correct predictions."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        result = analyzer.find_low_confidence_correct('fs1', n=10, threshold=0.3)
        
        assert 'indices' in result
        assert 'probabilities' in result
        assert 'true_labels' in result
        assert result['feature_set'] == 'fs1'
    
    def test_compute_failure_statistics(self, sample_data):
        """Test computing failure statistics."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        stats = analyzer.compute_failure_statistics('fs1')
        
        assert 'feature_set' in stats
        assert 'n_total' in stats
        assert 'n_correct' in stats
        assert 'n_wrong' in stats
        assert 'error_rate' in stats
        assert 'accuracy' in stats
        assert stats['feature_set'] == 'fs1'
        assert stats['n_total'] == 100
    
    def test_analyze_failure_patterns(self, sample_data):
        """Test analyzing failure patterns across feature sets."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        df = analyzer.analyze_failure_patterns()
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert 'feature_set' in df.columns
        assert 'accuracy' in df.columns
    
    def test_find_consistent_failures(self, sample_data):
        """Test finding consistent failures across feature sets."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        result = analyzer.find_consistent_failures()
        
        assert 'n_total_examples' in result
        assert 'n_consistent_failures' in result
        assert 'failure_distribution' in result
        assert result['n_total_examples'] == 100
    
    def test_get_feature_analysis_for_failures(self, sample_data):
        """Test getting feature analysis for failures."""
        analyzer = FailureAnalyzer(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        result = analyzer.get_feature_analysis_for_failures('fs1', n=5)
        
        assert 'feature_set' in result
        assert 'n_failures' in result
        assert 'feature_stats' in result
        assert result['feature_set'] == 'fs1'


class TestErrorPatternDetector:
    """Tests for ErrorPatternDetector class."""
    
    def test_init(self, simple_data):
        """Test ErrorPatternDetector initialization."""
        detector = ErrorPatternDetector(
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        assert len(detector.labels) == 10
        assert len(detector.predictions) == 10
    
    def test_detect_label_bias(self, simple_data):
        """Test detecting label bias."""
        detector = ErrorPatternDetector(
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = detector.detect_label_bias()
        
        assert 'label_distribution' in result
        assert 'prediction_distribution' in result
        assert 'error_by_label' in result
        assert 'label_imbalance_ratio' in result
    
    def test_detect_confidence_patterns(self, simple_data):
        """Test detecting confidence patterns."""
        detector = ErrorPatternDetector(
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = detector.detect_confidence_patterns()
        
        assert 'confidence_distribution' in result
        assert 'mean_confidence' in result
        assert 'std_confidence' in result
        assert 'very_low' in result['confidence_distribution']
    
    def test_detect_systematic_errors(self, simple_data):
        """Test detecting systematic errors."""
        detector = ErrorPatternDetector(
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = detector.detect_systematic_errors()
        
        assert 'is_systematic' in result
        assert 'dominant_prediction' in result
        assert 'error_rate' in result
    
    def test_analyze_all_patterns(self, simple_data):
        """Test running all pattern analyses."""
        detector = ErrorPatternDetector(
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = detector.analyze_all_patterns()
        
        assert 'label_bias' in result
        assert 'confidence_patterns' in result
        assert 'systematic_errors' in result


class TestPredictionDifficultyAnalyzer:
    """Tests for PredictionDifficultyAnalyzer class."""
    
    def test_init(self, simple_data):
        """Test PredictionDifficultyAnalyzer initialization."""
        analyzer = PredictionDifficultyAnalyzer(
            simple_data['features'],
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        assert len(analyzer.features) == 10
        assert len(analyzer.labels) == 10
    
    def test_compute_feature_complexity(self, simple_data):
        """Test computing feature complexity."""
        analyzer = PredictionDifficultyAnalyzer(
            simple_data['features'],
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = analyzer.compute_feature_complexity()
        
        assert 'example_complexity' in result
        assert 'mean_complexity' in result
        assert 'std_complexity' in result
        assert len(result['example_complexity']) == 10
    
    def test_classify_difficulty(self, simple_data):
        """Test classifying difficulty."""
        analyzer = PredictionDifficultyAnalyzer(
            simple_data['features'],
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = analyzer.classify_difficulty(n_bins=3)
        
        assert 'difficulty_scores' in result
        assert 'difficulty_groups' in result
        assert 'mean_difficulty' in result
        assert len(result['difficulty_groups']) == 3
    
    def test_find_hardest_examples(self, simple_data):
        """Test finding hardest examples."""
        analyzer = PredictionDifficultyAnalyzer(
            simple_data['features'],
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = analyzer.find_hardest_examples(n=5)
        
        assert 'indices' in result
        assert 'difficulty' in result
        assert 'probabilities' in result
        assert len(result['indices']) == 5
    
    def test_analyze_feature_importance_for_difficulty(self, simple_data):
        """Test analyzing feature importance for difficulty."""
        analyzer = PredictionDifficultyAnalyzer(
            simple_data['features'],
            simple_data['labels'],
            simple_data['predictions'],
            simple_data['probabilities']
        )
        
        result = analyzer.analyze_feature_importance_for_difficulty()
        
        assert 'feature_importance' in result
        assert 'top_features' in result
        assert 'bottom_features' in result
        assert len(result['top_features']) == 2


class TestFailureCasePipeline:
    """Tests for FailureCasePipeline class."""
    
    def test_init(self, sample_data):
        """Test FailureCasePipeline initialization."""
        pipeline = FailureCasePipeline(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        assert len(pipeline.feature_sets) == 2
        assert len(pipeline.labels) == 100
    
    def test_run_full_analysis(self, sample_data):
        """Test running full analysis pipeline."""
        pipeline = FailureCasePipeline(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        results = pipeline.run_full_analysis()
        
        assert 'failure_statistics' in results
        assert 'consistent_failures' in results
        assert 'pattern_analyses' in results
        assert 'difficulty_analyses' in results
        assert len(results['failure_statistics']) == 2
    
    def test_generate_report(self, sample_data):
        """Test generating human-readable report."""
        pipeline = FailureCasePipeline(
            sample_data['feature_sets'],
            sample_data['labels'],
            sample_data['predictions'],
            sample_data['probabilities']
        )
        
        results = pipeline.run_full_analysis()
        report = pipeline.generate_report(results)
        
        assert isinstance(report, str)
        assert 'FAILURE CASE ANALYSIS REPORT' in report
        assert 'FAILURE STATISTICS' in report
        assert 'CONSISTENT FAILURES' in report
        assert 'PREDICTION DIFFICULTY' in report


class TestEdgeCases:
    """Tests for edge cases."""
    
    def test_single_feature_set(self):
        """Test with single feature set."""
        labels = pd.Series([0, 1, 0, 1])
        predictions = np.array([0, 1, 1, 0])
        probabilities = np.array([
            [0.9, 0.1],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.8, 0.2]
        ])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.3, 0.7]})
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        results = pipeline.run_full_analysis()
        
        assert len(results['failure_statistics']) == 1
        assert results['failure_statistics'][0]['feature_set'] == 'fs1'
    
    def test_perfect_predictions(self):
        """Test with perfect predictions."""
        labels = pd.Series([0, 1, 0, 1])
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1],
            [0.1, 0.9],
            [0.8, 0.2],
            [0.2, 0.8]
        ])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        
        analyzer = FailureAnalyzer(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        stats = analyzer.compute_failure_statistics('fs1')
        
        assert stats['error_rate'] == 0.0
        assert stats['accuracy'] == 1.0
    
    def test_all_wrong_predictions(self):
        """Test with all wrong predictions."""
        labels = pd.Series([0, 0, 0, 0])
        predictions = np.array([1, 1, 1, 1])
        probabilities = np.array([
            [0.1, 0.9],
            [0.2, 0.8],
            [0.1, 0.9],
            [0.2, 0.8]
        ])
        features = pd.DataFrame({'feat1': [0.1, 0.2, 0.3, 0.4]})
        
        analyzer = FailureAnalyzer(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        stats = analyzer.compute_failure_statistics('fs1')
        
        assert stats['error_rate'] == 1.0
        assert stats['accuracy'] == 0.0


class TestCorruptionSensitivity:
    """Tests for corruption sensitivity analysis."""
    
    def test_analyze_corruption_sensitivity_basic(self):
        """Test basic corruption sensitivity analysis."""
        labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        features = pd.DataFrame({
            'feat1': [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
            'feat2': [0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5]
        })
        predictions = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8],
            [0.7, 0.3], [0.3, 0.7], [0.6, 0.4], [0.4, 0.6]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        results = pipeline.analyze_corruption_sensitivity(
            datasets=['rocstories'],
            n_samples=8,
            corruption_types=['shuffle']
        )
        
        assert 'corruption_results' in results
        assert 'overall_sensitivity' in results
    
    def test_analyze_corruption_sensitivity_structure(self):
        """Test corruption sensitivity results structure."""
        labels = pd.Series([0, 1, 0, 1])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        results = pipeline.analyze_corruption_sensitivity(
            datasets=['rocstories'],
            n_samples=4,
            corruption_types=['shuffle']
        )
        
        assert 'overall_sensitivity' in results
        assert 'most_sensitive_corruption' in results['overall_sensitivity']
        assert 'least_sensitive_corruption' in results['overall_sensitivity']
        assert 'mean_accuracy_drop' in results['overall_sensitivity']


class TestGraphFailures:
    """Tests for graph failure analysis."""
    
    def test_analyze_graph_failures_basic(self):
        """Test basic graph failure analysis."""
        import tempfile
        import os
        
        labels = pd.Series([0, 1, 0, 1])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        graph_df = pd.DataFrame({
            'story_id': ['story_0', 'story_1', 'story_2', 'story_3'],
            'graph_coherence_score': [0.8, 0.3, 0.7, 0.4],
            'topic_velocity': [0.4, 0.6, 0.3, 0.7],
            'fragmentation': [0, 2, 1, 3],
            'label': [1, 0, 1, 0]
        })
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            graph_df.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            results = pipeline.analyze_graph_failures(graph_csv=temp_path)
            
            assert 'graph_feature_comparison' in results
            assert 'feature_correlations_with_failure' in results
            assert 'graph_failure_patterns' in results
        finally:
            os.unlink(temp_path)
    
    def test_analyze_graph_failures_structure(self):
        """Test graph failure analysis results structure."""
        import tempfile
        import os
        
        labels = pd.Series([0, 1, 0, 1])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        graph_df = pd.DataFrame({
            'story_id': ['story_0', 'story_1', 'story_2', 'story_3'],
            'graph_coherence_score': [0.8, 0.3, 0.7, 0.4],
            'topic_velocity': [0.4, 0.6, 0.3, 0.7],
            'fragmentation': [0, 2, 1, 3],
            'label': [1, 0, 1, 0]
        })
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            graph_df.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            results = pipeline.analyze_graph_failures(graph_csv=temp_path)
            
            assert 'n_graph_examples' in results
            assert 'n_matched_correct' in results
            assert 'n_matched_incorrect' in results
            assert results['n_graph_examples'] == 4
        finally:
            os.unlink(temp_path)


class TestMarkdownReport:
    """Tests for markdown report generation."""
    
    def test_generate_markdown_report_basic(self):
        """Test basic markdown report generation."""
        labels = pd.Series([0, 1, 0, 1])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        results = pipeline.run_full_analysis()
        
        report = pipeline.generate_markdown_report(results)
        
        assert isinstance(report, str)
        assert "# Failure Case Analysis Report" in report
        assert "## 1. Hardest Examples" in report
        assert "## 2. Worst Predictions" in report
        assert "## 3. Corruption-Sensitive Cases" in report
        assert "## 4. Graph Failure Cases" in report
    
    def test_generate_markdown_report_sections(self):
        """Test that markdown report contains all required sections."""
        labels = pd.Series([0, 1, 0, 1])
        features = pd.DataFrame({'feat1': [0.1, 0.9, 0.2, 0.8]})
        predictions = np.array([0, 1, 0, 1])
        probabilities = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]
        ])
        
        pipeline = FailureCasePipeline(
            feature_sets={'fs1': features},
            labels=labels,
            predictions={'fs1': predictions},
            probabilities={'fs1': probabilities}
        )
        
        results = pipeline.run_full_analysis()
        results['corruption_analysis'] = {
            'corruption_results': {},
            'overall_sensitivity': {
                'most_sensitive_corruption': 'shuffle',
                'least_sensitive_corruption': 'swap_adjacent',
                'mean_accuracy_drop': 0.1
            }
        }
        results['graph_failure_analysis'] = {
            'graph_feature_comparison': {},
            'feature_correlations_with_failure': {},
            'graph_failure_patterns': {
                'high_fragmentation_failures': [],
                'low_coherence_failures': []
            },
            'n_graph_examples': 0,
            'n_matched_correct': 0,
            'n_matched_incorrect': 0
        }
        
        report = pipeline.generate_markdown_report(results)
        
        assert "Executive Summary" in report
        assert "Key Findings" in report
        assert "Recommendations" in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
