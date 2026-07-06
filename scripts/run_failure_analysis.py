#!/usr/bin/env python3
"""Script to run failure case analysis.

This script runs the failure case analysis pipeline on the coherence prediction models,
identifying prediction failures, error patterns, and difficult examples.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from pathlib import Path

from src.failure_analysis import FailureCasePipeline
from src.dataset_loader import DatasetLoader
from src.feature_extractor import CoherenceFeatureExtractor
from src.embeddings import get_sentence_transformer


def load_and_extract_features(dataset_name: str, n_samples: int = 500) -> tuple:
    """
    Load dataset and extract features.
    
    Args:
        dataset_name: Name of dataset to load (rocstories, DCwiki, DCchat)
        n_samples: Number of samples to use
        
    Returns:
        Tuple of (features_df, labels)
    """
    loader = DatasetLoader()
    extractor = CoherenceFeatureExtractor()
    
    print(f"Loading {dataset_name}...")
    
    if dataset_name == 'rocstories':
        examples = loader.load('rocstories', split='test')
    elif dataset_name == 'DCwiki':
        examples = loader.load('discoeval', split='test', task='DCwiki')
    elif dataset_name == 'DCchat':
        examples = loader.load('discoeval', split='test', task='DCchat')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    if len(examples) > n_samples:
        import random
        random.seed(42)
        examples = random.sample(examples, n_samples)
    
    print(f"Extracting features for {len(examples)} examples...")
    
    features_list = []
    labels = []
    
    for ex in examples:
        sentences = ex.sentences
        label = ex.label
        
        features = extractor.extract_features_single(sentences)
        features_list.append(features)
        labels.append(label)
    
    features_df = pd.DataFrame(features_list, columns=CoherenceFeatureExtractor.get_feature_names())
    labels = pd.Series(labels)
    
    return features_df, labels


def main():
    """Run failure case analysis."""
    output_dir = Path("results/failure_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = ['rocstories', 'DCwiki', 'DCchat']
    
    all_features = {}
    all_labels = {}
    
    for dataset in datasets:
        features, labels = load_and_extract_features(dataset, n_samples=500)
        all_features[dataset] = features
        all_labels[dataset] = labels
        print(f"{dataset}: {len(features)} examples, {features.shape[1]} features")
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_predict
    
    predictions = {}
    probabilities = {}
    
    for dataset in datasets:
        print(f"\nTraining model for {dataset}...")
        
        features = all_features[dataset]
        labels = all_labels[dataset]
        
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(features_scaled, labels)
        
        preds = model.predict(features_scaled)
        probs = model.predict_proba(features_scaled)
        
        predictions[dataset] = preds
        probabilities[dataset] = probs
        
        accuracy = np.mean(preds == labels)
        print(f"{dataset} accuracy: {accuracy:.4f}")
    
    print("\nRunning failure case analysis...")
    
    pipeline = FailureCasePipeline(
        feature_sets=all_features,
        labels=all_labels[datasets[0]],
        predictions=predictions,
        probabilities=probabilities
    )
    
    results = pipeline.run_full_analysis()
    
    report = pipeline.generate_report(results)
    print(report)
    
    report_path = output_dir / "failure_analysis_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\nReport saved to {report_path}")
    
    print("\nRunning corruption sensitivity analysis...")
    corruption_results = pipeline.analyze_corruption_sensitivity(
        datasets=datasets,
        n_samples=500,
        corruption_types=['shuffle', 'swap_adjacent', 'random_insertion']
    )
    results['corruption_analysis'] = corruption_results
    print("Corruption analysis complete.")
    
    print("\nRunning graph failure analysis...")
    graph_results = pipeline.analyze_graph_failures(
        graph_csv='data/features/bhaskar_graph_features_v2.csv'
    )
    results['graph_failure_analysis'] = graph_results
    print("Graph failure analysis complete.")
    
    print("\nGenerating markdown report...")
    markdown_report = pipeline.generate_markdown_report(results)
    
    markdown_path = output_dir / "failure_case_report.md"
    with open(markdown_path, 'w') as f:
        f.write(markdown_report)
    print(f"Markdown report saved to {markdown_path}")
    
    import json
    
    serializable_results = {
        'failure_statistics': results['failure_statistics'],
        'consistent_failures': results['consistent_failures'],
        'pattern_analyses': {},
        'difficulty_analyses': {},
        'corruption_analysis': {
            'corruption_results': {},
            'overall_sensitivity': corruption_results.get('overall_sensitivity', {})
        },
        'graph_failure_analysis': {
            'graph_feature_comparison': graph_results.get('graph_feature_comparison', {}),
            'feature_correlations_with_failure': graph_results.get('feature_correlations_with_failure', {}),
            'graph_failure_patterns': {
                'high_fragmentation_failures': graph_results.get('graph_failure_patterns', {}).get('high_fragmentation_failures', []),
                'low_coherence_failures': graph_results.get('graph_failure_patterns', {}).get('low_coherence_failures', [])
            },
            'n_graph_examples': graph_results.get('n_graph_examples', 0),
            'n_matched_correct': graph_results.get('n_matched_correct', 0),
            'n_matched_incorrect': graph_results.get('n_matched_incorrect', 0)
        }
    }
    
    for dataset_name, dataset_results in corruption_results.get('corruption_results', {}).items():
        serializable_results['corruption_analysis']['corruption_results'][dataset_name] = {}
        for corruption_type, stats in dataset_results.items():
            serializable_results['corruption_analysis']['corruption_results'][dataset_name][corruption_type] = {
                'original_accuracy': stats['original_accuracy'],
                'corrupted_accuracy': stats['corrupted_accuracy'],
                'accuracy_drop': stats['accuracy_drop'],
                'n_examples': stats['n_examples'],
                'most_sensitive_examples': stats['most_sensitive_examples'][:10]
            }
    
    for fs_name in results['pattern_analyses']:
        serializable_results['pattern_analyses'][fs_name] = {
            'label_bias': results['pattern_analyses'][fs_name]['label_bias'],
            'confidence_patterns': results['pattern_analyses'][fs_name]['confidence_patterns'],
            'systematic_errors': results['pattern_analyses'][fs_name]['systematic_errors']
        }
    
    for fs_name in results['difficulty_analyses']:
        serializable_results['difficulty_analyses'][fs_name] = {
            'complexity': {
                'mean_complexity': results['difficulty_analyses'][fs_name]['complexity']['mean_complexity'],
                'std_complexity': results['difficulty_analyses'][fs_name]['complexity']['std_complexity']
            },
            'difficulty': {
                'difficulty_groups': results['difficulty_analyses'][fs_name]['difficulty']['difficulty_groups'],
                'mean_difficulty': results['difficulty_analyses'][fs_name]['difficulty']['mean_difficulty']
            },
            'feature_importance': results['difficulty_analyses'][fs_name]['feature_importance']
        }
    
    json_path = output_dir / "failure_analysis_results.json"
    with open(json_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    print(f"Results saved to {json_path}")
    
    print("\n" + "=" * 60)
    print("FAILURE ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
