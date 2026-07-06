#!/usr/bin/env python3
"""
Run Quantum Graph Feature Evaluation

Executes ablation study comparing Bhaskar's quantum graph features
with baseline, entropy, and graph feature sets.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from quantum_graph_evaluation import QuantumGraphEvaluator


def main():
    print("=" * 60)
    print("QUANTUM GRAPH FEATURE EVALUATION")
    print("=" * 60)
    print()
    print("Feature Groups:")
    print("  - Baseline (3): neighbor_score, coherence_score, n_shifts")
    print("  - Entropy (5): von_neumann_entropy, interaction_entropy, ...")
    print("  - Graph-J (16): graph_density, graph_coherence_score, ...")
    print("  - Graph-B (5): b_graph_coherence_score, spectral_entropy, ...")
    print("  - Quantum Graph (5): quantum_density, quantum_connectivity, ...")
    print()
    print("Experiments:")
    print("  1. Baseline only (3 features)")
    print("  2. Entropy only (5 features)")
    print("  3. Graph-B only (5 features)")
    print("  4. Quantum Graph only (5 features)")
    print("  5. Baseline + Quantum (8 features)")
    print("  6. Entropy + Quantum (10 features)")
    print("  7. Graph-B + Quantum (10 features)")
    print("  8. Full (34 features)")
    print()

    evaluator = QuantumGraphEvaluator(data_dir=".", results_dir="results/quantum_graph")
    results = evaluator.run_all()

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    summary = results["summary"]
    print(f"Best LR Experiment: {summary['best_lr_experiment']} (AUC={summary['best_lr_auc']:.4f})")
    print(f"Best RF Experiment: {summary['best_rf_experiment']} (AUC={summary['best_rf_auc']:.4f})")
    print(f"Quantum-Only Improvement vs Baseline: {summary['quantum_only_improvement']:+.4f}")
    print(f"Most Important Group: {summary['best_group']}")
    print()
    print("Ablation Results:")
    print("-" * 80)
    print(f"{'Feature Set':<35} {'#Features':>10} {'LR AUC':>12} {'RF AUC':>12} {'LR Gain':>12}")
    print("-" * 80)
    for row in results["ablation_results"]:
        gain = row["lr_gain"]
        gain_str = f"+{gain:.4f}" if gain >= 0 else f"{gain:.4f}"
        print(
            f"{row['experiment']:<35} {row['n_features']:>10} "
            f"{row['lr_auc']:>10.4f}  {row['rf_auc']:>10.4f}  {gain_str:>10}"
        )
    print("-" * 80)
    print()
    print(f"Results saved to: {evaluator.results_dir}/")


if __name__ == "__main__":
    main()
