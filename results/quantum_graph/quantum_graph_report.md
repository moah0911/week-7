# Quantum Graph Feature Evaluation Report

Generated: 2026-06-19 11:01:55

## Ablation Study Results

| Feature Set | # Features | LR AUC | RF AUC | LR Gain | RF Gain |
|-------------|------------|--------|--------|---------|---------|
| Baseline (3 features) | 3 | 0.9932 (0.0024) | 1.0000 (0.0000) | +0.0000 | +0.0000 |
| Entropy (5 features) | 5 | 1.0000 (0.0000) | 1.0000 (0.0000) | +0.0068 | +0.0000 |
| Graph-B (5 features) | 5 | 0.9997 (0.0003) | 1.0000 (0.0000) | +0.0065 | +0.0000 |
| Quantum Graph (5 features) | 5 | 0.9856 (0.0053) | 1.0000 (0.0000) | -0.0076 | +0.0000 |
| Baseline + Quantum (8 features) | 8 | 0.9972 (0.0013) | 1.0000 (0.0000) | +0.0040 | +0.0000 |
| Entropy + Quantum (10 features) | 10 | 1.0000 (0.0000) | 1.0000 (0.0000) | +0.0068 | +0.0000 |
| Graph-B + Quantum (10 features) | 10 | 0.9998 (0.0002) | 1.0000 (0.0000) | +0.0066 | +0.0000 |
| Full (34 features) | 34 | 1.0000 (0.0000) | 1.0000 (0.0000) | +0.0068 | +0.0000 |

## Feature Importance by Group

| Group | Importance |
|-------|------------|
| entropy | 0.0508 |
| baseline | 0.0472 |
| graph_b | 0.0432 |
| quantum_graph | 0.0278 |
| graph_j | 0.0156 |

## Top 10 Features

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | interaction_entropy | 0.1740 |
| 2 | topic_velocity | 0.1644 |
| 3 | neighbor_score | 0.1289 |
| 4 | graph_density | 0.0823 |
| 5 | quantum_density | 0.0806 |
| 6 | structural_entropy | 0.0671 |
| 7 | b_graph_coherence_score | 0.0441 |
| 8 | graph_coherence_score | 0.0348 |
| 9 | component_ratio | 0.0314 |
| 10 | quantum_connectivity | 0.0286 |

## Summary

- **Best LR Experiment:** Entropy + Quantum (10 features) (AUC=1.0000)
- **Best RF Experiment:** Baseline (3 features) (AUC=1.0000)
- **Quantum-Only Improvement vs Baseline:** -0.0076
- **Most Important Group:** entropy
