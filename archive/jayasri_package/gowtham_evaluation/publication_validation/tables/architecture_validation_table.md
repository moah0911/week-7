# Architecture Validation Report — Day 50

**Generated:** 2026-07-02T15:00:36.059670
**Unified CSV:** `data/features/unified_coherence_features.csv`

---

## Summary

- **Modules validated:** 13/13
- **Checks passed:** 33/33
- **Checks failed:** 0
- **Pass rate:** 33/33

## Module Feature Synchronization

| Module | Expected | Present | Missing | Status |
|--------|----------|---------|---------|--------|
| baseline | 3 | 3 | 0 | PASS |
| entropy | 5 | 5 | 0 | PASS |
| quantum_graph | 5 | 5 | 0 | PASS |
| quantum_state | 19 | 19 | 0 | PASS |
| quantum_attention | 7 | 7 | 0 | PASS |
| propagation | 3 | 3 | 0 | PASS |
| graph_structural | 16 | 16 | 0 | PASS |
| graph_embeddings | 16 | 16 | 0 | PASS |
| interaction | 5 | 5 | 0 | PASS |
| mlp_fusion | 11 | 11 | 0 | PASS |
| attention_fusion | 10 | 10 | 0 | PASS |
| reliability | 3 | 3 | 0 | PASS |
| unified_output | 4 | 4 | 0 | PASS |

## Interface Consistency

- **Total columns:** 113
- **Numeric columns:** 113
- **High NaN columns:** 0
- **Outlier columns:** 8
- **Issues:**
  - OUTLIERS: modularity (IQR range exceeded)
  - OUTLIERS: embedding_2 (IQR range exceeded)
  - OUTLIERS: embedding_3 (IQR range exceeded)
  - OUTLIERS: embedding_8 (IQR range exceeded)
  - OUTLIERS: embedding_10 (IQR range exceeded)
  - OUTLIERS: embedding_11 (IQR range exceeded)
  - OUTLIERS: reliability_weight (IQR range exceeded)
  - OUTLIERS: confidence (IQR range exceeded)

## Inference Pipeline Performance

- **CV Folds:** 5
- **Mean AUC:** 0.9999 +/- 0.0002
- **Mean F1:** 0.999 +/- 0.002
- **Mean Accuracy:** 0.999 +/- 0.002
- **Samples:** 1000
- **Features:** 113

## Runtime Stability

- **Mean time:** 0.0159s
- **Per-sample:** 15.85us
- **Stability:** STABLE

## Module Compatibility

- **Modules compared:** 13
- **High-correlation pairs:** 48
  - Details:
    - attention_fusion_vs_interaction: 0.9064
    - attention_fusion_vs_mlp_fusion: 0.8205
    - attention_fusion_vs_quantum_graph: 0.8725
    - baseline_vs_interaction: 0.8288
    - baseline_vs_mlp_fusion: 0.8706
    - baseline_vs_quantum_graph: 0.8009
    - baseline_vs_reliability: 0.8668
    - baseline_vs_unified_output: 0.8589
    - interaction_vs_attention_fusion: 0.9064
    - interaction_vs_baseline: 0.8288
    - interaction_vs_mlp_fusion: 0.9051
    - interaction_vs_quantum_graph: 0.9823
    - interaction_vs_quantum_state: 0.8774
    - interaction_vs_reliability: 0.8606
    - interaction_vs_unified_output: 0.8564
    - mlp_fusion_vs_attention_fusion: 0.8205
    - mlp_fusion_vs_baseline: 0.8706
    - mlp_fusion_vs_interaction: 0.9051
    - mlp_fusion_vs_quantum_graph: 0.866
    - mlp_fusion_vs_quantum_state: 0.8991
    - mlp_fusion_vs_reliability: 0.9768
    - mlp_fusion_vs_unified_output: 0.978
    - quantum_attention_vs_quantum_state: 0.8512
    - quantum_graph_vs_attention_fusion: 0.8725
    - quantum_graph_vs_baseline: 0.8009
    - quantum_graph_vs_interaction: 0.9823
    - quantum_graph_vs_mlp_fusion: 0.866
    - quantum_graph_vs_quantum_state: 0.8525
    - quantum_graph_vs_reliability: 0.8191
    - quantum_graph_vs_unified_output: 0.8134
    - quantum_state_vs_interaction: 0.8774
    - quantum_state_vs_mlp_fusion: 0.8991
    - quantum_state_vs_quantum_attention: 0.8512
    - quantum_state_vs_quantum_graph: 0.8525
    - quantum_state_vs_reliability: 0.8067
    - quantum_state_vs_unified_output: 0.806
    - reliability_vs_baseline: 0.8668
    - reliability_vs_interaction: 0.8606
    - reliability_vs_mlp_fusion: 0.9768
    - reliability_vs_quantum_graph: 0.8191
    - reliability_vs_quantum_state: 0.8067
    - reliability_vs_unified_output: 0.999
    - unified_output_vs_baseline: 0.8589
    - unified_output_vs_interaction: 0.8564
    - unified_output_vs_mlp_fusion: 0.978
    - unified_output_vs_quantum_graph: 0.8134
    - unified_output_vs_quantum_state: 0.806
    - unified_output_vs_reliability: 0.999

---

## Conclusion

All architecture validation checks **PASSED**.
