# Benchmark Protocol Compliance Report

**Protocol Version:** v1
**Generated:** 2026-06-16 14:29:35

---

## 1. Protocol Overview

### 1.1 Datasets

| Dataset | Domain | Samples | Avg Sentences |
|---------|--------|---------|---------------|
| rocstories | narrative | 1000 | 5.0 |
| dcwiki | factual | 1000 | 5.0 |
| dcchat | conversational | 1000 | 5.0 |

### 1.2 Primary Metrics

- roc_auc
- f1_score

### 1.3 Reference Baselines

| System | ROC-AUC | F1 | Type |
|--------|---------|-----|------|
| entity_grid | 0.8068 | 0.7709 | external_baseline |
| sbert_global | 0.9999 | 0.9980 | embedding_baseline |
| sbert_consecutive | 0.9993 | 0.9934 | embedding_baseline |
| interaction_entropy | 0.9969 | 0.9780 | single_feature |
| von_neumann_entropy | 0.9290 | 0.8821 | single_feature |
| graph_density | 0.9877 | 0.9449 | single_feature |
| graph_coherence_score | 0.9780 | 0.9425 | single_feature |
| quantum_pipeline_neighbor | 0.9934 | 0.9589 | single_feature |
| quantum_pipeline_full | 0.9790 | 0.9211 | fixed_formula |
| handcrafted_formula | 0.9886 | 0.9629 | fixed_formula |

---

## 2. System Validation

- **Total systems:** 26
- **Compliant systems:** 26
- **Total warnings:** 37
- **Total errors:** 0

### 2.1 System Results

| Config | Features | ROC-AUC | F1 | Accuracy | CI (lo) | CI (hi) | Compliant |
|--------|----------|---------|-----|----------|---------|---------|-----------|
| RF — Full Fusion (all) | 19 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Entropy + Graph-B | 12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Classical + Entropy | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Classical + Graph-J | 7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Classical + Graph-B | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Graph-B only | 7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Classical only | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| RF — Entropy only | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| LR — Entropy + Graph-B | 12 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| LR — Full Fusion (all) | 19 | 1.0000 | 0.9990 | 0.9990 | 0.9999 | 1.0000 | Yes |
| RF — Entropy + Graph-J | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Yes |
| LR — Entropy only | 5 | 0.9999 | 0.9980 | 0.9980 | 0.9998 | 1.0000 | Yes |
| LR — Classical + Entropy | 8 | 0.9998 | 0.9980 | 0.9980 | 0.9993 | 1.0000 | Yes |
| LR — Entropy + Graph-J | 9 | 0.9997 | 0.9980 | 0.9980 | 0.9992 | 1.0000 | Yes |
| LR — Classical + Graph-B | 10 | 0.9996 | 0.9970 | 0.9970 | 0.9990 | 1.0000 | Yes |
| LR — Graph-B only | 7 | 0.9995 | 0.9960 | 0.9960 | 0.9987 | 1.0000 | Yes |
| XGB — Full Fusion (all) | 19 | 0.9990 | 0.9990 | 0.9990 | 0.9968 | 1.0000 | Yes |
| RF — Graph-J only | 4 | 0.9980 | 0.9980 | 0.9980 | 0.9950 | 1.0000 | Yes |
| LGB — Full Fusion (all) | 19 | 0.9980 | 0.9990 | 0.9990 | 0.9925 | 1.0000 | Yes |
| LR — Classical + Graph-J | 7 | 0.9974 | 0.9715 | 0.9720 | 0.9958 | 0.9986 | Yes |
| Entropy-only score | 1 | 0.9969 | 0.9780 | 0.9780 | 0.9950 | 0.9983 | Yes |
| Interaction-only score | 1 | 0.9969 | 0.9780 | 0.9780 | 0.9949 | 0.9983 | Yes |
| LR — Classical only | 3 | 0.9929 | 0.9579 | 0.9590 | 0.9899 | 0.9954 | Yes |
| Handcrafted (full formula) | 1 | 0.9886 | 0.9629 | 0.9640 | 0.9837 | 0.9925 | Yes |
| LR — Graph-J only | 4 | 0.9866 | 0.9458 | 0.9440 | 0.9814 | 0.9914 | Yes |
| Graph-only score | 1 | 0.9780 | 0.9425 | 0.9430 | 0.9692 | 0.9858 | Yes |

---

## 3. Improvement Over Baselines

**Best System:** RF — Full Fusion (all)
- ROC-AUC: 1.0000
- F1: 1.0000

| Baseline | AUC Improvement | F1 Improvement | AUC Ratio |
|----------|-----------------|----------------|-----------|
| entity_grid | +0.1932 | +0.2291 | 1.2395 |
| sbert_global | +0.0001 | +0.0020 | 1.0001 |
| sbert_consecutive | +0.0007 | +0.0066 | 1.0007 |
| interaction_entropy | +0.0031 | +0.0220 | 1.0031 |
| von_neumann_entropy | +0.0710 | +0.1179 | 1.0764 |
| graph_density | +0.0123 | +0.0551 | 1.0125 |
| graph_coherence_score | +0.0220 | +0.0575 | 1.0225 |
| quantum_pipeline_neighbor | +0.0066 | +0.0411 | 1.0066 |
| quantum_pipeline_full | +0.0210 | +0.0789 | 1.0215 |
| handcrafted_formula | +0.0114 | +0.0371 | 1.0115 |
| no_entanglement | +0.7667 | +1.0000 | 4.2863 |

---

## 4. Feature Group Analysis

| Feature Group | LR AUC | RF AUC | Features | Gain vs Classical |
|---------------|--------|--------|----------|-------------------|
| Baseline (Classical Only) | 0.9929 | 1.0000 | 3 | None |
| Entropy Only | 0.9999 | 1.0000 | 5 | +0.0070 |
| Graph Only | 0.9866 | 0.9980 | 4 | -0.0063 |
| Classical + Graph | 0.9974 | 1.0000 | 7 | +0.0045 |
| Classical + Entropy | 0.9998 | 1.0000 | 8 | +0.0069 |
| Entropy + Graph | 0.9997 | 1.0000 | 9 | +0.0068 |
| Full Pipeline (All) | 0.9997 | 1.0000 | 12 | +0.0068 |

---

## 5. Warnings and Recommendations

### 5.1 Warnings

**RF — Full Fusion (all):**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Entropy + Graph-B:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Classical + Entropy:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Classical + Graph-J:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Classical + Graph-B:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Graph-B only:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Classical only:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Entropy only:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**LR — Entropy + Graph-B:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**LR — Full Fusion (all):**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**RF — Entropy + Graph-J:**
- Missing n_samples
- Perfect AUC=1.0 - verify no data leakage
**LR — Entropy only:**
- Missing n_samples
**LR — Classical + Entropy:**
- Missing n_samples
**LR — Entropy + Graph-J:**
- Missing n_samples
**LR — Classical + Graph-B:**
- Missing n_samples
**LR — Graph-B only:**
- Missing n_samples
**XGB — Full Fusion (all):**
- Missing n_samples
**RF — Graph-J only:**
- Missing n_samples
**LGB — Full Fusion (all):**
- Missing n_samples
**LR — Classical + Graph-J:**
- Missing n_samples
**Entropy-only score:**
- Missing n_samples
**Interaction-only score:**
- Missing n_samples
**LR — Classical only:**
- Missing n_samples
**Handcrafted (full formula):**
- Missing n_samples
**LR — Graph-J only:**
- Missing n_samples
**Graph-only score:**
- Missing n_samples

### 5.3 Recommendations

1. **Perfect AUC detection:** Systems with AUC=1.0 should verify no data leakage
2. **Confidence intervals:** All systems should report 95% CI
3. **Statistical tests:** Use paired t-tests for system comparisons
4. **Reproducibility:** Run experiments with multiple seeds (10+)

---

*Report generated by BenchmarkStandardization v1.0*