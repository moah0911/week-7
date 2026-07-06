# Module Ablation Table — Unified Coherence Pipeline

**Source:** `day47_unified_report.json`, `day48_integration_report.json`  
**Dataset:** ROCStories (1,000 paragraphs, 5-fold CV, seed=42)  
**Classifier:** Logistic Regression (max_iter=1000, balanced)

---

## Table 1: Individual Module Performance (LR)

| Rank | Module | Features | AUC | F1 | Top Feature | Cohen's d (top) |
|------|--------|----------|-----|-----|-------------|-----------------|
| 1 | Entropy | 5 | 0.9999 | 0.9960 | interaction_entropy | 2.42 |
| 2 | Learned Entanglement | 5 | 0.9987 | 0.9839 | quantum_entropy_alignment | — |
| 3 | Graph Structural | 9 | 0.9982 | 0.9678 | graph_coherence_score | — |
| 4 | Quantum Graph | 5 | 0.9855 | 0.9550 | quantum_density | 3.08 |
| 5 | Quantum State | 19 | 0.9852 | 0.9263 | phase_entropy | — |
| 6 | Quantum Attention | 3 | 0.9593 | 0.8937 | State-Aware Attention | 2.40 |
| 7 | Propagation | 3 | 0.8354 | — | State Diffusion | 0.86 |
| 8 | Graph Embeddings | 16 | 0.7569 | 0.6701 | embedding_* (unsupervised) | — |

---

## Table 2: Feature Combination Study (LR)

| Rank | Configuration | Features | AUC | F1 | Gain vs Entropy Only |
|------|---------------|----------|-----|-----|----------------------|
| 1 | Entropy + Graph Embeddings | 21 | **1.0000** | 0.9970 | +0.0001 |
| 2 | Entropy + Graph Structural + Graph Embeddings | 30 | **1.0000** | 0.9980 | +0.0001 |
| 3 | Entropy + Quantum Graph + Graph Embeddings | 26 | **1.0000** | 0.9970 | +0.0001 |
| 4 | Entropy only | 5 | 0.9999 | 0.9960 | baseline |
| 5 | Full Architecture (all 8 modules) | 100 | 0.9999 | 0.9990 | +0.0000 |
| 6 | Graph only (structural + embeddings) | 25 | 0.9992 | 0.9901 | -0.0007 |
| 7 | Quantum only (graph + state + attention) | 27 | 0.9886 | 0.9531 | -0.0113 |

---

## Table 3: Architecture Integration Study (LR + MLP)

| Configuration | Features | LR AUC | LR F1 | MLP AUC | MLP F1 |
|---------------|----------|--------|-------|---------|--------|
| 1. Entropy only | 5 | 0.9999 | 0.9960 | — | — |
| 2. Graph only | 25 | 0.9992 | 0.9901 | — | — |
| 3. Quantum only | 27 | 0.9886 | 0.9531 | — | — |
| 4. Entropy + Graph | 30 | **1.0000** | 0.9980 | — | — |
| 5. Graph + Quantum | 52 | 0.9991 | 0.9911 | — | — |
| 6. Entropy + Quantum | 32 | 0.9996 | 0.9940 | — | — |
| 7. Full Architecture | 57 | 0.9997 | 0.9980 | 0.9998 | 0.9990 |
| Unified MLP (all modules) | 100 | — | — | **1.0000** | 0.9990 |

---

## Table 4: Key Feature Attention Rankings (MLP Fusion)

| Rank | Feature | Attention Weight | Module |
|------|---------|------------------|--------|
| 1 | phase_7 | 0.0713 | Quantum State |
| 2 | amplitude_3 | 0.0540 | Quantum State |
| 3 | amplitude_std | 0.0475 | Quantum State |
| 4 | amplitude_0 | 0.0429 | Quantum State |
| 5 | phase_4 | 0.0417 | Quantum State |

---

## Table 5: Reliability & Calibration

| Metric | Value | Source |
|--------|-------|--------|
| MLP AUC | 1.0000 | Day 44 fusion |
| MLP F1 | 0.9950 | Day 44 fusion |
| Optimal Temperature (T) | 1.7345 | Day 45 reliability |
| Raw ECE | 0.2829 | Day 45 reliability |
| Brier Score (raw) | 0.0044 | Day 45 reliability |
| Brier Score (calibrated) | 0.0038 | Day 45 reliability |
| High reliability samples (%) | 99.3% | Day 45 reliability |
| Uncertain predictions | 3 / 1000 | Day 45 reliability |
| Zero high-confidence errors | Yes | Day 45 reliability |

---

## Key Findings

1. **Entropy is the dominant signal** — 5 features achieve AUC=0.9999, beating all other standalone modules
2. **Graph embeddings are complementary** — 16 features (AUC=0.7569 alone) uniquely push Entropy from 0.9999 → 1.0000
3. **Best minimum-sufficient configuration: Entropy + Graph (30 features, AUC=1.0000)**
4. **Full architecture does not outperform Entropy+Graph** — simpler is better on this dataset
5. **Quantum features are strong standalone** (AUC≈0.985) but redundant with entropy at combination level
6. **Propagation features are weakest** (AUC=0.8354) — candidates for removal in lean model
7. **MLP Fusion achieves AUC=1.0000** with attention weighting on quantum state features (phase encoding)

---

*Table generated for Publication Evidence Package v2.0 — Week 7 Integration*
