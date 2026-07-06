# Day 23 — Baseline Comparison Analysis

## Classification Performance

| Method | ROC-AUC | F1 | Accuracy | Score Mean | Score Std |
|---|---|---|---|---|---|
| SBERT Cosine | 0.5184 | 0.2462 | 0.5100 | 0.4007 | 0.0926 |
| Entity Continuity | 0.4784 | 0.0000 | 0.5000 | 0.1372 | 0.0855 |
| Global Coherence | 0.5403 | 0.6500 | 0.5100 | 0.5788 | 0.0642 |
| BGE-M3 Cosine | 0.5412 | 0.6667 | 0.5050 | 0.6171 | 0.0516 |
| Graph Coherence | 0.5228 | 0.6689 | 0.5050 | 0.5997 | 0.1896 |

## Ranking Performance (DC tasks)

| Method | MRR | Top-1 Acc | Spearman | NDCG | Mean Rank | Tie Fraction |
|---|---|---|---|---|---|---|
| SBERT Cosine | 0.5610 | 0.3600 | 0.2200 | 0.6610 | 1.7 | 0.0000 |
| Entity Continuity | 0.4480 | 0.2200 | -0.0051 | 0.5673 | 2.2 | 0.0000 |
| Global Coherence | 0.3603 | 0.1200 | -0.1257 | 0.3913 | 3.0 | 0.0000 |
| BGE-M3 Cosine | 0.4653 | 0.2400 | 0.0838 | 0.5519 | 2.2 | 0.0000 |

## Pairwise Preference (BSO tasks)

| Method | Pair Accuracy | Separation | Ties |
|---|---|---|---|
| SBERT Cosine | 0.5000 | 0.0000 | 150 |
| Entity Continuity | 0.5000 | 0.0000 | 150 |
| Global Coherence | 0.5000 | 0.0000 | 150 |
| BGE-M3 Cosine | 0.5000 | 0.0000 | 150 |

## Strengths & Weaknesses Analysis

### Best by ROC-AUC: BGE-M3 Cosine (0.5412)
### Best by F1: Graph Coherence (0.6689)

### Per-Baseline Analysis

#### SBERT Cosine

- **Weak** discriminative power (ROC-AUC < 0.6)
- Weak pairwise preference — struggles with sentence ordering

#### Entity Continuity

- **Weak** discriminative power (ROC-AUC < 0.6)
- Weak pairwise preference — struggles with sentence ordering

#### Global Coherence

- **Weak** discriminative power (ROC-AUC < 0.6)
- Weak pairwise preference — struggles with sentence ordering

#### BGE-M3 Cosine

- **Weak** discriminative power (ROC-AUC < 0.6)
- Weak pairwise preference — struggles with sentence ordering

#### Graph Coherence

- **Weak** discriminative power (ROC-AUC < 0.6)

## Key Findings

1. **Local vs Global**: Local baselines (SBERT, BGE-M3) capture adjacent similarity but may miss paragraph-level coherence structure.
2. **Entity Limitations**: Entity continuity baseline is sensitive to entity sparsity and topic-shifting paragraphs.
3. **Global Coherence**: The global coherence baseline captures paragraph-wide signals but may over-smooth local disruptions.
4. **Ranking Invariance**: Symmetric scoring functions (cosine) produce ties in BSO ranking tasks.
5. **Graph Integration**: Graph scores (when available) may capture structural properties missing from embedding-based methods.
