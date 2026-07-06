# Benchmark Protocol v1.0

**Quantum Multi-Sentence Coherence Modeling Project**  
**Version:** 1.0  
**Date:** June 15, 2026  
**Author:** Evaluation, Validation and Benchmarking Lead

---

## 1. Overview

This document defines the official benchmark standards for the Quantum Multi-Sentence Coherence Modeling Project. All experiments must follow these protocols to ensure consistency, reproducibility, and fair comparison across methods.

---

## 2. Official Datasets

### 2.1 Primary Datasets

| Dataset | Domain | Size | Avg Sentences | Source |
|---------|--------|------|---------------|--------|
| ROCStories | Narrative | 1,000 | 5.0 | Cloze-style stories |
| DCwiki | Factual | 1,000 | 5.0 | Wikipedia paragraphs |
| DCchat | Conversational | 1,000 | 5.0 | Chat conversations |

### 2.2 Extended Datasets

| Dataset | Domain | Description |
|---------|--------|-------------|
| BSOrocstory | Narrative | Breaking sentence order - ROCStories |
| BSOwiki | Factual | Breaking sentence order - Wikipedia |
| BSOarxiv | Technical | Breaking sentence order - ArXiv |

### 2.3 Dataset Requirements

- **Balanced classes:** 500 coherent, 500 incoherent per dataset
- **Incoherent sources:**
  - Cross-story: 200 examples
  - Filler: 150 examples
  - Cross-domain: 150 examples
- **Minimum sentences per example:** 3
- **Maximum sentences per example:** 10

---

## 3. Evaluation Metrics

### 3.1 Primary Metrics (Required)

| Metric | Description | Formula |
|--------|-------------|---------|
| **ROC-AUC** | Area under ROC curve | Main evaluation metric |
| **F1-Score** | Harmonic mean of precision and recall | 2 * (P * R) / (P + R) |

### 3.2 Secondary Metrics (Recommended)

| Metric | Description |
|--------|-------------|
| Accuracy | Correct predictions / total |
| Precision | True positives / predicted positives |
| Recall | True positives / actual positives |
| Brier Score | Mean squared error of probabilities |
| Log Loss | Negative log-likelihood |

### 3.3 Calibration Metrics (Optional)

| Metric | Description |
|--------|-------------|
| ECE | Expected Calibration Error |
| MCE | Maximum Calibration Error |

### 3.4 Ranking Metrics (Optional)

| Metric | Description |
|--------|-------------|
| MRR | Mean Reciprocal Rank |
| NDCG@k | Normalized Discounted Cumulative Gain |
| Precision@k | Precision at k |

---

## 4. Experimental Procedures

### 4.1 Cross-Validation Strategy

```
Method: 5-fold Stratified Cross-Validation
Random seed: 42 (default)
Stratification: Maintain class balance in each fold
```

### 4.2 Feature Scaling

```
Method: StandardScaler (zero mean, unit variance)
Fit on: Training fold only
Transform: Both training and test folds
```

### 4.3 Classifier Configuration

| Classifier | Configuration |
|------------|---------------|
| LogisticRegression | max_iter=1000, class_weight='balanced', random_state=42 |
| RandomForest | n_estimators=100, class_weight='balanced', random_state=42 |
| XGBoost | n_estimators=100, random_state=42 |
| LightGBM | n_estimators=100, random_state=42 |

### 4.4 Random Seed Protocol

- **Default seed:** 42
- **Reproducibility studies:** Seeds 42-51 (10 seeds)
- **All random operations** must use explicit seeds

---

## 5. Reference Baselines

### 5.1 External Baselines

| System | ROC-AUC | F1 | Accuracy | Cohen's d | Source |
|--------|---------|-----|----------|-----------|--------|
| Entity Grid Baseline | 0.8068 | 0.7709 | 0.7890 | 1.3032 | Barzilay & Lapata (2008) |

**Note:** Entity grid results are on the same 1,000 paragraphs used by the full fusion model (5-fold CV).

### 5.2 Internal Baselines

| System | ROC-AUC | F1 | Type |
|--------|---------|-----|------|
| SBERT Global (real) | 0.9999 | 0.9980 | Embedding baseline |
| SBERT Consecutive (real) | 0.9993 | 0.9934 | Embedding baseline |
| Interaction Entropy | 0.9969 | 0.9780 | Single feature |
| Von Neumann Entropy | 0.9290 | 0.8821 | Single feature |
| Graph Density | 0.9877 | 0.9449 | Single feature |
| Graph Coherence Score | 0.9780 | 0.9425 | Single feature |

### 5.3 Target System

| System | ROC-AUC | F1 | Features |
|--------|---------|-----|----------|
| Full Fusion (RF) | 1.0000 | 1.0000 | 19 |
| Entropy Only (RF) | 1.0000 | 1.0000 | 5 |
| Classical Only (RF) | 1.0000 | 1.0000 | 3 |

---

## 6. Feature Groups

### 6.1 Classical Features (3)

| Feature | Description |
|---------|-------------|
| coherence_score | Overall coherence score |
| neighbor_score | Neighbor similarity score |
| n_shifts | Number of topic shifts |

### 6.2 Entropy Features (5)

| Feature | Description |
|---------|-------------|
| von_neumann_entropy | Quantum entropy measure |
| interaction_entropy | Interaction-based entropy |
| structural_entropy | Structural entropy |
| normalized_entropy | Normalized entropy |
| entropy_coherence_score | Entropy-based coherence |

### 6.3 Graph Features (4)

| Feature | Description |
|---------|-------------|
| graph_coherence_score | Graph-based coherence |
| graph_density | Graph density |
| pagerank_max | Maximum PageRank |
| degree_centrality_max | Maximum degree centrality |

### 6.4 Bhaskar Graph Features (11)

| Feature | Category |
|---------|----------|
| graph_coherence_score | Coherence |
| spectral_entropy | Spectral |
| fiedler_value | Spectral |
| contradiction_score | Semantic |
| topic_velocity | Semantic |
| graph_density | Density |
| pagerank_max | Centrality |
| communities | Community |
| modularity | Community |
| avg_shortest_path | Structural |
| fragmentation | Fragmentation |

---

## 7. Reporting Standards

### 7.1 Required Table Format

```
| Config | n_features | ROC-AUC | F1 | Accuracy | Precision | Recall | AUC CI (lo) | AUC CI (hi) |
```

### 7.2 Confidence Intervals

- **Level:** 95% confidence interval
- **Method:** Bootstrap (1000 iterations) or fold-based
- **Format:** [lower, upper]

### 7.3 Statistical Significance Tests

| Test | Use Case |
|------|----------|
| Paired t-test | Comparing two methods on same folds |
| Wilcoxon signed-rank | Non-parametric alternative |
| McNemar's test | Comparing classification errors |

### 7.4 Effect Size

- **Cohen's d:** Report for all comparisons
- **Interpretation:** Small (0.2), Medium (0.5), Large (0.8)

---

## 8. Cross-Dataset Generalization

### 8.1 Protocol

1. Train on source dataset
2. Evaluate on target dataset
3. Compute generalization ratio: target_auc / source_auc
4. Report AUC drop: source_auc - target_auc

### 8.2 Reference Results

| Experiment | Source AUC | Target AUC | AUC Drop | Gen. Ratio |
|------------|------------|------------|----------|------------|
| ROCStories → DCwiki | 0.5581 | 0.4933 | 0.0649 | 0.8838 |
| ROCStories → DCchat | 0.5581 | 0.5123 | 0.0458 | 0.9179 |
| DCwiki → ROCStories | 0.9006 | 0.4996 | 0.4010 | 0.5547 |
| DCchat → ROCStories | 0.6662 | 0.4990 | 0.1672 | 0.7490 |

---

## 9. Robustness Testing

### 9.1 Corruption Types

| Corruption | Description |
|------------|-------------|
| Shuffle | Randomly shuffle sentence order |
| Swap Adjacent | Swap adjacent sentences |
| Random Insertion | Insert random sentences |
| Distractor Injection | Insert distractor sentences |
| Contradictory Insertion | Insert contradictory sentences |
| Topic Drift | Gradual topic shift |

### 9.2 Robustness Metrics

- **Degradation:** baseline_score - corrupted_score
- **Robustness score:** 1 - mean_degradation

---

## 10. Checklist for Publication

### 10.1 Required Elements

- [ ] Main results table with all primary metrics
- [ ] Confidence intervals for all metrics
- [ ] Statistical significance tests
- [ ] Ablation study table
- [ ] Cross-dataset generalization results
- [ ] Robustness analysis results
- [ ] Feature importance analysis

### 10.2 Recommended Elements

- [ ] ROC curves
- [ ] Calibration diagrams
- [ ] Feature correlation heatmaps
- [ ] Error analysis
- [ ] Failure case examples

---

## 11. Revision History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-06-15 | Initial protocol |

---

*Protocol defined by Evaluation, Validation and Benchmarking Lead*
