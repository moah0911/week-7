# Failure Case Analysis Report

**Datasets:** ROCStories, DCwiki, DCchat
**Samples per Dataset:** 500

---

## Executive Summary

This report presents a comprehensive failure case analysis for coherence prediction models.
The analysis identifies prediction failures, corruption-sensitive cases, and graph-based failure patterns.

---

## 1. Hardest Examples

### 1.1 Prediction Difficulty Distribution

| Dataset | Mean Difficulty | Hardest % | Easiest % |
|---------|-----------------|-----------|-----------|
| rocstories | 0.0405 | 95.0% | 0.0% |
| DCwiki | 0.3160 | 14.0% | 41.0% |
| DCchat | 0.1197 | 48.4% | 0.4% |

### 1.2 Difficulty Groups

**rocstories:**
- hardest: 475 examples, accuracy=0.5284
- hard: 25 examples, accuracy=0.7600

**DCwiki:**
- hardest: 70 examples, accuracy=0.5286
- hard: 62 examples, accuracy=0.5161
- medium: 67 examples, accuracy=0.5821
- easy: 96 examples, accuracy=0.4896
- easiest: 205 examples, accuracy=0.5024

**DCchat:**
- hardest: 242 examples, accuracy=0.4504
- hard: 169 examples, accuracy=0.5207
- medium: 74 examples, accuracy=0.4595
- easy: 13 examples, accuracy=0.3077
- easiest: 2 examples, accuracy=0.5000

---

## 2. Worst Predictions

### 2.1 High Confidence Wrong Predictions

| Dataset | Count | Percentage |
|---------|-------|------------|
| rocstories | 0 | 0.00% |
| DCwiki | 179 | 35.80% |
| DCchat | 50 | 10.00% |

### 2.2 Failure Statistics

| Dataset | Accuracy | Error Rate | High Conf. Wrong |
|---------|----------|------------|------------------|
| rocstories | 0.5400 | 0.4600 | 0.0000 |
| DCwiki | 0.5160 | 0.4840 | 0.3580 |
| DCchat | 0.4720 | 0.5280 | 0.1000 |

### 2.3 Consistent Failures

- **Total Examples:** 500
- **Consistent Failures (all wrong):** 54 (10.80%)
- **High Failure Rate (>50% wrong):** 238

**Failure Distribution:**
- full_failure: 54
- most_failure: 238
- some_failure: 206
- no_failure: 56

---

## 3. Corruption-Sensitive Cases

### 3.1 Accuracy Drop by Corruption Type

| Corruption Type | ROCStories | DCwiki | DCchat | Mean |
|-----------------|------------|--------|--------|------|
| Random Insertion | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Shuffle | 0.0120 | 0.0760 | 0.0140 | 0.0340 |
| Swap Adjacent | 0.0140 | 0.0300 | 0.0080 | 0.0173 |

### 3.2 Overall Sensitivity

- **Most Sensitive Corruption:** shuffle
- **Least Sensitive Corruption:** random_insertion
- **Mean Accuracy Drop:** 0.0171

### 3.3 Most Corruption-Sensitive Examples

| Dataset | Corruption Type | Example Index | Accuracy Drop |
|---------|-----------------|---------------|---------------|
| rocstories | shuffle | 20 | 1.0000 |
| rocstories | shuffle | 473 | 1.0000 |
| rocstories | shuffle | 476 | 1.0000 |
| rocstories | shuffle | 478 | 1.0000 |
| rocstories | shuffle | 42 | 1.0000 |
| rocstories | swap_adjacent | 171 | 1.0000 |
| rocstories | swap_adjacent | 337 | 1.0000 |
| rocstories | swap_adjacent | 167 | 1.0000 |
| rocstories | swap_adjacent | 157 | 1.0000 |
| rocstories | swap_adjacent | 355 | 1.0000 |
| DCwiki | shuffle | 49 | 1.0000 |
| DCwiki | shuffle | 51 | 1.0000 |
| DCwiki | shuffle | 476 | 1.0000 |
| DCwiki | shuffle | 478 | 1.0000 |
| DCwiki | shuffle | 54 | 1.0000 |
| DCwiki | swap_adjacent | 14 | 1.0000 |
| DCwiki | swap_adjacent | 0 | 1.0000 |
| DCwiki | swap_adjacent | 283 | 1.0000 |
| DCwiki | swap_adjacent | 49 | 1.0000 |
| DCwiki | swap_adjacent | 54 | 1.0000 |
| DCchat | shuffle | 496 | 1.0000 |
| DCchat | shuffle | 495 | 1.0000 |
| DCchat | shuffle | 499 | 1.0000 |
| DCchat | shuffle | 494 | 1.0000 |
| DCchat | shuffle | 490 | 1.0000 |
| DCchat | swap_adjacent | 30 | 1.0000 |
| DCchat | swap_adjacent | 15 | 1.0000 |
| DCchat | swap_adjacent | 64 | 1.0000 |
| DCchat | swap_adjacent | 91 | 1.0000 |
| DCchat | swap_adjacent | 82 | 1.0000 |

---

## 4. Graph Failure Cases

### 4.1 Graph Feature Comparison

| Feature | Correct (mean) | Incorrect (mean) | Difference | Correlation |
|---------|----------------|------------------|------------|-------------|
| graph_coherence_score | 0.6213 | 0.6117 | -0.0096 | 0.0000 |
| spectral_entropy | 1.0493 | 1.0293 | -0.0200 | 0.0000 |
| fiedler_value | 0.8669 | 0.8679 | 0.0010 | 0.0000 |
| contradiction_score | 2.5785 | 2.6374 | 0.0589 | 0.0000 |
| topic_velocity | 0.4910 | 0.4951 | 0.0041 | 0.0000 |
| graph_density | 0.3998 | 0.3867 | -0.0131 | 0.0000 |
| pagerank_max | 0.3036 | 0.3004 | -0.0032 | 0.0000 |
| communities | 2.6839 | 2.7432 | 0.0594 | 0.0000 |
| avg_shortest_path | 1.1392 | 1.1224 | -0.0168 | 0.0000 |
| modularity | 0.0631 | 0.0631 | 0.0000 | 0.0000 |
| fragmentation | 1.3744 | 1.4369 | 0.0625 | 0.0000 |

### 4.2 Graph-Based Failure Patterns

**High Fragmentation Failures (fragmentation > 2):** 7 examples
- Index 0: fragmentation=4.0, true=0, predicted=1
- Index 9: fragmentation=4.0, true=0, predicted=1
- Index 12: fragmentation=3.0, true=0, predicted=1
- Index 16: fragmentation=4.0, true=1, predicted=0
- Index 40: fragmentation=4.0, true=1, predicted=0
**Low Coherence Score Failures (score < 0.4):** 8 examples
- Index 0: coherence=0.2400, true=0, predicted=1
- Index 9: coherence=0.3300, true=0, predicted=1
- Index 16: coherence=0.2400, true=1, predicted=0
- Index 25: coherence=0.3831, true=1, predicted=0
- Index 40: coherence=0.3300, true=1, predicted=0

### 4.3 Graph Analysis Summary

- **Total Graph Examples:** 1000
- **Matched Correct Predictions:** 446
- **Matched Incorrect Predictions:** 444

---

## 5. Key Findings

### 5.1 Model Limitations

1. **Worst Performing Dataset:** DCchat (accuracy=0.4720)
2. **Highest High-Confidence Errors:** DCwiki (35.80%)
3. **Consistent Failures:** 10.80% of examples fail across all feature sets

### 5.2 Feature Importance for Failures

**rocstories:**
- centroid_coherence: 0.1094
- sbert_cosine: 0.0959
- topic_progression: 0.0726
**DCwiki:**
- all_pairs_similarity: 0.2548
- sbert_cosine: 0.2528
- global_coherence: 0.2428
**DCchat:**
- topic_progression: 0.2920
- all_pairs_similarity: 0.2879
- global_coherence: 0.2696

### 5.3 Recommendations

1. Focus on improving predictions for the hardest examples
2. Address corruption sensitivity, especially for shuffle and topic drift
3. Leverage graph features (fragmentation, coherence score) for failure detection
4. Investigate consistent failures across all feature sets

---

*Report generated by FailureCasePipeline*