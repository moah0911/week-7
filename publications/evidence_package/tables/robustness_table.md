# Robustness Certification Report

**Generated:** 2026-06-20T16:33:09

**Protocol:** benchmark_protocol_v1.0 (5-fold CV, 95% CI)

This report certifies the robustness of coherence prediction models under four adversarial stress tiers. Lower degradation values indicate stronger robustness; AUC degradation = baseline_auc - corrupted_auc.

## Baseline Metrics

| Classifier | Feature Set | Baseline AUC | Baseline F1 | N Eval |
|------------|-------------|--------------|-------------|--------|
| LogisticRegression | baseline | 0.9940 | 0.9670 | 100 |
| LogisticRegression | baseline+entropy | 1.0000 | 1.0000 | 100 |
| LogisticRegression | baseline+graph_b | 0.9992 | 0.9895 | 100 |
| LogisticRegression | entropy | 1.0000 | 1.0000 | 100 |
| LogisticRegression | entropy+graph_b | 1.0000 | 1.0000 | 100 |
| LogisticRegression | full | 1.0000 | 1.0000 | 100 |
| LogisticRegression | graph_b | 0.9992 | 0.9895 | 100 |
| LogisticRegression | quantum_graph | 0.9948 | 0.9787 | 100 |
| RandomForest | baseline | 1.0000 | 1.0000 | 100 |
| RandomForest | baseline+entropy | 1.0000 | 1.0000 | 100 |
| RandomForest | baseline+graph_b | 1.0000 | 0.9895 | 100 |
| RandomForest | entropy | 1.0000 | 1.0000 | 100 |
| RandomForest | entropy+graph_b | 1.0000 | 1.0000 | 100 |
| RandomForest | full | 1.0000 | 1.0000 | 100 |
| RandomForest | graph_b | 1.0000 | 0.9895 | 100 |
| RandomForest | quantum_graph | 1.0000 | 1.0000 | 100 |

## Tier: adversarial

Strong adversarial corruptions (shuffle, swap, distractor, contradiction)

| Classifier | Feature Set | Method | Intensity | Baseline AUC | Corrupted AUC | AUC Drop | Baseline F1 | Corrupted F1 | F1 Drop |
|------------|-------------|--------|-----------|--------------|---------------|----------|-------------|----------------|---------|
| LogisticRegression | baseline | contradictory_insertion | contradictory_insertion | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9362 | +0.0309 |
| LogisticRegression | baseline | distractor_injection | distractor_injection | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9278 | +0.0392 |
| LogisticRegression | baseline | shuffle | shuffle | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9670 | +0.0000 |
| LogisticRegression | baseline | swap_adjacent | swap_adjacent | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9670 | +0.0000 |
| LogisticRegression | baseline+entropy | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| LogisticRegression | baseline+entropy | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9400 | +0.0600 |
| LogisticRegression | baseline+entropy | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | baseline+entropy | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | baseline+graph_b | contradictory_insertion | contradictory_insertion | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | distractor_injection | distractor_injection | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | shuffle | shuffle | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | swap_adjacent | swap_adjacent | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | entropy | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy | distractor_injection | distractor_injection | 1.0000 | 0.9996 | +0.0004 | 1.0000 | 0.9592 | +0.0408 |
| LogisticRegression | entropy | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | full | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | full | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| LogisticRegression | full | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | full | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | graph_b | contradictory_insertion | contradictory_insertion | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | graph_b | distractor_injection | distractor_injection | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | graph_b | shuffle | shuffle | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | graph_b | swap_adjacent | swap_adjacent | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | quantum_graph | contradictory_insertion | contradictory_insertion | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.9388 | +0.0399 |
| LogisticRegression | quantum_graph | distractor_injection | distractor_injection | 0.9948 | 0.9940 | +0.0008 | 0.9787 | 0.9200 | +0.0587 |
| LogisticRegression | quantum_graph | shuffle | shuffle | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.9787 | +0.0000 |
| LogisticRegression | quantum_graph | swap_adjacent | swap_adjacent | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.9787 | +0.0000 |
| RandomForest | baseline | contradictory_insertion | contradictory_insertion | 1.0000 | 0.9978 | +0.0022 | 1.0000 | 0.9556 | +0.0444 |
| RandomForest | baseline | distractor_injection | distractor_injection | 1.0000 | 0.9847 | +0.0153 | 1.0000 | 0.9556 | +0.0444 |
| RandomForest | baseline | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+entropy | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+entropy | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9792 | +0.0208 |
| RandomForest | baseline+entropy | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+entropy | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+graph_b | contradictory_insertion | contradictory_insertion | 1.0000 | 0.9996 | +0.0004 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | baseline+graph_b | distractor_injection | distractor_injection | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9787 | +0.0108 |
| RandomForest | baseline+graph_b | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | baseline+graph_b | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | entropy | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| RandomForest | entropy+graph_b | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | contradictory_insertion | contradictory_insertion | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| RandomForest | full | distractor_injection | distractor_injection | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | graph_b | contradictory_insertion | contradictory_insertion | 1.0000 | 0.9996 | +0.0004 | 0.9895 | 0.9787 | +0.0108 |
| RandomForest | graph_b | distractor_injection | distractor_injection | 1.0000 | 0.9996 | +0.0004 | 0.9895 | 0.9892 | +0.0002 |
| RandomForest | graph_b | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | graph_b | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | quantum_graph | contradictory_insertion | contradictory_insertion | 1.0000 | 0.9946 | +0.0054 | 1.0000 | 0.9787 | +0.0213 |
| RandomForest | quantum_graph | distractor_injection | distractor_injection | 1.0000 | 0.9896 | +0.0104 | 1.0000 | 0.9684 | +0.0316 |
| RandomForest | quantum_graph | shuffle | shuffle | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | quantum_graph | swap_adjacent | swap_adjacent | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |

### Tier Summary (mean AUC degradation)

| Classifier | Feature Set | Mean AUC Drop | Worst AUC Drop |
|------------|-------------|---------------|----------------|
| LogisticRegression | baseline | +0.0000 | +0.0000 |
| LogisticRegression | baseline+entropy | +0.0000 | +0.0000 |
| LogisticRegression | baseline+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | entropy | +0.0001 | +0.0004 |
| LogisticRegression | entropy+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | full | +0.0000 | +0.0000 |
| LogisticRegression | graph_b | +0.0000 | +0.0000 |
| LogisticRegression | quantum_graph | +0.0002 | +0.0008 |
| RandomForest | baseline | +0.0044 | +0.0153 |
| RandomForest | baseline+entropy | +0.0000 | +0.0000 |
| RandomForest | baseline+graph_b | +0.0003 | +0.0008 |
| RandomForest | entropy | +0.0000 | +0.0000 |
| RandomForest | entropy+graph_b | +0.0000 | +0.0000 |
| RandomForest | full | +0.0000 | +0.0000 |
| RandomForest | graph_b | +0.0002 | +0.0004 |
| RandomForest | quantum_graph | +0.0040 | +0.0104 |

## Tier: subtle_topic_drift

Graded topic drift at increasing intensity (1, 2, 3, 4 sentences)

| Classifier | Feature Set | Method | Intensity | Baseline AUC | Corrupted AUC | AUC Drop | Baseline F1 | Corrupted F1 | F1 Drop |
|------------|-------------|--------|-----------|--------------|---------------|----------|-------------|----------------|---------|
| LogisticRegression | baseline | subtle_topic_drift | subtle_topic_drift@1 | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9307 | +0.0363 |
| LogisticRegression | baseline | subtle_topic_drift | subtle_topic_drift@2 | 0.9940 | 0.9936 | +0.0004 | 0.9670 | 0.8174 | +0.1496 |
| LogisticRegression | baseline | subtle_topic_drift | subtle_topic_drift@3 | 0.9940 | 0.9960 | -0.0020 | 0.9670 | 0.7287 | +0.2384 |
| LogisticRegression | baseline | subtle_topic_drift | subtle_topic_drift@4 | 0.9940 | 0.9932 | +0.0008 | 0.9670 | 0.6714 | +0.2956 |
| LogisticRegression | baseline+entropy | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8952 | +0.1048 |
| LogisticRegression | baseline+entropy | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7402 | +0.2598 |
| LogisticRegression | baseline+entropy | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6812 | +0.3188 |
| LogisticRegression | baseline+entropy | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6620 | +0.3380 |
| LogisticRegression | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@1 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@2 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@3 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@4 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | entropy | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 0.9984 | +0.0016 | 1.0000 | 0.8704 | +0.1296 |
| LogisticRegression | entropy | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 0.9996 | +0.0004 | 1.0000 | 0.7402 | +0.2598 |
| LogisticRegression | entropy | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6763 | +0.3237 |
| LogisticRegression | entropy | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6763 | +0.3237 |
| LogisticRegression | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9691 | +0.0309 |
| LogisticRegression | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9495 | +0.0505 |
| LogisticRegression | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9307 | +0.0693 |
| LogisticRegression | full | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| LogisticRegression | full | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9307 | +0.0693 |
| LogisticRegression | full | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8704 | +0.1296 |
| LogisticRegression | full | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7705 | +0.2295 |
| LogisticRegression | graph_b | subtle_topic_drift | subtle_topic_drift@1 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9787 | +0.0108 |
| LogisticRegression | graph_b | subtle_topic_drift | subtle_topic_drift@2 | 0.9992 | 0.9996 | -0.0004 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | graph_b | subtle_topic_drift | subtle_topic_drift@3 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | graph_b | subtle_topic_drift | subtle_topic_drift@4 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | quantum_graph | subtle_topic_drift | subtle_topic_drift@1 | 0.9948 | 0.9940 | +0.0008 | 0.9787 | 0.7899 | +0.1888 |
| LogisticRegression | quantum_graph | subtle_topic_drift | subtle_topic_drift@2 | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.6483 | +0.3304 |
| LogisticRegression | quantum_graph | subtle_topic_drift | subtle_topic_drift@3 | 0.9948 | 0.9928 | +0.0020 | 0.9787 | 0.6395 | +0.3393 |
| LogisticRegression | quantum_graph | subtle_topic_drift | subtle_topic_drift@4 | 0.9948 | 0.9900 | +0.0048 | 0.9787 | 0.6395 | +0.3393 |
| RandomForest | baseline | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 0.9711 | +0.0289 | 1.0000 | 0.9263 | +0.0737 |
| RandomForest | baseline | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 0.9880 | +0.0120 | 1.0000 | 0.9307 | +0.0693 |
| RandomForest | baseline | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 0.9591 | +0.0409 | 1.0000 | 0.8624 | +0.1376 |
| RandomForest | baseline | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 0.9245 | +0.0755 | 1.0000 | 0.7966 | +0.2034 |
| RandomForest | baseline+entropy | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9792 | +0.0208 |
| RandomForest | baseline+entropy | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8704 | +0.1296 |
| RandomForest | baseline+entropy | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7705 | +0.2295 |
| RandomForest | baseline+entropy | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7231 | +0.2769 |
| RandomForest | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9783 | +0.0112 |
| RandomForest | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9783 | +0.0112 |
| RandomForest | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9677 | +0.0217 |
| RandomForest | baseline+graph_b | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 0.9982 | +0.0018 | 0.9895 | 0.9677 | +0.0217 |
| RandomForest | entropy | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9792 | +0.0208 |
| RandomForest | entropy | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 0.9982 | +0.0018 | 1.0000 | 0.9307 | +0.0693 |
| RandomForest | entropy | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 0.9976 | +0.0024 | 1.0000 | 0.8952 | +0.1048 |
| RandomForest | entropy | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 0.9928 | +0.0072 | 1.0000 | 0.8785 | +0.1215 |
| RandomForest | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9438 | +0.0562 |
| RandomForest | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8941 | +0.1059 |
| RandomForest | entropy+graph_b | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8537 | +0.1463 |
| RandomForest | full | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | graph_b | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 0.9996 | +0.0004 | 0.9895 | 0.9556 | +0.0339 |
| RandomForest | graph_b | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9195 | +0.0699 |
| RandomForest | graph_b | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 0.9978 | +0.0022 | 0.9895 | 0.8537 | +0.1358 |
| RandomForest | graph_b | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 0.9976 | +0.0024 | 0.9895 | 0.8101 | +0.1793 |
| RandomForest | quantum_graph | subtle_topic_drift | subtle_topic_drift@1 | 1.0000 | 0.9801 | +0.0199 | 1.0000 | 0.9677 | +0.0323 |
| RandomForest | quantum_graph | subtle_topic_drift | subtle_topic_drift@2 | 1.0000 | 0.9404 | +0.0596 | 1.0000 | 0.8889 | +0.1111 |
| RandomForest | quantum_graph | subtle_topic_drift | subtle_topic_drift@3 | 1.0000 | 0.9344 | +0.0656 | 1.0000 | 0.8738 | +0.1262 |
| RandomForest | quantum_graph | subtle_topic_drift | subtle_topic_drift@4 | 1.0000 | 0.9151 | +0.0849 | 1.0000 | 0.8598 | +0.1402 |

### Tier Summary (mean AUC degradation)

| Classifier | Feature Set | Mean AUC Drop | Worst AUC Drop |
|------------|-------------|---------------|----------------|
| LogisticRegression | baseline | -0.0002 | +0.0008 |
| LogisticRegression | baseline+entropy | +0.0000 | +0.0000 |
| LogisticRegression | baseline+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | entropy | +0.0005 | +0.0016 |
| LogisticRegression | entropy+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | full | +0.0000 | +0.0000 |
| LogisticRegression | graph_b | -0.0001 | +0.0000 |
| LogisticRegression | quantum_graph | +0.0019 | +0.0048 |
| RandomForest | baseline | +0.0393 | +0.0755 |
| RandomForest | baseline+entropy | +0.0000 | +0.0000 |
| RandomForest | baseline+graph_b | +0.0011 | +0.0018 |
| RandomForest | entropy | +0.0029 | +0.0072 |
| RandomForest | entropy+graph_b | +0.0000 | +0.0000 |
| RandomForest | full | +0.0000 | +0.0000 |
| RandomForest | graph_b | +0.0013 | +0.0024 |
| RandomForest | quantum_graph | +0.0575 | +0.0849 |

## Tier: long_range_disruption

Fractional long-range perturbations (5%, 25%, 50%, 75%)

| Classifier | Feature Set | Method | Intensity | Baseline AUC | Corrupted AUC | AUC Drop | Baseline F1 | Corrupted F1 | F1 Drop |
|------------|-------------|--------|-----------|--------------|---------------|----------|-------------|----------------|---------|
| LogisticRegression | baseline | long_range_disruption | long_range_disruption@0.05 | 0.9940 | 0.9960 | -0.0020 | 0.9670 | 0.9216 | +0.0455 |
| LogisticRegression | baseline | long_range_disruption | long_range_disruption@0.25 | 0.9940 | 0.9924 | +0.0016 | 0.9670 | 0.8319 | +0.1352 |
| LogisticRegression | baseline | long_range_disruption | long_range_disruption@0.5 | 0.9940 | 0.9936 | +0.0004 | 0.9670 | 0.7231 | +0.2440 |
| LogisticRegression | baseline | long_range_disruption | long_range_disruption@0.75 | 0.9940 | 0.9948 | -0.0008 | 0.9670 | 0.6812 | +0.2859 |
| LogisticRegression | baseline+entropy | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8868 | +0.1132 |
| LogisticRegression | baseline+entropy | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7520 | +0.2480 |
| LogisticRegression | baseline+entropy | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9992 | +0.0008 | 1.0000 | 0.6763 | +0.3237 |
| LogisticRegression | baseline+entropy | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6620 | +0.3380 |
| LogisticRegression | baseline+graph_b | long_range_disruption | long_range_disruption@0.05 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | long_range_disruption | long_range_disruption@0.25 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | long_range_disruption | long_range_disruption@0.5 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | long_range_disruption | long_range_disruption@0.75 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | entropy | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 0.9988 | +0.0012 | 1.0000 | 0.8952 | +0.1048 |
| LogisticRegression | entropy | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 0.9988 | +0.0012 | 1.0000 | 0.7344 | +0.2656 |
| LogisticRegression | entropy | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6861 | +0.3139 |
| LogisticRegression | entropy | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.6714 | +0.3286 |
| LogisticRegression | entropy+graph_b | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9691 | +0.0309 |
| LogisticRegression | entropy+graph_b | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9495 | +0.0505 |
| LogisticRegression | entropy+graph_b | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9400 | +0.0600 |
| LogisticRegression | entropy+graph_b | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9400 | +0.0600 |
| LogisticRegression | full | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9691 | +0.0309 |
| LogisticRegression | full | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9307 | +0.0693 |
| LogisticRegression | full | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8785 | +0.1215 |
| LogisticRegression | full | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7705 | +0.2295 |
| LogisticRegression | graph_b | long_range_disruption | long_range_disruption@0.05 | 0.9992 | 1.0000 | -0.0008 | 0.9895 | 0.9892 | +0.0002 |
| LogisticRegression | graph_b | long_range_disruption | long_range_disruption@0.25 | 0.9992 | 0.9996 | -0.0004 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | graph_b | long_range_disruption | long_range_disruption@0.5 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | graph_b | long_range_disruption | long_range_disruption@0.75 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9783 | +0.0112 |
| LogisticRegression | quantum_graph | long_range_disruption | long_range_disruption@0.05 | 0.9948 | 0.9908 | +0.0040 | 0.9787 | 0.7833 | +0.1954 |
| LogisticRegression | quantum_graph | long_range_disruption | long_range_disruption@0.25 | 0.9948 | 0.9928 | +0.0020 | 0.9787 | 0.6395 | +0.3393 |
| LogisticRegression | quantum_graph | long_range_disruption | long_range_disruption@0.5 | 0.9948 | 0.9936 | +0.0012 | 0.9787 | 0.6395 | +0.3393 |
| LogisticRegression | quantum_graph | long_range_disruption | long_range_disruption@0.75 | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.6395 | +0.3393 |
| RandomForest | baseline | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 0.9920 | +0.0080 | 1.0000 | 0.9574 | +0.0426 |
| RandomForest | baseline | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 0.9763 | +0.0237 | 1.0000 | 0.9307 | +0.0693 |
| RandomForest | baseline | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9717 | +0.0283 | 1.0000 | 0.8704 | +0.1296 |
| RandomForest | baseline | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 0.9552 | +0.0448 | 1.0000 | 0.7899 | +0.2101 |
| RandomForest | baseline+entropy | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9691 | +0.0309 |
| RandomForest | baseline+entropy | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8545 | +0.1455 |
| RandomForest | baseline+entropy | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7402 | +0.2598 |
| RandomForest | baseline+entropy | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.7231 | +0.2769 |
| RandomForest | baseline+graph_b | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 0.9996 | +0.0004 | 0.9895 | 0.9892 | +0.0002 |
| RandomForest | baseline+graph_b | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9677 | +0.0217 |
| RandomForest | baseline+graph_b | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.9677 | +0.0217 |
| RandomForest | baseline+graph_b | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 0.9980 | +0.0020 | 0.9895 | 0.9677 | +0.0217 |
| RandomForest | entropy | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9592 | +0.0408 |
| RandomForest | entropy | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 0.9992 | +0.0008 | 1.0000 | 0.9307 | +0.0693 |
| RandomForest | entropy | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9952 | +0.0048 | 1.0000 | 0.8952 | +0.1048 |
| RandomForest | entropy | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 0.9940 | +0.0060 | 1.0000 | 0.8868 | +0.1132 |
| RandomForest | entropy+graph_b | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9783 | +0.0217 |
| RandomForest | entropy+graph_b | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9318 | +0.0682 |
| RandomForest | entropy+graph_b | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9318 | +0.0682 |
| RandomForest | entropy+graph_b | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.8675 | +0.1325 |
| RandomForest | full | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | graph_b | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9670 | +0.0224 |
| RandomForest | graph_b | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9070 | +0.0825 |
| RandomForest | graph_b | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9992 | +0.0008 | 0.9895 | 0.8810 | +0.1085 |
| RandomForest | graph_b | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 0.9976 | +0.0024 | 0.9895 | 0.7949 | +0.1946 |
| RandomForest | quantum_graph | long_range_disruption | long_range_disruption@0.05 | 1.0000 | 0.9787 | +0.0213 | 1.0000 | 0.9263 | +0.0737 |
| RandomForest | quantum_graph | long_range_disruption | long_range_disruption@0.25 | 1.0000 | 0.9556 | +0.0444 | 1.0000 | 0.9167 | +0.0833 |
| RandomForest | quantum_graph | long_range_disruption | long_range_disruption@0.5 | 1.0000 | 0.9336 | +0.0664 | 1.0000 | 0.8846 | +0.1154 |
| RandomForest | quantum_graph | long_range_disruption | long_range_disruption@0.75 | 1.0000 | 0.8870 | +0.1130 | 1.0000 | 0.8598 | +0.1402 |

### Tier Summary (mean AUC degradation)

| Classifier | Feature Set | Mean AUC Drop | Worst AUC Drop |
|------------|-------------|---------------|----------------|
| LogisticRegression | baseline | -0.0002 | +0.0016 |
| LogisticRegression | baseline+entropy | +0.0002 | +0.0008 |
| LogisticRegression | baseline+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | entropy | +0.0006 | +0.0012 |
| LogisticRegression | entropy+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | full | +0.0000 | +0.0000 |
| LogisticRegression | graph_b | -0.0003 | +0.0000 |
| LogisticRegression | quantum_graph | +0.0018 | +0.0040 |
| RandomForest | baseline | +0.0262 | +0.0448 |
| RandomForest | baseline+entropy | +0.0000 | +0.0000 |
| RandomForest | baseline+graph_b | +0.0010 | +0.0020 |
| RandomForest | entropy | +0.0029 | +0.0060 |
| RandomForest | entropy+graph_b | +0.0000 | +0.0000 |
| RandomForest | full | +0.0000 | +0.0000 |
| RandomForest | graph_b | +0.0008 | +0.0024 |
| RandomForest | quantum_graph | +0.0613 | +0.1130 |

## Tier: discourse_disruption

Discourse marker injection + paraphrase-style perturbation

| Classifier | Feature Set | Method | Intensity | Baseline AUC | Corrupted AUC | AUC Drop | Baseline F1 | Corrupted F1 | F1 Drop |
|------------|-------------|--------|-----------|--------------|---------------|----------|-------------|----------------|---------|
| LogisticRegression | baseline | discourse_disruption | discourse_disruption | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9495 | +0.0175 |
| LogisticRegression | baseline | paraphrase_perturbation | paraphrase_perturbation@1 | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9670 | +0.0000 |
| LogisticRegression | baseline | paraphrase_perturbation | paraphrase_perturbation@2 | 0.9940 | 0.9940 | +0.0000 | 0.9670 | 0.9670 | +0.0000 |
| LogisticRegression | baseline+entropy | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9307 | +0.0693 |
| LogisticRegression | baseline+entropy | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | baseline+entropy | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | baseline+graph_b | discourse_disruption | discourse_disruption | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | baseline+graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | entropy | discourse_disruption | discourse_disruption | 1.0000 | 0.9992 | +0.0008 | 1.0000 | 0.9038 | +0.0962 |
| LogisticRegression | entropy | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | entropy+graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | full | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| LogisticRegression | full | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | full | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| LogisticRegression | graph_b | discourse_disruption | discourse_disruption | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 0.9992 | 0.9992 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| LogisticRegression | quantum_graph | discourse_disruption | discourse_disruption | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.8704 | +0.1084 |
| LogisticRegression | quantum_graph | paraphrase_perturbation | paraphrase_perturbation@1 | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.9787 | +0.0000 |
| LogisticRegression | quantum_graph | paraphrase_perturbation | paraphrase_perturbation@2 | 0.9948 | 0.9948 | +0.0000 | 0.9787 | 0.9787 | +0.0000 |
| RandomForest | baseline | discourse_disruption | discourse_disruption | 1.0000 | 0.9665 | +0.0335 | 1.0000 | 0.9462 | +0.0538 |
| RandomForest | baseline | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+entropy | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 0.9895 | +0.0105 |
| RandomForest | baseline+entropy | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+entropy | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | baseline+graph_b | discourse_disruption | discourse_disruption | 1.0000 | 0.9998 | +0.0002 | 0.9895 | 0.9892 | +0.0002 |
| RandomForest | baseline+graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | baseline+graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | entropy | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | entropy+graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | full | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | graph_b | discourse_disruption | discourse_disruption | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9892 | +0.0002 |
| RandomForest | graph_b | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | graph_b | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 0.9895 | 0.9895 | +0.0000 |
| RandomForest | quantum_graph | discourse_disruption | discourse_disruption | 1.0000 | 0.9853 | +0.0147 | 1.0000 | 0.9787 | +0.0213 |
| RandomForest | quantum_graph | paraphrase_perturbation | paraphrase_perturbation@1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |
| RandomForest | quantum_graph | paraphrase_perturbation | paraphrase_perturbation@2 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 |

### Tier Summary (mean AUC degradation)

| Classifier | Feature Set | Mean AUC Drop | Worst AUC Drop |
|------------|-------------|---------------|----------------|
| LogisticRegression | baseline | +0.0000 | +0.0000 |
| LogisticRegression | baseline+entropy | +0.0000 | +0.0000 |
| LogisticRegression | baseline+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | entropy | +0.0003 | +0.0008 |
| LogisticRegression | entropy+graph_b | +0.0000 | +0.0000 |
| LogisticRegression | full | +0.0000 | +0.0000 |
| LogisticRegression | graph_b | +0.0000 | +0.0000 |
| LogisticRegression | quantum_graph | +0.0000 | +0.0000 |
| RandomForest | baseline | +0.0112 | +0.0335 |
| RandomForest | baseline+entropy | +0.0000 | +0.0000 |
| RandomForest | baseline+graph_b | +0.0001 | +0.0002 |
| RandomForest | entropy | +0.0000 | +0.0000 |
| RandomForest | entropy+graph_b | +0.0000 | +0.0000 |
| RandomForest | full | +0.0000 | +0.0000 |
| RandomForest | graph_b | +0.0000 | +0.0000 |
| RandomForest | quantum_graph | +0.0049 | +0.0147 |

## Overall Robustness Score

Robustness score = 1 - mean(AUC degradation across all tiers and methods).

- Mean degradation across all tiers: +0.0037
- Worst-case degradation observed: +0.1130
- Best-case degradation observed: -0.0020
- Robustness score: 0.9963

## Caveats and Limitations

1. **Perfect-AUC ceiling:** Several baseline systems already achieve AUC=1.0000 on clean data (see Day 36 compliance report), leaving no room for degradation to express robustness differences. Future work should run robustness on harder or noisier benchmarks.
2. **Feature-space perturbation:** We use a deterministic delta heuristic rather than re-running the full feature pipeline on corrupted text, for speed. This may understate certain corruption effects.
3. **Single held-out fold:** Certification uses a single stratified evaluation split per classifier/feature-set. Confidence intervals would require repeated random seeds.
