# Jayasri Package — Quantum Multi-Sentence Coherence Modeling

**Prepared by:** Gowtham (Evaluation Lead)
**Date:** July 2, 2026
**Purpose:** Provide quantum features and evaluation outputs for graph integration

---

## Contents

### 1. Bhaskar's Quantum Features (`bhaskar_quantum_features/`)

#### Quantum State (`quantum_state/`)
- `quantum_states.pkl` — 1000 story quantum state objects (pickle dict keyed by story_id)
- `quantum_graph_features.csv` — 1000 rows, 6 cols: quantum_density, quantum_connectivity, quantum_entropy, quantum_centrality, quantum_spectral_gap

#### Quantum Attention (`quantum_attention/`)
- `attention_features.csv` — 1000 rows, 4 cols: Quantum Attention Weights, State-Aware Attention, Coherence Attention Maps
- `fusion_attention_features.csv` — 1000 rows, 17 cols: group attention fusion output (attn_entropy_score, attn_quantum_graph_score, etc.)
- `attention_analysis.csv` — summary statistics (mean/std/min/max per attention feature)

#### Quantum Similarity (`quantum_similarity/`)
- `quantum_similarity_features.csv` — 1000 rows, 6 cols: Fidelity, Trace Similarity, Quantum Overlap, State Correlation

#### Quantum Propagation (`quantum_propagation/`)
- `propagation_features.csv` — 1000 rows, 4 cols: State Diffusion, Coherence Flow, Information Transport
- `propagation_analysis.csv` — summary statistics (mean/std/min/max per propagation feature)

#### Quantum Representation (`quantum_representation/`)
- `quantum_representation_features.csv` — 1000 rows, 12 cols: combined similarity + attention + propagation
- `unified_quantum_features.csv` — 1000 rows, 46 cols: comprehensive unified quantum feature set (entropy + graph + quantum + similarity + attention + propagation)

---

### 2. Gowtham's Evaluation Outputs (`gowtham_evaluation/`)

#### Benchmark Reports (`benchmark_reports/`)
- `final_benchmark_results.json` — Day 51 end-to-end benchmark (8 modules x 2 classifiers)
- `final_benchmark_results.csv` — benchmark results in CSV format
- `final_benchmark_report.md` — human-readable benchmark summary
- `external_benchmark_results.json` — external benchmark evaluation (6 datasets)
- `day50_architecture_validation.json` — Day 50 architecture validation (33/33 checks)
- `day50_architecture_validation_report.md` — architecture validation report
- `day51_optimization_report.json` — architecture optimization (21→7 features, 67% reduction)

#### Graph Evaluation (`graph_evaluation/`)
- `benchmark_results.json` — graph feature benchmark (31 features)
- `benchmark_summary.txt` — human-readable summary
- `feature_rankings.json` — AUC/Spearman rankings for all graph features
- `correlation_matrix.csv` — 31x31 feature correlation matrix
- `quantum_graph_results.json` — quantum graph ablation study
- `ablation_results.csv` — 8 quantum graph experiments

#### Feature Contributions (`feature_contributions/`)
- `final_feature_importance.csv` — 44 features, SHAP-based importance scores
- `day52_explainability_results.csv` — 1000 rows, 23 cols: per-story feature attributions
- `final_statistics.csv` — 44 features, descriptive statistics (mean/std/min/max/quantiles)
- `prediction_summary.json` — 1000 stories with per-story module signals

#### Publication Validation (`publication_validation/`)
- `tables/` — publication-ready tables (ablation, model comparison, architecture validation, statistical certification, final benchmark)
- `docs/` — benchmark protocol v2.1, reviewer objections report, explainability report (PDF)
- `results/` — publication summary JSON, unified coherence features (115 cols), verification report

---

## Key Integration Points

1. **Story IDs** — All CSVs use `story_id` column for joining. Format: `coherent_XXXX` or `incoh_XXXX`
2. **Labels** — `label` column: 1 = coherent, 0 = incoherent
3. **Unified features** — `unified_quantum_features.csv` (46 cols) and `unified_coherence_features.csv` (115 cols) are the canonical feature sets
4. **Graph features** — Your graph topology features should align with the 1000-story set (story_id matching)

---

## File Counts

| Category | Files | Total Size |
|----------|-------|------------|
| Bhaskar quantum features | 9 | ~2.8 MB |
| Gowtham evaluation outputs | 20 | ~3.2 MB |
| **Total** | **29** | **~6 MB** |
