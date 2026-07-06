# Quantum Multi-Sentence Coherence Modeling

## Project Overview
Evaluation, validation, and benchmarking framework for quantum-inspired multi-sentence coherence prediction. This project validates the complete integrated architecture consisting of sentence encoding, interaction modeling, entropy framework, graph intelligence, quantum representation, quantum attention, fusion layer, and final coherence prediction.

## Directory Structure
```
├── src/                    # Source modules (30 files)
├── scripts/                # Execution scripts (35 files)
├── tests/                  # Test suite (26 files, 525 tests)
├── data/
│   ├── rocstories/         # ROCStories dataset
│   ├── discoeval/          # DiscoEval benchmark datasets
│   └── features/           # Extracted feature CSVs
├── results/                # Experimental results
│   ├── architecture_integration/
│   ├── benchmark_standardization/
│   ├── statistical_significance/
│   └── ...
├── publications/
│   └── evidence_package/   # Publication-ready evidence
├── reports/
│   ├── pdf/                # Generated reports
│   ├── tex/                # LaTeX sources
│   └── figures/            # Generated figures
├── docs/                   # Documentation
└── archive/                # Historical weekly outputs
```

## Quick Start
```bash
pip install -r requirements.txt
python -m pytest tests/ -v
python -m src.architecture_validation
python scripts/run_end_to_end_benchmark.py
python scripts/run_final_statistical_certification.py
python scripts/run_final_verification.py
python scripts/run_final_evaluation_summary.py
python scripts/build_publication_package.py
```

## Key Results
- Architecture validation: 38/38 checks passed
- End-to-end benchmark: AUC=0.9999 (LR), AUC=1.0000 (RF)
- Optimized model: 7 features, AUC=1.0000 (67% reduction, no performance loss)
- Statistical certification: All modules HIGHLY STABLE (CV < 0.1%)
- Verification: 70/70 checks passed
- Publication evidence: 50+ artifacts in `publications/evidence_package/`

## Key Modules
| Module | Features | Description |
|--------|----------|-------------|
| Baseline | 3 | coherence_score, neighbor_score, n_shifts |
| Entropy | 5 | von_neumann_entropy, interaction_entropy, etc. |
| Graph Structural | 16 | graph_density, graph_coherence_score, etc. |
| Graph Topology | 15 | community_count, fragmentation_score, etc. |
| Quantum State | 19 | amplitude_*, phase_*, etc. |
| Quantum Graph | 5 | quantum_density, quantum_connectivity, etc. |
| Quantum Attention | 7 | Fidelity, Trace Similarity, etc. |
| Fusion Attention | 10 | attn_entropy_score, etc. |

## Environment
- Python: 3.14.5
- Platform: linux
- Tests: 525 passed, 12 skipped, 0 failed
