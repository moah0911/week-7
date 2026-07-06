# End-to-End Benchmark Certification Report — Day 51

**Generated:** 2026-07-02T22:38:29.317689
**Samples:** 1000
**Total features:** 115

---

## Summary Table (LR, sorted by AUC)

| Module | Features | AUC | F1 | Accuracy | Brier | Runtime |
|--------|----------|-----|-----|----------|-------|---------|
| Entropy (5) | 5 | 1.0000 | 0.9960 | 0.9960 | 0.0067 | 0.242s |
| Full Integrated (113) | 115 | 0.9999 | 0.9990 | 0.9990 | 0.0011 | 0.147s |
| Baseline (3) | 3 | 0.9932 | 0.9452 | 0.9460 | 0.0359 | 0.161s |
| Fusion Attention (10) | 10 | 0.9925 | 0.9647 | 0.9650 | 0.0302 | 0.130s |
| Graph (16) | 16 | 0.9894 | 0.9589 | 0.9580 | 0.0367 | 0.149s |
| Graph Topology (15) | 14 | 0.9869 | 0.9589 | 0.9580 | 0.0385 | 0.093s |
| Quantum Graph (5) | 5 | 0.9856 | 0.9551 | 0.9550 | 0.0432 | 0.138s |
| Quantum State (19) | 19 | 0.9852 | 0.9261 | 0.9270 | 0.0460 | 0.177s |
| Quantum Attention (7) | 7 | 0.9600 | 0.9032 | 0.9050 | 0.0783 | 0.150s |

## RF Results

| Module | Features | AUC | F1 | Accuracy |
|--------|----------|-----|-----|----------|
| Baseline (3) | 3 | 1.0000 | 0.9921 | 0.9920 |
| Entropy (5) | 5 | 1.0000 | 0.9990 | 0.9990 |
| Graph (16) | 16 | 0.9979 | 0.9882 | 0.9880 |
| Quantum State (19) | 19 | 1.0000 | 0.9882 | 0.9880 |
| Quantum Graph (5) | 5 | 1.0000 | 0.9951 | 0.9950 |
| Quantum Attention (7) | 7 | 1.0000 | 0.9795 | 0.9790 |
| Fusion Attention (10) | 10 | 0.9990 | 0.9950 | 0.9950 |
| Graph Topology (15) | 14 | 0.9933 | 0.9785 | 0.9780 |
| Full Integrated (113) | 115 | 1.0000 | 0.9970 | 0.9970 |

---

## Key Findings

- **Best module (LR):** Entropy (5) — AUC=1.0000
- **Runner-up:** Full Integrated (113) — AUC=0.9999
- **Full integrated:** AUC=0.9999 (115 features)
