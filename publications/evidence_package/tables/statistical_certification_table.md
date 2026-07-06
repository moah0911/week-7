# Final Statistical Certification Report — Day 52

**Generated:** 2026-07-02T22:38:41.065074
**Samples:** 1000
**Features:** 113
**Seeds:** 5
**Folds:** 5
**Bootstrap iterations:** 1000

---

## Significance Tests (Module Pairs)

| Pair | Diff | Paired t p | Wilcoxon p | Cohen's d | Effect | Sig? |
|------|------|-----------|-----------|-----------|--------|------|
| Baseline vs Entropy | -0.0068 | 0.0050 | 0.0625 | -3.5495 | large | YES |
| Baseline vs Graph | 0.0038 | 0.3745 | 0.4375 | 0.8014 | large | NO |
| Baseline vs Quantum | 0.0031 | 0.3645 | 0.8125 | 0.8595 | large | NO |
| Baseline vs Full Integrated | -0.0067 | 0.0067 | 0.0625 | -3.4962 | large | YES |
| Entropy vs Graph | 0.0106 | 0.0188 | 0.0625 | 2.4166 | large | YES |
| Entropy vs Quantum | 0.0099 | 0.0070 | 0.0625 | 3.2292 | large | YES |
| Entropy vs Full Integrated | 0.0001 | 0.4954 | 1.0000 | 0.4961 | negligible | NO |
| Graph vs Quantum | -0.0007 | 0.7300 | 0.6250 | -0.1382 | negligible | NO |
| Graph vs Full Integrated | -0.0105 | 0.0175 | 0.0625 | -2.3969 | large | YES |
| Quantum vs Full Integrated | -0.0098 | 0.0060 | 0.0625 | -3.1990 | large | YES |

## Reproducibility Study

| Model | Mean AUC | Std | CV% | Stability |
|-------|----------|-----|-----|-----------|
| Baseline | 0.9934 | 0.0002 | 0.02% | HIGHLY STABLE |
| Entropy | 1.0000 | 0.0000 | 0.00% | HIGHLY STABLE |
| Graph | 0.9890 | 0.0003 | 0.03% | HIGHLY STABLE |
| Quantum | 0.9894 | 0.0006 | 0.06% | HIGHLY STABLE |
| Full Integrated | 0.9999 | 0.0000 | 0.00% | HIGHLY STABLE |

---

## Summary

- **Module pairs tested:** 10
- **Statistically significant differences:** 6/10
- **Full integrated AUC:** 0.9999
