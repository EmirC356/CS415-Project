# C2b: MERT against PANNs, same ridge head

Made with `models/baseline_panns.py` and `eval/evaluate_v2.py` (PR #9). Pooled out-of-fold R² on the artist-grouped folds; brackets are artist-grouped
bootstrap 95 % CIs.

| features | R² V | R² A | R² V, random folds | R² A, random folds |
|---|---|---|---|---|
| openSMILE | 0.383 | 0.676 | 0.396 | 0.677 |
| PANNs CNN14 | 0.541 | 0.747 | 0.561 | 0.753 |
| MERT-v1-95M | 0.573 | 0.758 | 0.591 | 0.765 |

| comparison | ΔR² V | folds | ΔR² A | folds |
|---|---|---|---|---|
| MERT − PANNs (C2b) | +0.032 [0.006, 0.058] | 7/10 | +0.011 [−0.005, 0.027] | 6/10 |
| PANNs − openSMILE | +0.158 [0.122, 0.198] | 10/10 | +0.071 [0.045, 0.097] | 10/10 |

**C2b is not met:** the rule asks for P ≥ 0.75 in both dimensions, and P is 0.70 / 0.60.

## Sensitivity to the clip limit

The limit of ±5 was chosen after unclipped test scores had been seen (PR #12). R² on the artist-grouped folds:

| limit | 2 | 3 | 5 | 10 | 20 | none |
|---|---|---|---|---|---|---|
| V | 0.540 | 0.543 | 0.541 | 0.535 | 0.525 | −0.392 |
| A | 0.745 | 0.747 | 0.747 | 0.743 | 0.735 | 0.355 |

The same limit of 5 on the openSMILE features gives 0.392 / 0.692, so it does not explain the gain of PANNs.

MERT has an advantage in this comparison: ridge chooses among 13 MERT layers, but there is only one PANNs embedding.

The features were extracted again on another machine. The counts reported in PR #12 are the same: 643 units that are always zero, 9 clips with 8 windows.
