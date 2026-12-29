# Faithful loss (Stirn et al. 2023): results

Rules: `docs/stirn_protocol.md`, committed before training. 5-seed ensembles, artist folds, V / A. ΔR² intervals: artist-grouped bootstrap, 90 % CI, margin ±0.02
(functions of `eval/evaluate_v2.py`, PR #9). All tables: `python eval/stirn_tables.py`.

## 1. Mean against the MSE twin

The gap to the default twin comes from the initialisation of the output layer, not from the loss (section 4).

| features | R² Stirn | R² MSE twin (default initialisation) | ΔR² V | ΔR² A |
|---|---|---|---|---|
| openSMILE | 0.372 / 0.671 | 0.394 / 0.705 | −0.023 [−0.039, −0.008], inconclusive | −0.034 [−0.043, −0.024], different |
| MERT | 0.536 / 0.721 | 0.573 / 0.744 | −0.037 [−0.048, −0.027], different | −0.024 [−0.031, −0.017], inconclusive |

## 2. σ: the C5 rule is not met

PICP and NLL are medians over the 10 test folds. With means, the NLL of MERT V reads −0.239 against −0.250.

| features | dim | PICP68 / 95 | NLL, learned σ vs constant σ | folds won |
|---|---|---|---|---|
| openSMILE | V | 0.656 / 0.932 | −0.103 vs −0.099 | 8/10 |
| openSMILE | A | 0.681 / 0.955 | −0.245 vs −0.228 | 7/10 |
| MERT | V | 0.645 / 0.925 | −0.263 vs −0.263 | 3/10 |
| MERT | A | 0.685 / 0.939 | −0.307 vs −0.305 | 5/10 |

Coverage is inside the bands everywhere; the comparison with a constant σ fails for A on openSMILE and for both dimensions on MERT.

## 3. Descriptive: against the β heads

| features | against | ΔR² V / A | folds in which Stirn has the lower NLL, V / A |
|---|---|---|---|
| openSMILE | β = 0 | −0.018 / −0.014 | 1 / 3 |
| openSMILE | β = 0.5 | +0.002 / −0.005 | 5 / 6 |
| MERT | β = 0 | −0.035 / −0.017 | 1 / 0 |
| MERT | β = 0.5 | −0.013 / −0.005 | 2 / 1 |

## 4. Post hoc: MSE twin with the head initialisation of the heteroscedastic MLP

Found by Can in the review of #18. `HeteroscedasticMLP` starts its output layer from weights about 2.4 times larger than those of `DeterministicMLP`, so the default
twin differs in more than the loss. `hinit` is the twin with the matching head; `hinit + clip` also clips gradients at 5. The rule for reading this table was committed
before the runs (`docs/stirn_protocol.md`).

R² (V / A):

| features | default twin | twin, hinit | twin, hinit + clip | β = 0.5 | β = 0 | Stirn |
|---|---|---|---|---|---|---|
| openSMILE | 0.394 / 0.705 | 0.365 / 0.676 | 0.372 / 0.677 | 0.370 / 0.676 | 0.390 / 0.685 | 0.372 / 0.671 |
| MERT | 0.573 / 0.744 | 0.538 / 0.723 | not run | 0.549 / 0.726 | 0.571 / 0.738 | 0.536 / 0.721 |

ΔR² against the `hinit` twin:

| features | head | ΔR² V | ΔR² A |
|---|---|---|---|
| openSMILE | β = 0.5 (the C4 head) | +0.005 [−0.009, 0.019], equivalent | +0.001 [−0.007, 0.008], equivalent |
| openSMILE | β = 0 | +0.025 [0.010, 0.042], not worse | +0.009 [0.001, 0.018], equivalent |
| openSMILE | Stirn | +0.007 [−0.004, 0.018], equivalent | −0.005 [−0.011, 0.002], equivalent |
| MERT | β = 0.5 | +0.011 [0.001, 0.022], not worse | +0.003 [−0.004, 0.010], equivalent |
| MERT | β = 0 | +0.033 [0.020, 0.047], better | +0.015 [0.008, 0.022], not worse |
| MERT | Stirn | −0.002 [−0.011, 0.008], equivalent | −0.002 [−0.008, 0.004], equivalent |

"Not worse": the interval lies above zero but crosses the upper margin, so the C4 rule itself calls it inconclusive.

- The larger initialisation alone costs the MSE twin −0.030 [−0.047, −0.014] / −0.029 [−0.039, −0.020] on openSMILE and −0.035 [−0.047, −0.025] / −0.021 [−0.028, −0.015] on MERT.
- Clipping does not matter on openSMILE: `hinit + clip` is equivalent to `hinit` (+0.007 / +0.001).
- The stopping rule does not explain the gap on MERT: Can selected the epoch of the Stirn runs by validation MSE instead, and ΔR² against the default twin
  stayed at −0.034 to −0.038 for V and −0.022 to −0.026 for A.

## Reading

- With the same starting point, neither the faithful loss nor β = 0.5 costs measurable accuracy, on either feature set. The gap in section 1 describes the initialisation.
- The same holds for the pair used in C4. Its verdict stays as it is, because the rule and the twin were fixed in advance; the matched twin is reported next to it as a post hoc check.
- β = 0 is more accurate than the matched twin on MERT V. Why was not tested.
- All heads with a learned σ use the larger initialisation. Whether they improve with the smaller one was not tested.
- Comparisons between the heads with a learned σ (section 3) share the initialisation and are not affected.
- An earlier version of this file named the stopping rule as a probable cause. That was wrong.
