# Faithful loss (Stirn et al. 2023): results

Rules: `docs/stirn_protocol.md`, committed before training. 5-seed ensembles, artist folds, V / A. ΔR² intervals: artist-grouped bootstrap, 90 % CI, margin ±0.02
(functions of `eval/evaluate_v2.py`, PR #9).

## 1. Mean against the MSE twin: the cost is not removed

| features | R² Stirn | R² MSE twin | ΔR² V | ΔR² A |
|---|---|---|---|---|
| openSMILE | 0.372 / 0.671 | 0.394 / 0.705 | −0.023 [−0.039, −0.008], inconclusive | −0.034 [−0.043, −0.024], different |
| MERT | 0.536 / 0.721 | 0.573 / 0.744 | −0.037 [−0.048, −0.027], different | −0.024 [−0.031, −0.017], inconclusive |

## 2. σ: the C5 rule is not met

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

## Reading

- The loss gives μ exactly the training steps of MSE (tested in `src/test_faithful.py`), and μ is still worse than the twin's. Within these runs, interference
  from σ in the gradients can therefore not explain the gap. What still differs from the twin is the stopping rule (validation NLL instead of validation MSE), the
  warm-up without early stopping, and the random initialisation.
- Looked at afterwards: at the chosen epoch, the validation MSE is on average 3 % above the lowest value of the same training run (2.8 % openSMILE, 3.1 % MERT). So
  the stopping rule probably contributes. How much of the test gap it explains was not tested.
- The same may hold for the β heads in C4, since they share the warm-up and the stopping rule. This is a hypothesis.
- No C4 or C5 verdict changes.
