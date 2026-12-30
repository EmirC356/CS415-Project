# Heads with σ on PANNs: results

Rules: `docs/panns_sigma_protocol.md`, committed before training. All 25 runs are reported. Tables: `python eval/panns_sigma_tables.py` (needs `eval/evaluate_v2.py`, PR #9).

| rule | result on PANNs |
|---|---|
| **S1**, cost of σ: β = 0.5 equivalent or not worse than the MSE network with matched starting weights | **confirmed:** equivalent in both dimensions, +0.001 [−0.011, 0.013] and −0.002 [−0.010, 0.006] |
| **S2**, use of σ: coverage in the bands and a lower NLL than a constant σ in at least 75 % of the folds, V and A | **not met:** coverage is fine, but 8/10 and 4/10 folds for β = 0.5, 7/10 and 5/10 for β = 0 |
| **S3**, ranking: σ orders the errors better than the distance from the centre in at least 75 % of the folds, V and A | **not met:** 10/10 for V, but 7/10 for A, for both β |

## Reading

- The post hoc finding of `results/stirn.md` holds as a prediction made in advance: with the same starting weights, β = 0.5 costs no measurable accuracy. Against the default MSE
  network the gap appears again (−0.039 / −0.027), so the starting weights matter on all three feature sets.
- A learned σ is not reliably better than one constant value on any of the three feature sets.
- S3 was met on openSMILE (C7). On PANNs it holds for valence only, so for arousal the ranking result does not carry over.
- The faithful loss, descriptive here, is the least accurate head on PANNs: −0.021 [−0.033, −0.011] and −0.012 [−0.020, −0.004] against the matched MSE network. On openSMILE and
  MERT it was equivalent to it.
- No fold was flagged as unstable. At most 0.03 % of the σ of a run lie near a bound.
- Check of the setup: a rerun of `opensmile_hetero_b0`, seed 0, agrees with the committed predictions to 2e-5, and the openSMILE and MERT rows below agree with `results/stirn.md`.

## Tables

R² (V / A), 5-seed ensembles

| features | MSE | MSE, matched start | β = 0.5 | β = 0 | faithful |
|---|---|---|---|---|---|
| opensmile | 0.394 / 0.705 | 0.365 / 0.676 | 0.370 / 0.676 | 0.390 / 0.685 | 0.372 / 0.671 |
| mert | 0.573 / 0.744 | 0.538 / 0.723 | 0.549 / 0.726 | 0.571 / 0.738 | 0.536 / 0.721 |
| panns | 0.539 / 0.736 | 0.499 / 0.711 | 0.500 / 0.709 | 0.526 / 0.728 | 0.477 / 0.699 |

S1: ΔR² against the MSE networks, 90 % CI

| features | head | against | ΔR² V | ΔR² A |
|---|---|---|---|---|
| opensmile | β = 0.5 | MSE | -0.025 [-0.042, -0.009], inconclusive | -0.028 [-0.037, -0.021], different |
| opensmile | β = 0.5 | MSE, matched start | +0.005 [-0.009, 0.019], equivalent | +0.001 [-0.007, 0.008], equivalent |
| opensmile | β = 0 | MSE | -0.004 [-0.021, 0.011], inconclusive | -0.020 [-0.028, -0.011], inconclusive |
| opensmile | β = 0 | MSE, matched start | +0.025 [0.010, 0.042], inconclusive, not worse | +0.009 [0.001, 0.018], equivalent |
| opensmile | faithful | MSE | -0.023 [-0.039, -0.008], inconclusive | -0.034 [-0.043, -0.024], different |
| opensmile | faithful | MSE, matched start | +0.007 [-0.004, 0.018], equivalent | -0.005 [-0.011, 0.002], equivalent |
| mert | β = 0.5 | MSE | -0.024 [-0.034, -0.014], inconclusive | -0.018 [-0.026, -0.011], inconclusive |
| mert | β = 0.5 | MSE, matched start | +0.011 [0.001, 0.022], inconclusive, not worse | +0.003 [-0.004, 0.010], equivalent |
| mert | β = 0 | MSE | -0.002 [-0.012, 0.008], equivalent | -0.007 [-0.012, -0.001], equivalent |
| mert | β = 0 | MSE, matched start | +0.033 [0.020, 0.047], different | +0.015 [0.008, 0.022], inconclusive, not worse |
| mert | faithful | MSE | -0.037 [-0.048, -0.027], different | -0.024 [-0.031, -0.017], inconclusive |
| mert | faithful | MSE, matched start | -0.002 [-0.011, 0.008], equivalent | -0.002 [-0.008, 0.004], equivalent |
| panns | β = 0.5 | MSE | -0.039 [-0.052, -0.026], different | -0.027 [-0.035, -0.019], inconclusive |
| panns | β = 0.5 | MSE, matched start | +0.001 [-0.011, 0.013], equivalent | -0.002 [-0.010, 0.006], equivalent |
| panns | β = 0 | MSE | -0.013 [-0.025, -0.002], inconclusive | -0.008 [-0.015, -0.001], equivalent |
| panns | β = 0 | MSE, matched start | +0.027 [0.013, 0.041], inconclusive, not worse | +0.017 [0.008, 0.026], inconclusive, not worse |
| panns | faithful | MSE | -0.062 [-0.078, -0.047], different | -0.037 [-0.047, -0.028], different |
| panns | faithful | MSE, matched start | -0.021 [-0.033, -0.011], inconclusive | -0.012 [-0.020, -0.004], inconclusive |

S2 and S3

| features | head | dim | PICP68 / 95, fold medians | NLL learned / constant, mean | folds won | ρ(σ, abs e) | AURC σ / abs μ̂ | folds won |
|---|---|---|---|---|---|---|---|---|
| opensmile | β = 0.5 | V | 0.656 / 0.938 | -0.115 / -0.094 | 10/10 | 0.17 | 0.0371 / 0.0468 | 9/10 |
| opensmile | β = 0.5 | A | 0.687 / 0.957 | -0.249 / -0.242 | 6/10 | 0.11 | 0.0308 / 0.0360 | 10/10 |
| opensmile | β = 0 | V | 0.663 / 0.946 | -0.135 / -0.110 | 9/10 | 0.17 | 0.0360 / 0.0474 | 10/10 |
| opensmile | β = 0 | A | 0.691 / 0.960 | -0.267 / -0.254 | 7/10 | 0.14 | 0.0286 / 0.0366 | 10/10 |
| opensmile | faithful | V | 0.656 / 0.932 | -0.107 / -0.099 | 8/10 | 0.14 | 0.0394 / 0.0487 | 9/10 |
| opensmile | faithful | A | 0.681 / 0.955 | -0.245 / -0.234 | 7/10 | 0.07 | 0.0312 / 0.0359 | 7/10 |
| mert | β = 0.5 | V | 0.661 / 0.939 | -0.273 / -0.263 | 8/10 | 0.08 | 0.0295 / 0.0342 | 10/10 |
| mert | β = 0.5 | A | 0.691 / 0.947 | -0.328 / -0.323 | 5/10 | 0.10 | 0.0267 / 0.0317 | 10/10 |
| mert | β = 0 | V | 0.698 / 0.958 | -0.290 / -0.288 | 5/10 | 0.06 | 0.0305 / 0.0334 | 7/10 |
| mert | β = 0 | A | 0.719 / 0.961 | -0.347 / -0.348 | 6/10 | 0.08 | 0.0259 / 0.0328 | 9/10 |
| mert | faithful | V | 0.645 / 0.925 | -0.239 / -0.250 | 3/10 | 0.01 | 0.0347 / 0.0349 | 7/10 |
| mert | faithful | A | 0.685 / 0.939 | -0.308 / -0.316 | 5/10 | 0.05 | 0.0309 / 0.0340 | 7/10 |
| panns | β = 0.5 | V | 0.677 / 0.935 | -0.224 / -0.212 | 8/10 | 0.15 | 0.0311 / 0.0379 | 10/10 |
| panns | β = 0.5 | A | 0.715 / 0.938 | -0.291 / -0.291 | 4/10 | 0.07 | 0.0300 / 0.0328 | 7/10 |
| panns | β = 0 | V | 0.700 / 0.959 | -0.256 / -0.240 | 7/10 | 0.15 | 0.0288 / 0.0378 | 10/10 |
| panns | β = 0 | A | 0.711 / 0.966 | -0.328 / -0.325 | 5/10 | 0.08 | 0.0267 / 0.0313 | 7/10 |
| panns | faithful | V | 0.620 / 0.912 | -0.170 / -0.189 | 2/10 | 0.12 | 0.0320 / 0.0393 | 10/10 |
| panns | faithful | A | 0.650 / 0.919 | -0.273 / -0.277 | 2/10 | 0.07 | 0.0290 / 0.0335 | 7/10 |
