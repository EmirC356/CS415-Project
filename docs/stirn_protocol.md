# Faithful loss (Stirn et al. 2023): protocol

Written on 2026-12-27, before any model was trained with this loss. Framework §5.3 lists it as a fixed secondary condition.

## Question

In C4 the β-NLL heads predict the mean slightly worse than their MSE twin. Does a loss that shields the mean from σ remove that cost, and is its σ still useful?

## Loss

MSE for μ + plain Gaussian NLL for σ. In the NLL, μ and the backbone output are detached, so σ cannot influence the backbone or μ.
The gradients of the two parts are clipped separately (norm 5), because a joint norm would couple them again.

Everything else is as in the β runs: `HeteroscedasticMLP`, all settings of `src/train.py`, 15 warm-up epochs, early stopping on the plain validation NLL,
`folds_artist.csv`, seeds 0-4. No setting is tuned for this loss. The training steps of μ are those of MSE training, but the stopping epoch still depends on σ,
so the result can differ from the MSE twin, which stops on validation MSE and has no warm-up.

## Runs

`opensmile_hetero_stirn`, `mert_hetero_stirn` (layer 7, window mean) and the missing MSE twin `mert_deterministic_mlp`.

## Evaluation (5-seed ensembles, V and A separately)

1. **Mean:** pooled ΔR² against the MSE twin on the same features, with the C4 rule (artist-grouped bootstrap, 90 % CI inside ±0.02 = equivalent).
2. **σ:** the C5 rule: median PICP68 in [0.60, 0.76], median PICP95 in [0.90, 0.98], and lower NLL than a constant σ on the same μ̂ in at least 75 % of folds.
   The constant σ comes from the fold model's own validation residuals.
3. **Descriptive:** pooled ΔR² and fold-wise NLL against β = 0 and β = 0.5.

openSMILE comes first in the report, because C4 is defined there. MERT is a second look at the same question.

## Seen beforehand

The openSMILE results for C4 and C5, and R², coverage and NLL of the β heads on MERT. No verdict of C4 or C5 changes, whatever this condition shows.
All results are reported, including unfavourable ones.
