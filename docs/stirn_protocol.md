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

## Post hoc addition, 2026-12-29: MSE twin with a matching head

Written after the results above and after the review of #18, before these runs. The review found that `HeteroscedasticMLP` and `DeterministicMLP`
start from different output layers (Xavier with zero bias against the PyTorch default, whose weights are about 2.4 times smaller), and that on MERT
this explains the gap between Stirn and the twin. openSMILE, where C4 is defined, was not tested.

- **Runs:** `*_deterministic_mlp_hinit` (`--head-init hetero`) on openSMILE and MERT, and `opensmile_deterministic_mlp_hinit_clip`, which also clips
  gradients at 5 like the heteroscedastic runs. Seeds 0-4, nothing else changes. The stopping rule stays that of the twin (validation MSE from epoch 1).
- **Evaluation:** pooled ΔR² of β = 0.5, β = 0 and Stirn against the matched twin, and of the matched twin against the default twin, with the interval and
  margin of C4. `hinit` is the comparison to report; `hinit_clip` only checks whether clipping matters.
- **Reading, fixed now:** if a head is equivalent to or better than the matched twin, its gap to the default twin is attributed to the initialisation and not
  to the loss. If the gap stays, the loss or the stopping rule remains a possible cause. If the interval crosses the margin, it is inconclusive.
- The C4 verdict stays as it is, because its rule and its twin were fixed in advance.
