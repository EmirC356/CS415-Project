# Heads with σ on PANNs, and the H2b probe on openSMILE: protocol

Written on 2026-12-30, before any of these models was trained. Both analyses fill gaps: the final tables have only a ridge head for PANNs, and
`docs/h2b_reading.md` lists the openSMILE probe as not run because the feature cache was missing.

What was known when this was written: the results of all heads on openSMILE and MERT, the PANNs ridge (`results/c2b.md`), and the H2b results for MERT and PANNs.
So these are replications with rules taken over from earlier protocols, not independent new hypotheses.

## Part 1: do the σ findings hold on a third feature set?

**Runs.** `src/train.py --features panns` on the artist-grouped folds, seeds 0-4, all settings at their defaults, as for openSMILE and MERT:
`deterministic_mlp` (default head and `--head-init hetero`), `hetero_b0.5`, `hetero_b0`, `hetero_stirn`. Every model is scored as the 5-seed ensemble.

**Features.** Window mean of the 2048-d CNN14 embedding, standardised on the training folds and clipped at ±5, the same limit as in the PANNs ridge.

**Rules**
- **S1, cost of σ (rule of C4).** β = 0.5 against the MSE network is *equivalent* if the 90 % artist-grouped bootstrap interval of the pooled ΔR² lies within ±0.02,
  *different* if it lies completely outside, otherwise *inconclusive*. Reported against both MSE networks. On openSMILE and MERT the gap to the default network disappeared
  with matched starting weights, but that was found post hoc. Here the prediction is fixed in advance: equivalent, or not worse, against the matched network in both dimensions.
- **S2, use of σ (rule of C5).** Fold medians of PICP68 in [0.60, 0.76] and PICP95 in [0.90, 0.98], and a lower NLL than the constant σ from the fold model's own
  validation residuals in at least 75 % of the test folds, in both dimensions. For β = 0.5 and β = 0.
- **S3, ranking (rule of C7).** AURC by σ lower than by the distance of the prediction from the centre, in at least 75 % of the folds, in both dimensions.

The faithful loss is descriptive. Nothing is tuned, and all runs are reported.

## Part 2: H2b probe on openSMILE

Same target, folds, reference terms, alpha grid and selection as in `docs/h2b_protocol.md`, using the functions of `models/probe_h2b.py`. The embedding is the 520-d
openSMILE clip vector, which has one "layer".

- Descriptive, as planned in the framework: there is no random-weight counterpart of openSMILE, so the second condition of C6b cannot be checked and the verdict on H2b does not change.
- Main row: standardised features as in the MERT probe. Also reported: clipped at ±5, spline reference, reference plus batch, raw s.
- Reported per dimension: mean ΔR², P(ΔR² > 0), one-sided Wilcoxon with Holm over the two dimensions, pooled ΔR² with its artist-grouped 95 % interval.
- **Check of the setup:** the R² of the reference model and the PANNs rows must match `results/h2b_probe.md`.
