# H2c: σ from mean ratings vs. σ from individual ratings (protocol)

Written on 2026-12-27, before any H2c model was trained. Owner: Can. It builds on framework.md §5.5.

## Question

The same head can be trained on each clip's mean rating (σ_mean) or on its individual ratings (σ_rater).

1. **Check (H2c-1):** does each σ learn the size of its own error?
2. **Hypothesis (H2c-2):** do the two σ together tell *which* clips divide listeners, beyond what the predicted mean already tells?

For a clip with true mean μ, listener spread s, n raters and prediction f:

- expected squared error of the mean rating: (μ − f)² + s²/n
- expected squared error of one listener's rating: (μ − f)² + s²

σ_rater must therefore be larger than σ_mean. That is arithmetic, so it is a check and never a finding.
The difference is what H2c-2 uses: **σ_rater² − σ_mean² = s²·(1 − 1/n)**. The model error (μ − f)² cancels.

## Looked at beforehand

No σ from an H2c head has been seen. These were computed from the ratings and the committed MERT ridge predictions:

| | V | A |
|---|---|---|
| RMSE for the mean rating (≈ σ_mean) | 0.18 | 0.16 |
| Error for a single rating (≈ σ_rater) | 0.42 | 0.42 |
| Single ratings that a 95 % interval built from σ_mean would cover | about 60 % | about 56 % |
| Coverage of single ratings by a constant Gaussian σ (68 / 95 % interval) | 0.67 / 0.95 | 0.67 / 0.96 |
| Split-half reliability of s, raw / rater-adjusted | 0.00 / 0.21 | 0.04 / 0.13 |
| Folds in which a quadratic in the predicted means beats a constant spread (adjusted ratings) | 9/10 | 9/10 |

The last row is why the reference below is not a constant. It used the committed out-of-fold predictions, a looser setup than step 3 below.

## Design

- **The conditions differ only in the training target** and in σ_max, which is derived from it (2·sd of the condition's own training target).
  Input, head, folds, seeds, batches and epoch limits are the same. Early stopping may end the two at different epochs; the epochs are reported.
- **Loss.** For n ratings of a clip with mean m and variance v (ddof 0), the average Gaussian NLL is exactly
  0.5·[log σ² + ((m − f)² + v) / σ²]. σ_mean uses the same formula with v = 0. Repeating every clip n times would give one condition about ten
  times more steps.
- **Why Gaussian.** The Gaussian NLL depends only on mean and variance, and its expected value is lowest at the true mean and variance even if the
  ratings are not Gaussian [Gneiting & Raftery 2007]. Interval coverage does depend on the shape; the table shows the approximation is good enough here.
- **Head:** `HeteroscedasticMLP` with Cem's settings, unchanged (hidden 128, dropout 0.2, lr 1e-3, weight decay 1e-4, 15 warm-up and up to 60
  NLL epochs, patience 10, batch 32, early stopping on the plain validation NLL of the condition's own target).
- **β = 0.5 is primary, β = 0 is reported next to it,** as in the framework. β = 0 did better on openSMILE, but that was seen on test folds.
- **Input:** MERT-v1-95M window mean, one layer per fold: the lowest ridge validation RMSE for the mean rating, averaged over V and A.
- **Folds and seeds:** `folds_artist.csv`, 5 seeds.
- **Ratings:** H2c-1 uses raw ratings, because σ_rater should describe what an actual listener answers. H2c-2 uses rater-adjusted ratings for both
  heads and for scoring (effects fitted on that fold's training clips), because raw s has almost no reliable variation to find.

## H2c-1: check

σ² of the 5-seed ensemble = mean member variance + variance of the member means.

Passes in a dimension if σ_rater covers single raw ratings inside the C5 bands (fold medians: PICP95 in [0.90, 0.98], PICP68 in [0.60, 0.76])
and σ_mean covers them below both bands. The bands were derived for clips; for single ratings they are only a practical tolerance.
If it fails in a dimension, H2c-2 is not interpreted there.

## H2c-2: hypothesis

For each test fold and dimension:

1. **Target:** w = the clip's variance of adjusted ratings around the clip's own mean (ddof 1). Model error cannot enter it.
2. **Score:** 0.5·(log h + w/h) for a predicted variance h. This score ranks predictions correctly on average even though w is a noisy, unbiased
   measurement of the true variance [Patton 2011].
3. **Reference r:** exp(quadratic in the predicted means of V and A), fitted on the training clips. The predicted means come from the ridge probe on the
   chosen layer. For training clips they are predicted by leaving out one training fold at a time, so no clip is predicted by a model that saw it.
   Validation and test clips are predicted by the ridge fitted on all 8 training folds. No test label is used at any point.
4. **Heads:** d = σ_rater² − σ_mean², using the mean member variance only. The variance between seeds is training uncertainty, not listener
   spread. d is floored at 0.2 × its median on the validation fold; the share of floored clips is reported.
5. **Combined prediction:** log h = log r + g·(log d − log r). g is chosen from 0, 0.05, ..., 1 by the score on the validation fold. g = 0 is the reference.
   Every candidate, the reference included, is first rescaled by one factor so that its level fits the validation fold.
6. **Gain** = score of the reference − score of the combined prediction on the test fold.

**Supported** in a dimension if P(gain > 0) ≥ 0.75 over the 10 folds (ties count ½) and the one-sided Wilcoxon p is below .05 after Holm correction over V and A.
The p-values are approximate, because the training sets of the folds overlap [Bengio & Grandvalet 2004].

### What this rule can detect

Simulated with 1,744 clips, 10 normal ratings each, spread varying with the mean plus an independent part (log-sd 0.20 for the variance).
r = correlation between that part and what the heads know. The table covers three strengths of clip-specific model error (120 runs each) and shows how
often the P(gain > 0) condition alone is met. The simulation takes the reference as known; in the real run it is fitted, so these rates are optimistic:

| | σ without estimation noise | σ with 10 % noise |
|---|---|---|
| r = 0 (nothing to find) | 4-6 % | 1 % |
| r = 0.25 | 44-46 % | 2-4 % |
| r = 0.5 | 94-98 % | 38-51 % |
| r = 1 | 100 % | 100 % |

Rejected alternatives, from the same kind of simulation:
- **σ_rater against a constant σ on the NLL of single ratings:** passed in 47-79 % of runs in which every clip had the same listener spread, because σ was credited for tracking model error.
- **σ_rater² against a constant spread, scored on w:** passes through the predicted mean alone.
- **σ_rater² instead of the difference:** clip-specific model error hides a real signal (r = 0.5: from 97 % down to 43 %).

**After training,** the simulation is repeated with the trained heads' own d and r in place of the assumed ones. That version is the one reported.

## Descriptive

- mean of σ_rater² − σ_mean² against its expected value, the mean of s²·(1 − 1/n)
- ρ(σ_rater, s) and ρ(σ_mean, s), raw and adjusted s, with ceilings and artist-grouped bootstrap CIs; ρ(d, s) for the adjusted run
- ρ(σ_rater, σ_mean), next to the seed-to-seed reproducibility of each σ
- R² of the two predicted means; stopped epochs; share of σ near its bounds; single-seed results next to the ensemble
- H2c-2 repeated with raw ratings, with β = 0, and with the 2013/2014 batch added to the reference

None of these changes the verdict. If H2c-2 is supported but not with the batch in the reference, it is reported as confounded by batch.

## Interpretation, written beforehand

- **Check passes, H2c-2 supported:** the heads carry information about which clips divide listeners, beyond the predicted mean.
- **Check passes, H2c-2 not supported:** "Training on individual ratings gives the overall listener spread. We saw no strong sign that it tells which
  clips divide listeners." Not "there is no such information"; the repeated simulation says which signal strengths can be excluded.
- **Check fails:** the head or its training is the problem.
- H2b found no reliable gain beyond the observed means, so an unsupported H2c-2 would agree with it.

## Limits

- Ratings are whole numbers on a bounded scale; 7 % (V) and 9 % (A) lie at the ends.
- Applying the 0.75 rule to only 10 folds is our choice. The head's settings were not tuned for this task; both conditions share them.
- MERT only. The openSMILE feature cache is not on this machine.
- The σ_mean run on MERT overlaps with Cem's run in #11. It is repeated because both conditions need the same layer, seeds and rating type; it does not replace his.

## References

- Gneiting & Raftery 2007, *Strictly Proper Scoring Rules, Prediction, and Estimation*, JASA. doi 10.1198/016214506000001437
- Patton 2011, *Volatility forecast comparison using imperfect volatility proxies*, Journal of Econometrics.
- Bengio & Grandvalet 2004, *No Unbiased Estimator of the Variance of K-Fold Cross-Validation*, JMLR.
- Seitzer et al. 2022 (β-NLL), Lakshminarayanan et al. 2017 (ensembles), Bouthillier et al. 2021 (P(A>B)): see `report/refs.bib`.
