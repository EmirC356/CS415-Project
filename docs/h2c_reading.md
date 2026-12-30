# H2c: how to read the result

Numbers: `results/h2c.md`. Rules: `docs/h2c_protocol.md`, committed (edb517a) before any head was trained.

**Check (H2c-1): passes in both dimensions, for both β.** The same head learns a different σ when only its training target changes:

| | V | A |
|---|---|---|
| Mean σ, trained on mean ratings / on single ratings | 0.18 / 0.42 | 0.18 / 0.42 |
| Single ratings covered by the 95 % interval, σ_mean / σ_rater | 60 % / 95 % | 57 % / 95 % |

So a σ trained on mean ratings is calibrated for the mean rating (94-95 %) and far too narrow for a single listener. This is
the experimental version of the instructor's point. The size of the gap was predicted by arithmetic and is not a discovery.

**Hypothesis (H2c-2): not supported.** P(gain > 0) = 0.75 in both dimensions, which meets the first condition. The Holm-corrected
p is 0.203 in both (0.102 and 0.180 uncorrected), which misses the second. Both were required.

**How strongly "not supported" can be put.** The protocol's detection check covers only the P condition. The power of the
complete rule was computed after seeing the result, with 300 simulated runs per cell:

| correlation r of the heads' signal with the clip-specific spread | 0 | 0.25 | 0.35 | 0.5 | 0.75 |
|---|---|---|---|---|---|
| Both conditions met (p < .025, the stricter Holm step), V / A | 0 / 0 % | 16 / 17 % | 33 / 38 % | 81 / 80 % | 100 / 99 % |

- A strong signal (r ≥ 0.5) would most likely have been found. This assumes a clip-specific log-sd of 0.20.
- A weak one is not excluded, and the data lean towards it: the observed mean gains (0.0008 / 0.0011) are typical for r of about 0.35 and did
  not occur in 300 runs with r = 0. This is a hint, not a result. The simulation takes the reference as known; in reality the heads could
  also gain by describing the effect of the mean better than a quadratic does.
- Adding the 2013/2014 batch to the reference barely changes the gain (0.0006 / 0.0009).

**Suggested wording.** "Trained on individual ratings, the same head learns the overall spread of listeners. We found no reliable evidence that it
also tells which clips divide listeners beyond what the predicted mean implies; a weak effect cannot be excluded."

**Descriptive.**

- σ_rater² − σ_mean² averages 0.141 / 0.143 (raw ratings) against an expected 0.148 / 0.149.
- With rater-adjusted s, ρ(σ_rater, s) is 0.28 / 0.22 and ρ(σ_mean, s) is 0.16 / 0.11. Part of both runs through the predicted mean, which H2c-2 removes.
- Individual σ values are only moderately reproducible between seeds (ρ 0.5-0.6 for σ_rater, 0.2-0.3 for σ_mean). A low correlation
  between the two σ is therefore no evidence that they measure different things.

**A correction for the report.** With raw s, ρ(σ_rater, s) is 0.21 [0.16, 0.26] for valence, although the ceiling was quoted as 0.00. That was only the point
estimate: its 95 % interval is [0.00, 0.26] (arousal: 0.21 [0.00, 0.33]). The ceiling for raw s should be given as a range, as the table now does.

**Comparing R² with the MERT runs of #11.** H2c chooses the MERT layer per fold on validation data (layers 4-8); the runs of #11 use layer 7
throughout. Say so if their R² are shown side by side.

**Together with H2b.** Both tests ask for clip-level disagreement beyond the mean, one from the embedding and one from trained heads. Neither finds
reliable evidence, both lean slightly positive, and both have little power for weak effects.

**Checks.** H2c-2 was recomputed with separate code (largest per-fold difference 5e-6) and the clip variances directly from the DEAM file. On two
folds and three seeds, the training loop gives R² and σ in the same range as Cem's `train.py`. Training takes about 12 minutes on the CPU, the analysis about 2.
