# H2b probe: how to read the result

Numbers: `results/h2b_probe.md`. Rules, fixed beforehand: `docs/h2b_protocol.md`.

**Verdict.** C6a passes in both dimensions, so the probe can be interpreted. C6b is not supported in either:
P(ΔR² > 0) is 0.70 for valence and 0.60 for arousal (rule: 0.75), Holm-corrected p = 0.275 for both.

**What this does not show.** It is not evidence that the information is absent.

- The detection check finds a planted signal worth 5 % of Var(s) in only 50 % (V) and 22 % (A) of runs, and one
  worth 10 % in 86 % and 90 %. Signals below about 5-10 % would usually be missed.
- There is little room for a larger one. The reliability of s is 0.21 / 0.13 and the μ reference already explains
  0.17 / 0.08, which leaves roughly 0.04 in each dimension. This is only a rough bound: μ and s come from the same
  raters, so part of the reference's R² may be shared rating noise rather than reliable variance.
- The bootstrap intervals for pooled ΔR² are [-0.010, 0.027] (V) and [-0.013, 0.041] (A). Gains above these are
  unlikely; small positive gains are not excluded.

**Suggested wording.** "We found no reliable evidence that the frozen representation explains listener disagreement
beyond the mean ratings. With ten raters per clip, a gain of the size that is still possible would mostly go undetected."
This is weaker than the sentence planned in framework.md §4.4 ("no extractable disagreement information"), which the
detection check does not support.

**Exploratory, not tested.**

- MERT's mean gain is positive and random MERT's is negative in both dimensions; partial ρ is 0.14 / 0.17 against 0.05 / 0.03.
- Controlling for the 2013/2014 batch barely changes MERT's gain, so the batch does not explain it.
- The plain PANNs rows are distorted by units that are almost always 0 in training: single test clips reach up to
  10,000 training sds. With z clipped at 5, a step added after seeing the results, the gain is 0.028 in both dimensions
  and positive in 9 (V) and 8 (A) of 10 folds. It would need its own prespecified test.

**openSMILE**, run later: `results/h2b_opensmile.md`. No reliable evidence either.

**Checks.** The per-fold R² values were recomputed with separate code (largest difference 1e-5), and a second full run
gave identical main tables. A full run takes about 11 minutes, most of it the MLP sensitivity probe.
