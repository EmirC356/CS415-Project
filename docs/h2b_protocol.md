# H2b probe: analysis protocol

Written on 2026-12-26, before any probe was run on the disagreement target. It
repeats the decisions already taken (framework.md §4.4, §5.4, §5.6) and fixes the
implementation details they left open. Those are marked **[detail]**.

## Question

Does the frozen MERT representation carry information about how much listeners
disagree on a clip (s), beyond what the mean ratings already imply?

## Data and target

- 1,744 clips, `labels_fixed.csv`, `splits/folds_artist.csv`; test fold k, validation (k+1) % 10,
  the other 8 folds are training.
- Target: rater-adjusted s (tendency and scale removed, `adjust_raters`), one version per fold,
  with the rater effects fitted on that fold's training clips only. ddof = 1, divided by 4.
  V/A orientation of the 2013 batch corrected first.
- Split-half reliability of this target: 0.21 (V), 0.13 (A). This bounds the R² that any model can reach.

## Models

- **Reference:** least squares on 1, μV, μA, μV², μA², μV·μA (observed mean ratings).
- **Full model:** the same reference terms, unpenalised, plus a ridge penalty on the standardised
  embedding. **[detail]** Fitted by projecting the reference terms out of the features and the target on
  the training clips. As alpha grows, the full model becomes exactly the reference.
- **Embedding:** window mean of one MERT layer. Layer and alpha are chosen jointly per fold and
  dimension by validation RMSE; the model is fitted on the 8 training folds and scored once on the test fold.
- **[detail]** Alpha grid: 10^-1 ... 10^7 in quarter decades. This is the ridge-baseline grid extended
  upwards, because a weak signal needs a penalty that can reach "no contribution".
- **Null representation:** MERT with random weights (seed 415), same procedure.
- **Window std:** added to the window mean in a fold and dimension only if the label pre-analysis passes
  on the training clips: partial Spearman between the within-clip sd of the averaged dynamic curve and s,
  given the reference terms, has one-sided p < .05 and rho ≥ 0.10, and is also positive for s divided
  by its Bhatia-Davis maximum. The same choice applies to random MERT.

## Criteria

ΔR²_s = R²(full) − R²(reference) on the test fold. P(A>B) = share of the 10 folds, ties count ½.

- **C6a (positive control):** a linear probe (ridge, same selection, no reference terms) predicts μ
  better from MERT than from random MERT, P ≥ 0.75, in the dimension concerned. If it fails, H2b is not
  interpreted for that dimension.
- **C6b:** P(ΔR²_s > 0) ≥ 0.75 **and** P(ΔR²_s of MERT > ΔR²_s of random MERT) ≥ 0.75.
  - **[detail]** Holm: each dimension gets one p-value, the larger of its two one-sided Wilcoxon
    signed-rank p-values over folds. The two dimensions are Holm-corrected at .05. C6b is called
    supported only if both P conditions and the corrected p-value hold.
- If C6a holds and C6b fails: "no extractable disagreement information beyond μ in the frozen
  representation", read together with the detection check below.

## Reported alongside

- Pooled out-of-fold ΔR² with an artist-grouped bootstrap 95 % CI (10,000 draws), and its ratio to the reliability.
- Partial Spearman between predicted and observed s given the reference terms, averaged over folds.
- The 13-layer curve (alpha chosen on validation per layer). Descriptive; no layer is tested from it.
- **[detail] Detection check:** simulated targets with a known signal: reference fit + a random direction of
  the standardised layer-6 embedding that explains a share f of the variance of s + shuffled residuals. f = 0,
  0.02, 0.05, 0.10; 50 targets each. It shows which effect size the P(ΔR² > 0) ≥ 0.75 rule would find, and how often
  it fires when there is nothing.
- **[detail] Sensitivity runs,** which do not change the verdict: spline reference; reference plus the
  2013/2014 batch (the two batches had different raters and may differ in audio, so an embedding could predict s by
  recognising the batch); raw s; s divided by its Bhatia-Davis maximum; MLP probe; PANNs CNN14.
- If C6b is supported but the batch-controlled run is not, the result is reported as confounded by batch.
- openSMILE is not run here: its feature cache is not on this machine.
