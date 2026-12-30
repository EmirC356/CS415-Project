# Criteria C1-C7 (eval/evaluate_v2.py --criteria)

Definitions: docs/framework.md §4.4. Artist-grouped folds only. P = share of test folds in which the candidate is better (ties ½), 95 % CI by resampling folds; rule P ≥ 0.75. Bracketed ΔR² intervals are artist-grouped bootstrap percentiles.

| code | status in framework | result | evidence |
|---|---|---|---|
| C1 | robustness check | reported | opensmile_ridge: median fold R² V 0.411 [0.323, 0.433], A 0.678 [0.627, 0.714]<br>opensmile_svr: median fold R² V 0.405 [0.324, 0.434], A 0.689 [0.650, 0.729]<br>References: Cheuk 2020 (artist split not stated) 0.32/0.64; Castellon 2021 (artist-stratified MFCC) 0.27/0.48 |
| C2 | primary | met | V: P(mert_ridge better) = 1.00 [1.00, 1.00], 10/10 folds, pooled ΔR² +0.190 [+0.156, +0.224]<br>A: P(mert_ridge better) = 1.00 [1.00, 1.00], 10/10 folds, pooled ΔR² +0.082 [+0.057, +0.107] |
| C2b | secondary | not met | V: P(mert_ridge better) = 0.70 [0.40, 1.00], 7/10 folds, pooled ΔR² +0.032 [+0.006, +0.058]<br>A: P(mert_ridge better) = 0.60 [0.30, 0.90], 6/10 folds, pooled ΔR² +0.011 [-0.005, +0.027] |
| C3 | secondary, descriptive | ΔR²V > ΔR²A | pooled ΔR² V +0.190, A +0.082; not a test (ceilings differ) |
| C4 | secondary | inconclusive | V: ΔR² -0.025, 90 % CI [-0.042, -0.009] → inconclusive<br>A: ΔR² -0.028, 90 % CI [-0.037, -0.021] → different |
| C5 | primary | not met | `opensmile_hetero_b0.5_ens5`: V: median PICP68 0.656, PICP95 0.938; NLL -0.093 vs -0.081 (fold medians), P(better than constant σ on the same μ̂) = 1.00 [1.00, 1.00]<br>A: median PICP68 0.687, PICP95 0.957; NLL -0.261 vs -0.241 (fold medians), P(better than constant σ on the same μ̂) = 0.60 [0.30, 0.90] Constant σ for test fold k = RMS of the fold-k model's own residuals on its validation fold (k+1) mod 10. |
| C5 | primary | not met | `opensmile_hetero_b0_ens5`: V: median PICP68 0.663, PICP95 0.946; NLL -0.120 vs -0.101 (fold medians), P(better than constant σ on the same μ̂) = 0.90 [0.70, 1.00]<br>A: median PICP68 0.691, PICP95 0.960; NLL -0.279 vs -0.277 (fold medians), P(better than constant σ on the same μ̂) = 0.70 [0.40, 1.00] Constant σ for test fold k = RMS of the fold-k model's own residuals on its validation fold (k+1) mod 10. |
| C7 | primary | met | `opensmile_hetero_b0.5_ens5`: V: AURC σ 0.0371 vs abs(μ̂) 0.0468; P(σ better) = 0.90 [0.70, 1.00]<br>A: AURC σ 0.0308 vs abs(μ̂) 0.0360; P(σ better) = 1.00 [1.00, 1.00] |
| C7 | primary | met | `opensmile_hetero_b0_ens5`: V: AURC σ 0.0360 vs abs(μ̂) 0.0474; P(σ better) = 1.00 [1.00, 1.00]<br>A: AURC σ 0.0286 vs abs(μ̂) 0.0366; P(σ better) = 1.00 [1.00, 1.00] |
| C6a, C6b | after the report | not covered here | separate H2b probe, not computed by this script |
