# Criteria C1-C7 (eval/evaluate_v2.py --criteria)

Definitions: docs/framework.md §4.4. Artist-grouped folds only. P = share of test folds in which the candidate is better (ties ½), 95 % CI by resampling folds; rule P ≥ 0.75. Bracketed ΔR² intervals are artist-grouped bootstrap percentiles.

| code | status in framework | result | evidence |
|---|---|---|---|
| C1 | robustness check | reported | opensmile_ridge: median fold R² V 0.411 [0.323, 0.433], A 0.678 [0.627, 0.714]<br>opensmile_svr: median fold R² V 0.405 [0.324, 0.434], A 0.689 [0.650, 0.729]<br>References: Cheuk 2020 (artist split not stated) 0.32/0.64; Castellon 2021 (artist-stratified MFCC) 0.27/0.48 |
| C2 | primary | met | V: P(mert_ridge better) = 1.00 [1.00, 1.00], 10/10 folds, pooled ΔR² +0.190 [+0.156, +0.224]<br>A: P(mert_ridge better) = 1.00 [1.00, 1.00], 10/10 folds, pooled ΔR² +0.082 [+0.057, +0.107] |
| C2b | secondary | not run | needs predictions for `panns_ridge` and `mert_ridge` (artist split) |
| C3 | secondary, descriptive | ΔR²V > ΔR²A | pooled ΔR² V +0.190, A +0.082; not a test (ceilings differ) |
| C4 | secondary | not run | needs the MSE twin `opensmile_mse_mlp` (same MLP, mean only) next to `opensmile_hetero_b0.5_ens5` |
| C5 | primary | not met (provisional) | `opensmile_hetero_b0.5_ens5`: V: median PICP68 0.656, PICP95 0.938; P(NLL better than opensmile_ridge_homo) = 0.50 [0.20, 0.80]<br>A: median PICP68 0.687, PICP95 0.957; P(NLL better than opensmile_ridge_homo) = 0.50 [0.20, 0.80] Provisional: the constant-σ reference uses a different μ̂ (§4.4 asks for the same μ̂; that needs the head's own validation residuals). |
| C5 | primary | not met (provisional) | `opensmile_hetero_b0_ens5`: V: median PICP68 0.663, PICP95 0.946; P(NLL better than opensmile_ridge_homo) = 0.80 [0.50, 1.00]<br>A: median PICP68 0.691, PICP95 0.960; P(NLL better than opensmile_ridge_homo) = 0.60 [0.30, 0.90] Provisional: the constant-σ reference uses a different μ̂ (§4.4 asks for the same μ̂; that needs the head's own validation residuals). |
| C7 | primary | met | `opensmile_hetero_b0.5_ens5`: V: AURC σ 0.0371 vs |μ̂| 0.0468; P(σ better) = 0.90 [0.70, 1.00]<br>A: AURC σ 0.0308 vs |μ̂| 0.0360; P(σ better) = 1.00 [1.00, 1.00] |
| C7 | primary | met | `opensmile_hetero_b0_ens5`: V: AURC σ 0.0360 vs |μ̂| 0.0474; P(σ better) = 1.00 [1.00, 1.00]<br>A: AURC σ 0.0286 vs |μ̂| 0.0366; P(σ better) = 1.00 [1.00, 1.00] |
| C6a, C6b | after the report | not run | H2b probe not run yet |
