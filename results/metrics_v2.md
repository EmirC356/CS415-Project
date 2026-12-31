# Metrics, version 2 (eval/evaluate_v2.py)

Inputs: `results/predictions/mert_deterministic_mlp__artist__seed0.csv`, `results/predictions/mert_deterministic_mlp__artist__seed1.csv`, `results/predictions/mert_deterministic_mlp__artist__seed2.csv`, `results/predictions/mert_deterministic_mlp__artist__seed3.csv`, `results/predictions/mert_deterministic_mlp__artist__seed4.csv`, `results/predictions/mert_deterministic_mlp_hinit__artist__seed0.csv`, `results/predictions/mert_deterministic_mlp_hinit__artist__seed1.csv`, `results/predictions/mert_deterministic_mlp_hinit__artist__seed2.csv`, `results/predictions/mert_deterministic_mlp_hinit__artist__seed3.csv`, `results/predictions/mert_deterministic_mlp_hinit__artist__seed4.csv`, `results/predictions/mert_hetero_b0.5__artist__seed0.csv`, `results/predictions/mert_hetero_b0.5__artist__seed1.csv`, `results/predictions/mert_hetero_b0.5__artist__seed2.csv`, `results/predictions/mert_hetero_b0.5__artist__seed3.csv`, `results/predictions/mert_hetero_b0.5__artist__seed4.csv`, `results/predictions/mert_hetero_b0__artist__seed0.csv`, `results/predictions/mert_hetero_b0__artist__seed1.csv`, `results/predictions/mert_hetero_b0__artist__seed2.csv`, `results/predictions/mert_hetero_b0__artist__seed3.csv`, `results/predictions/mert_hetero_b0__artist__seed4.csv`, `results/predictions/mert_hetero_stirn__artist__seed0.csv`, `results/predictions/mert_hetero_stirn__artist__seed1.csv`, `results/predictions/mert_hetero_stirn__artist__seed2.csv`, `results/predictions/mert_hetero_stirn__artist__seed3.csv`, `results/predictions/mert_hetero_stirn__artist__seed4.csv`, `results/predictions/mert_ridge__artist__seed0.csv`, `results/predictions/mert_ridge__random__seed0.csv`, `results/predictions/mert_ridge_homo__artist__seed0.csv`, `results/predictions/mert_ridge_homo__random__seed0.csv`, `results/predictions/opensmile_deterministic_mlp__artist__seed0.csv`, `results/predictions/opensmile_deterministic_mlp__artist__seed1.csv`, `results/predictions/opensmile_deterministic_mlp__artist__seed2.csv`, `results/predictions/opensmile_deterministic_mlp__artist__seed3.csv`, `results/predictions/opensmile_deterministic_mlp__artist__seed4.csv`, `results/predictions/opensmile_deterministic_mlp_hinit__artist__seed0.csv`, `results/predictions/opensmile_deterministic_mlp_hinit__artist__seed1.csv`, `results/predictions/opensmile_deterministic_mlp_hinit__artist__seed2.csv`, `results/predictions/opensmile_deterministic_mlp_hinit__artist__seed3.csv`, `results/predictions/opensmile_deterministic_mlp_hinit__artist__seed4.csv`, `results/predictions/opensmile_deterministic_mlp_hinit_clip__artist__seed0.csv`, `results/predictions/opensmile_deterministic_mlp_hinit_clip__artist__seed1.csv`, `results/predictions/opensmile_deterministic_mlp_hinit_clip__artist__seed2.csv`, `results/predictions/opensmile_deterministic_mlp_hinit_clip__artist__seed3.csv`, `results/predictions/opensmile_deterministic_mlp_hinit_clip__artist__seed4.csv`, `results/predictions/opensmile_hetero_b0.5__artist__seed0.csv`, `results/predictions/opensmile_hetero_b0.5__artist__seed1.csv`, `results/predictions/opensmile_hetero_b0.5__artist__seed2.csv`, `results/predictions/opensmile_hetero_b0.5__artist__seed3.csv`, `results/predictions/opensmile_hetero_b0.5__artist__seed4.csv`, `results/predictions/opensmile_hetero_b0__artist__seed0.csv`, `results/predictions/opensmile_hetero_b0__artist__seed1.csv`, `results/predictions/opensmile_hetero_b0__artist__seed2.csv`, `results/predictions/opensmile_hetero_b0__artist__seed3.csv`, `results/predictions/opensmile_hetero_b0__artist__seed4.csv`, `results/predictions/opensmile_hetero_stirn__artist__seed0.csv`, `results/predictions/opensmile_hetero_stirn__artist__seed1.csv`, `results/predictions/opensmile_hetero_stirn__artist__seed2.csv`, `results/predictions/opensmile_hetero_stirn__artist__seed3.csv`, `results/predictions/opensmile_hetero_stirn__artist__seed4.csv`, `results/predictions/opensmile_ridge__artist__seed0.csv`, `results/predictions/opensmile_ridge__random__seed0.csv`, `results/predictions/opensmile_ridge_homo__artist__seed0.csv`, `results/predictions/opensmile_ridge_homo__random__seed0.csv`, `results/predictions/opensmile_svr__artist__seed0.csv`, `results/predictions/opensmile_svr__random__seed0.csv`, `results/predictions/opensmile_svr_homo__artist__seed0.csv`, `results/predictions/opensmile_svr_homo__random__seed0.csv`

Labels: `data/interim/labels_fixed.csv`. Artist key: `splits/folds_artist.csv`. Bootstrap: 2000 artist-grouped resamples, seed 415, percentile 95 % CI in brackets. Simulation reference: 1000 draws of e ~ N(0, σ̂²).

Estimators: a model with several seeds is also scored as a seed ensemble `<model>_ens<k>` (mean of member means; variance = mean member variance + variance of member means, ddof 0). Artists are resampled with replacement and all their clips enter with that multiplicity; every run uses the same draws, so bootstrap differences are paired. P(B>A) is the share of test folds in which B is better (ties ½, per-fold metrics averaged over seeds), with a CI from resampling folds; the decision rule is P ≥ 0.75 (framework §4.2). Holm adjusts the Wilcoxon p-values of each metric across all rows of the comparison tables.

## Pooled out-of-fold metrics with artist-grouped 95 % CI

`R2_fold_median` is the median of the 10 per-fold R² values (C1).

| run                                                  | dim   | R2                   | R2_fold_median       | RMSE                 | CCC                  | r                    |
|:-----------------------------------------------------|:------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| mert_deterministic_mlp_ens5 (artist)                 | V     | 0.573 [0.534, 0.609] | 0.575 [0.520, 0.616] | 0.181 [0.174, 0.188] | 0.742 [0.717, 0.764] | 0.759 [0.735, 0.781] |
| mert_deterministic_mlp_ens5 (artist)                 | A     | 0.744 [0.718, 0.767] | 0.750 [0.706, 0.768] | 0.169 [0.163, 0.175] | 0.857 [0.843, 0.870] | 0.863 [0.849, 0.876] |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     | 0.538 [0.491, 0.578] | 0.543 [0.469, 0.582] | 0.188 [0.181, 0.196] | 0.729 [0.702, 0.753] | 0.740 [0.714, 0.764] |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     | 0.723 [0.696, 0.747] | 0.719 [0.681, 0.746] | 0.176 [0.170, 0.182] | 0.849 [0.835, 0.863] | 0.853 [0.839, 0.866] |
| mert_hetero_b0.5_ens5 (artist)                       | V     | 0.549 [0.507, 0.587] | 0.553 [0.489, 0.591] | 0.186 [0.178, 0.193] | 0.732 [0.706, 0.755] | 0.745 [0.720, 0.769] |
| mert_hetero_b0.5_ens5 (artist)                       | A     | 0.726 [0.699, 0.750] | 0.723 [0.686, 0.749] | 0.175 [0.168, 0.182] | 0.849 [0.835, 0.863] | 0.854 [0.839, 0.867] |
| mert_hetero_b0_ens5 (artist)                         | V     | 0.571 [0.530, 0.607] | 0.586 [0.517, 0.612] | 0.181 [0.174, 0.188] | 0.739 [0.714, 0.762] | 0.757 [0.732, 0.780] |
| mert_hetero_b0_ens5 (artist)                         | A     | 0.738 [0.714, 0.760] | 0.737 [0.699, 0.758] | 0.171 [0.165, 0.177] | 0.851 [0.837, 0.864] | 0.859 [0.845, 0.872] |
| mert_hetero_stirn_ens5 (artist)                      | V     | 0.536 [0.491, 0.575] | 0.545 [0.475, 0.580] | 0.188 [0.181, 0.196] | 0.733 [0.708, 0.756] | 0.742 [0.717, 0.765] |
| mert_hetero_stirn_ens5 (artist)                      | A     | 0.721 [0.693, 0.746] | 0.718 [0.677, 0.747] | 0.176 [0.170, 0.183] | 0.850 [0.835, 0.863] | 0.852 [0.838, 0.866] |
| mert_ridge (artist, seed 0)                          | V     | 0.573 [0.536, 0.607] | 0.580 [0.526, 0.611] | 0.181 [0.174, 0.187] | 0.729 [0.704, 0.752] | 0.757 [0.733, 0.779] |
| mert_ridge (artist, seed 0)                          | A     | 0.758 [0.734, 0.780] | 0.760 [0.723, 0.779] | 0.164 [0.158, 0.170] | 0.862 [0.847, 0.876] | 0.870 [0.857, 0.883] |
| mert_ridge (random, seed 0)                          | V     | 0.591 [0.554, 0.625] | 0.592 [0.549, 0.634] | 0.177 [0.170, 0.184] | 0.743 [0.718, 0.766] | 0.769 [0.745, 0.791] |
| mert_ridge (random, seed 0)                          | A     | 0.765 [0.743, 0.787] | 0.754 [0.732, 0.789] | 0.162 [0.156, 0.168] | 0.867 [0.853, 0.880] | 0.875 [0.862, 0.887] |
| mert_ridge_homo (artist, seed 0)                     | V     | 0.573 [0.536, 0.607] | 0.580 [0.526, 0.611] | 0.181 [0.174, 0.187] | 0.729 [0.704, 0.752] | 0.757 [0.733, 0.779] |
| mert_ridge_homo (artist, seed 0)                     | A     | 0.758 [0.734, 0.780] | 0.760 [0.723, 0.779] | 0.164 [0.158, 0.170] | 0.862 [0.847, 0.876] | 0.870 [0.857, 0.883] |
| mert_ridge_homo (random, seed 0)                     | V     | 0.591 [0.554, 0.625] | 0.592 [0.549, 0.634] | 0.177 [0.170, 0.184] | 0.743 [0.718, 0.766] | 0.769 [0.745, 0.791] |
| mert_ridge_homo (random, seed 0)                     | A     | 0.765 [0.743, 0.787] | 0.754 [0.732, 0.789] | 0.162 [0.156, 0.168] | 0.867 [0.853, 0.880] | 0.875 [0.862, 0.887] |
| opensmile_deterministic_mlp_ens5 (artist)            | V     | 0.394 [0.342, 0.442] | 0.404 [0.322, 0.446] | 0.215 [0.206, 0.224] | 0.608 [0.573, 0.639] | 0.636 [0.601, 0.669] |
| opensmile_deterministic_mlp_ens5 (artist)            | A     | 0.705 [0.671, 0.735] | 0.691 [0.655, 0.729] | 0.181 [0.174, 0.189] | 0.833 [0.814, 0.850] | 0.840 [0.822, 0.858] |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     | 0.372 [0.319, 0.420] | 0.391 [0.294, 0.426] | 0.219 [0.210, 0.228] | 0.598 [0.564, 0.630] | 0.623 [0.588, 0.655] |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     | 0.677 [0.642, 0.708] | 0.664 [0.626, 0.706] | 0.190 [0.183, 0.197] | 0.820 [0.801, 0.837] | 0.825 [0.807, 0.843] |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     | 0.365 [0.306, 0.413] | 0.388 [0.287, 0.419] | 0.220 [0.211, 0.230] | 0.594 [0.558, 0.626] | 0.619 [0.582, 0.651] |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     | 0.676 [0.641, 0.707] | 0.671 [0.629, 0.708] | 0.190 [0.183, 0.198] | 0.819 [0.800, 0.837] | 0.825 [0.805, 0.843] |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     | 0.370 [0.314, 0.419] | 0.379 [0.292, 0.417] | 0.219 [0.210, 0.229] | 0.594 [0.559, 0.627] | 0.621 [0.584, 0.654] |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     | 0.676 [0.642, 0.708] | 0.666 [0.629, 0.705] | 0.190 [0.182, 0.197] | 0.817 [0.799, 0.836] | 0.824 [0.806, 0.842] |
| opensmile_hetero_b0_ens5 (artist)                    | V     | 0.390 [0.340, 0.435] | 0.404 [0.319, 0.435] | 0.216 [0.207, 0.225] | 0.587 [0.552, 0.619] | 0.628 [0.593, 0.661] |
| opensmile_hetero_b0_ens5 (artist)                    | A     | 0.685 [0.654, 0.714] | 0.682 [0.640, 0.713] | 0.187 [0.180, 0.195] | 0.817 [0.799, 0.835] | 0.828 [0.810, 0.845] |
| opensmile_hetero_stirn_ens5 (artist)                 | V     | 0.372 [0.318, 0.419] | 0.379 [0.301, 0.422] | 0.219 [0.210, 0.228] | 0.600 [0.565, 0.631] | 0.624 [0.589, 0.655] |
| opensmile_hetero_stirn_ens5 (artist)                 | A     | 0.671 [0.635, 0.704] | 0.665 [0.622, 0.702] | 0.191 [0.184, 0.199] | 0.816 [0.796, 0.835] | 0.822 [0.803, 0.841] |
| opensmile_ridge (artist, seed 0)                     | V     | 0.383 [0.340, 0.422] | 0.411 [0.323, 0.433] | 0.217 [0.209, 0.225] | 0.568 [0.534, 0.600] | 0.620 [0.588, 0.651] |
| opensmile_ridge (artist, seed 0)                     | A     | 0.676 [0.641, 0.708] | 0.678 [0.627, 0.714] | 0.190 [0.182, 0.198] | 0.811 [0.790, 0.829] | 0.823 [0.802, 0.842] |
| opensmile_ridge (random, seed 0)                     | V     | 0.396 [0.348, 0.438] | 0.388 [0.338, 0.440] | 0.215 [0.207, 0.223] | 0.580 [0.546, 0.612] | 0.630 [0.595, 0.663] |
| opensmile_ridge (random, seed 0)                     | A     | 0.677 [0.641, 0.711] | 0.683 [0.639, 0.715] | 0.190 [0.182, 0.198] | 0.810 [0.789, 0.830] | 0.823 [0.802, 0.844] |
| opensmile_ridge_homo (artist, seed 0)                | V     | 0.383 [0.340, 0.422] | 0.411 [0.323, 0.433] | 0.217 [0.209, 0.225] | 0.568 [0.534, 0.600] | 0.620 [0.588, 0.651] |
| opensmile_ridge_homo (artist, seed 0)                | A     | 0.676 [0.641, 0.708] | 0.678 [0.627, 0.714] | 0.190 [0.182, 0.198] | 0.811 [0.790, 0.829] | 0.823 [0.802, 0.842] |
| opensmile_ridge_homo (random, seed 0)                | V     | 0.396 [0.348, 0.438] | 0.388 [0.338, 0.440] | 0.215 [0.207, 0.223] | 0.580 [0.546, 0.612] | 0.630 [0.595, 0.663] |
| opensmile_ridge_homo (random, seed 0)                | A     | 0.677 [0.641, 0.711] | 0.683 [0.639, 0.715] | 0.190 [0.182, 0.198] | 0.810 [0.789, 0.830] | 0.823 [0.802, 0.844] |
| opensmile_svr (artist, seed 0)                       | V     | 0.394 [0.350, 0.436] | 0.405 [0.324, 0.434] | 0.215 [0.207, 0.224] | 0.572 [0.540, 0.603] | 0.628 [0.595, 0.661] |
| opensmile_svr (artist, seed 0)                       | A     | 0.699 [0.666, 0.728] | 0.689 [0.650, 0.729] | 0.183 [0.176, 0.191] | 0.825 [0.805, 0.843] | 0.836 [0.817, 0.853] |
| opensmile_svr (random, seed 0)                       | V     | 0.416 [0.370, 0.459] | 0.404 [0.356, 0.458] | 0.211 [0.204, 0.219] | 0.599 [0.566, 0.631] | 0.646 [0.611, 0.677] |
| opensmile_svr (random, seed 0)                       | A     | 0.699 [0.668, 0.728] | 0.706 [0.665, 0.732] | 0.183 [0.176, 0.191] | 0.824 [0.804, 0.841] | 0.836 [0.818, 0.853] |
| opensmile_svr_homo (artist, seed 0)                  | V     | 0.394 [0.350, 0.436] | 0.405 [0.324, 0.434] | 0.215 [0.207, 0.224] | 0.572 [0.540, 0.603] | 0.628 [0.595, 0.661] |
| opensmile_svr_homo (artist, seed 0)                  | A     | 0.699 [0.666, 0.728] | 0.689 [0.650, 0.729] | 0.183 [0.176, 0.191] | 0.825 [0.805, 0.843] | 0.836 [0.817, 0.853] |
| opensmile_svr_homo (random, seed 0)                  | V     | 0.416 [0.370, 0.459] | 0.404 [0.356, 0.458] | 0.211 [0.204, 0.219] | 0.599 [0.566, 0.631] | 0.646 [0.611, 0.677] |
| opensmile_svr_homo (random, seed 0)                  | A     | 0.699 [0.668, 0.728] | 0.706 [0.665, 0.732] | 0.183 [0.176, 0.191] | 0.824 [0.804, 0.841] | 0.836 [0.818, 0.853] |

## Calibration and ranking of σ (pooled OOF)

ENCE: Levi et al. 2022, 10 equal-count bins on σ̂; the reference is its value when the errors really are N(0, σ̂²), so an observed ENCE inside the reference range is what a perfectly calibrated σ̂ gives with this many clips. The ρ ceiling is the same simulation's Spearman ρ(σ̂, |e|). The partial ρ residualises ranks on the rank of |μ̂|.

| run                                                  | dim   | PICP68               | PICP95               | NLL                     | ENCE                 | ENCE if calibrated (mean, 95th pct)   | rho(sigma,abs_e)        | ceiling (sim.)        |   partial rho given abs_mu_hat |
|:-----------------------------------------------------|:------|:---------------------|:---------------------|:------------------------|:---------------------|:--------------------------------------|:------------------------|:----------------------|-------------------------------:|
| mert_deterministic_mlp_ens5 (artist)                 | V     | 0.530 [0.506, 0.553] | 0.839 [0.819, 0.858] | -0.132 [-0.209, -0.053] | 0.417 [0.359, 0.470] | 0.043, 0.061                          | 0.020 [-0.024, 0.065]   | 0.087 [0.040, 0.139]  |                          0.02  |
| mert_deterministic_mlp_ens5 (artist)                 | A     | 0.519 [0.495, 0.543] | 0.830 [0.810, 0.849] | -0.185 [-0.258, -0.106] | 0.432 [0.379, 0.484] | 0.042, 0.060                          | 0.008 [-0.040, 0.055]   | 0.096 [0.051, 0.143]  |                          0.005 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     | 0.526 [0.503, 0.549] | 0.842 [0.824, 0.861] | -0.107 [-0.181, -0.022] | 0.410 [0.354, 0.464] | 0.043, 0.060                          | 0.094 [0.044, 0.143]    | 0.105 [0.060, 0.151]  |                          0.095 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     | 0.518 [0.494, 0.541] | 0.837 [0.819, 0.854] | -0.169 [-0.238, -0.096] | 0.411 [0.361, 0.459] | 0.043, 0.059                          | 0.065 [0.014, 0.117]    | 0.113 [0.066, 0.156]  |                          0.065 |
| mert_hetero_b0.5_ens5 (artist)                       | V     | 0.665 [0.644, 0.688] | 0.939 [0.926, 0.952] | -0.269 [-0.312, -0.225] | 0.065 [0.045, 0.108] | 0.043, 0.060                          | 0.082 [0.035, 0.129]    | 0.134 [0.093, 0.179]  |                          0.082 |
| mert_hetero_b0.5_ens5 (artist)                       | A     | 0.682 [0.660, 0.705] | 0.946 [0.934, 0.957] | -0.326 [-0.365, -0.285] | 0.059 [0.046, 0.108] | 0.043, 0.061                          | 0.098 [0.050, 0.147]    | 0.132 [0.082, 0.178]  |                          0.098 |
| mert_hetero_b0_ens5 (artist)                         | V     | 0.690 [0.668, 0.711] | 0.950 [0.938, 0.961] | -0.286 [-0.327, -0.242] | 0.081 [0.065, 0.127] | 0.043, 0.060                          | 0.059 [0.010, 0.109]    | 0.157 [0.113, 0.203]  |                          0.059 |
| mert_hetero_b0_ens5 (artist)                         | A     | 0.704 [0.682, 0.725] | 0.958 [0.948, 0.967] | -0.345 [-0.379, -0.309] | 0.076 [0.058, 0.117] | 0.043, 0.061                          | 0.080 [0.028, 0.130]    | 0.152 [0.107, 0.200]  |                          0.081 |
| mert_hetero_stirn_ens5 (artist)                      | V     | 0.654 [0.632, 0.676] | 0.921 [0.909, 0.934] | -0.236 [-0.283, -0.186] | 0.100 [0.081, 0.150] | 0.042, 0.059                          | 0.013 [-0.038, 0.062]   | 0.107 [0.062, 0.153]  |                          0.014 |
| mert_hetero_stirn_ens5 (artist)                      | A     | 0.681 [0.660, 0.704] | 0.939 [0.928, 0.951] | -0.307 [-0.346, -0.266] | 0.069 [0.057, 0.119] | 0.043, 0.060                          | 0.052 [0.004, 0.101]    | 0.112 [0.065, 0.157]  |                          0.054 |
| mert_ridge_homo (artist, seed 0)                     | V     | 0.666 [0.644, 0.688] | 0.932 [0.919, 0.944] | -0.284 [-0.325, -0.241] | 0.094 [0.071, 0.138] | 0.043, 0.061                          | -0.035 [-0.080, 0.014]  | 0.050 [0.005, 0.097]  |                         -0.036 |
| mert_ridge_homo (artist, seed 0)                     | A     | 0.661 [0.636, 0.685] | 0.942 [0.930, 0.953] | -0.382 [-0.423, -0.340] | 0.074 [0.057, 0.127] | 0.043, 0.060                          | -0.008 [-0.058, 0.047]  | 0.043 [-0.005, 0.090] |                         -0.002 |
| mert_ridge_homo (random, seed 0)                     | V     | 0.682 [0.660, 0.704] | 0.940 [0.928, 0.952] | -0.309 [-0.349, -0.268] | 0.065 [0.055, 0.118] | 0.042, 0.061                          | 0.019 [-0.025, 0.063]   | 0.066 [0.020, 0.114]  |                          0.019 |
| mert_ridge_homo (random, seed 0)                     | A     | 0.665 [0.642, 0.686] | 0.942 [0.930, 0.953] | -0.400 [-0.439, -0.360] | 0.067 [0.050, 0.115] | 0.043, 0.061                          | -0.016 [-0.060, 0.028]  | 0.057 [0.009, 0.108]  |                         -0.014 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     | 0.524 [0.499, 0.549] | 0.842 [0.823, 0.860] | 0.058 [-0.026, 0.149]   | 0.423 [0.364, 0.481] | 0.043, 0.062                          | 0.002 [-0.051, 0.051]   | 0.088 [0.044, 0.135]  |                          0.003 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     | 0.521 [0.496, 0.546] | 0.847 [0.830, 0.864] | -0.150 [-0.224, -0.067] | 0.383 [0.327, 0.439] | 0.042, 0.061                          | 0.015 [-0.035, 0.064]   | 0.098 [0.052, 0.144]  |                          0.013 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     | 0.517 [0.492, 0.542] | 0.847 [0.827, 0.865] | 0.046 [-0.030, 0.129]   | 0.401 [0.342, 0.456] | 0.043, 0.060                          | 0.028 [-0.017, 0.075]   | 0.072 [0.025, 0.121]  |                          0.032 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     | 0.553 [0.529, 0.578] | 0.839 [0.822, 0.858] | -0.134 [-0.200, -0.065] | 0.357 [0.307, 0.405] | 0.043, 0.061                          | 0.080 [0.030, 0.127]    | 0.083 [0.038, 0.131]  |                          0.082 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     | 0.521 [0.495, 0.546] | 0.847 [0.828, 0.866] | 0.036 [-0.039, 0.118]   | 0.384 [0.328, 0.440] | 0.043, 0.061                          | 0.040 [-0.008, 0.091]   | 0.086 [0.037, 0.130]  |                          0.045 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     | 0.556 [0.532, 0.580] | 0.851 [0.835, 0.869] | -0.132 [-0.204, -0.054] | 0.344 [0.290, 0.398] | 0.044, 0.063                          | 0.038 [-0.011, 0.084]   | 0.093 [0.047, 0.142]  |                          0.04  |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     | 0.656 [0.631, 0.679] | 0.939 [0.928, 0.950] | -0.116 [-0.158, -0.072] | 0.055 [0.043, 0.102] | 0.043, 0.061                          | 0.169 [0.123, 0.217]    | 0.151 [0.106, 0.194]  |                          0.168 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     | 0.682 [0.659, 0.704] | 0.950 [0.940, 0.960] | -0.249 [-0.286, -0.214] | 0.062 [0.049, 0.104] | 0.043, 0.062                          | 0.114 [0.068, 0.161]    | 0.155 [0.110, 0.201]  |                          0.113 |
| opensmile_hetero_b0_ens5 (artist)                    | V     | 0.665 [0.640, 0.688] | 0.948 [0.937, 0.958] | -0.135 [-0.173, -0.095] | 0.054 [0.038, 0.091] | 0.043, 0.061                          | 0.167 [0.116, 0.216]    | 0.166 [0.122, 0.212]  |                          0.164 |
| opensmile_hetero_b0_ens5 (artist)                    | A     | 0.701 [0.679, 0.724] | 0.963 [0.953, 0.972] | -0.267 [-0.299, -0.236] | 0.078 [0.061, 0.118] | 0.043, 0.061                          | 0.143 [0.096, 0.191]    | 0.162 [0.116, 0.206]  |                          0.141 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     | 0.651 [0.627, 0.675] | 0.934 [0.922, 0.945] | -0.106 [-0.150, -0.058] | 0.086 [0.058, 0.127] | 0.043, 0.061                          | 0.141 [0.092, 0.189]    | 0.131 [0.084, 0.178]  |                          0.138 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     | 0.685 [0.663, 0.708] | 0.955 [0.945, 0.964] | -0.242 [-0.278, -0.205] | 0.056 [0.043, 0.096] | 0.043, 0.059                          | 0.074 [0.026, 0.121]    | 0.133 [0.089, 0.174]  |                          0.074 |
| opensmile_ridge_homo (artist, seed 0)                | V     | 0.672 [0.647, 0.696] | 0.948 [0.937, 0.959] | -0.107 [-0.148, -0.067] | 0.091 [0.058, 0.128] | 0.042, 0.059                          | 0.013 [-0.038, 0.068]   | 0.077 [0.032, 0.121]  |                          0.009 |
| opensmile_ridge_homo (artist, seed 0)                | A     | 0.683 [0.661, 0.707] | 0.950 [0.940, 0.960] | -0.234 [-0.277, -0.191] | 0.102 [0.077, 0.153] | 0.043, 0.060                          | -0.002 [-0.051, 0.047]  | 0.085 [0.039, 0.130]  |                         -0.002 |
| opensmile_ridge_homo (random, seed 0)                | V     | 0.677 [0.650, 0.700] | 0.948 [0.938, 0.959] | -0.117 [-0.156, -0.077] | 0.043 [0.043, 0.100] | 0.043, 0.060                          | 0.011 [-0.038, 0.058]   | 0.042 [-0.005, 0.087] |                          0.011 |
| opensmile_ridge_homo (random, seed 0)                | A     | 0.685 [0.663, 0.707] | 0.951 [0.941, 0.962] | -0.237 [-0.281, -0.188] | 0.079 [0.064, 0.129] | 0.043, 0.060                          | -0.062 [-0.110, -0.013] | 0.064 [0.018, 0.111]  |                         -0.062 |
| opensmile_svr_homo (artist, seed 0)                  | V     | 0.673 [0.650, 0.696] | 0.951 [0.940, 0.961] | -0.116 [-0.158, -0.075] | 0.062 [0.047, 0.112] | 0.042, 0.060                          | 0.036 [-0.016, 0.091]   | 0.073 [0.028, 0.116]  |                          0.035 |
| opensmile_svr_homo (artist, seed 0)                  | A     | 0.671 [0.648, 0.696] | 0.943 [0.932, 0.954] | -0.269 [-0.313, -0.221] | 0.103 [0.078, 0.152] | 0.043, 0.061                          | -0.022 [-0.068, 0.025]  | 0.083 [0.038, 0.127]  |                         -0.02  |
| opensmile_svr_homo (random, seed 0)                  | V     | 0.675 [0.652, 0.698] | 0.950 [0.939, 0.961] | -0.133 [-0.170, -0.093] | 0.047 [0.043, 0.102] | 0.043, 0.061                          | 0.003 [-0.047, 0.050]   | 0.037 [-0.010, 0.085] |                          0.005 |
| opensmile_svr_homo (random, seed 0)                  | A     | 0.678 [0.654, 0.700] | 0.950 [0.939, 0.960] | -0.275 [-0.316, -0.230] | 0.056 [0.048, 0.112] | 0.043, 0.061                          | -0.035 [-0.086, 0.014]  | 0.039 [-0.008, 0.087] |                         -0.029 |

### Coverage of central intervals μ̂ ± z·σ̂ (nominal level in the header)

| run                                                  | dim   |   0.1 |   0.2 |   0.3 |   0.4 |   0.5 |   0.6 |   0.68 |   0.7 |   0.8 |   0.9 |   0.95 |
|:-----------------------------------------------------|:------|------:|------:|------:|------:|------:|------:|-------:|------:|------:|------:|-------:|
| mert_deterministic_mlp_ens5 (artist)                 | V     | 0.075 | 0.146 | 0.231 | 0.312 | 0.379 | 0.466 |  0.530 | 0.545 | 0.637 | 0.760 |  0.839 |
| mert_deterministic_mlp_ens5 (artist)                 | A     | 0.065 | 0.144 | 0.214 | 0.297 | 0.374 | 0.443 |  0.519 | 0.537 | 0.641 | 0.757 |  0.830 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     | 0.072 | 0.158 | 0.237 | 0.308 | 0.390 | 0.452 |  0.526 | 0.546 | 0.649 | 0.761 |  0.842 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     | 0.065 | 0.140 | 0.224 | 0.292 | 0.370 | 0.446 |  0.518 | 0.534 | 0.631 | 0.760 |  0.837 |
| mert_hetero_b0.5_ens5 (artist)                       | V     | 0.111 | 0.198 | 0.303 | 0.404 | 0.491 | 0.591 |  0.665 | 0.688 | 0.787 | 0.889 |  0.939 |
| mert_hetero_b0.5_ens5 (artist)                       | A     | 0.103 | 0.197 | 0.295 | 0.393 | 0.489 | 0.602 |  0.682 | 0.703 | 0.803 | 0.901 |  0.946 |
| mert_hetero_b0_ens5 (artist)                         | V     | 0.111 | 0.212 | 0.317 | 0.419 | 0.506 | 0.606 |  0.690 | 0.710 | 0.806 | 0.905 |  0.950 |
| mert_hetero_b0_ens5 (artist)                         | A     | 0.098 | 0.188 | 0.301 | 0.411 | 0.520 | 0.612 |  0.704 | 0.722 | 0.829 | 0.909 |  0.958 |
| mert_hetero_stirn_ens5 (artist)                      | V     | 0.100 | 0.198 | 0.283 | 0.388 | 0.479 | 0.576 |  0.654 | 0.670 | 0.755 | 0.869 |  0.921 |
| mert_hetero_stirn_ens5 (artist)                      | A     | 0.090 | 0.193 | 0.301 | 0.396 | 0.495 | 0.599 |  0.681 | 0.701 | 0.791 | 0.884 |  0.939 |
| mert_ridge_homo (artist, seed 0)                     | V     | 0.088 | 0.181 | 0.269 | 0.382 | 0.478 | 0.579 |  0.666 | 0.685 | 0.780 | 0.880 |  0.932 |
| mert_ridge_homo (artist, seed 0)                     | A     | 0.100 | 0.201 | 0.297 | 0.394 | 0.490 | 0.583 |  0.661 | 0.680 | 0.783 | 0.883 |  0.942 |
| mert_ridge_homo (random, seed 0)                     | V     | 0.093 | 0.203 | 0.304 | 0.400 | 0.495 | 0.603 |  0.682 | 0.704 | 0.796 | 0.894 |  0.940 |
| mert_ridge_homo (random, seed 0)                     | A     | 0.094 | 0.183 | 0.282 | 0.388 | 0.490 | 0.585 |  0.665 | 0.682 | 0.791 | 0.892 |  0.942 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     | 0.064 | 0.139 | 0.214 | 0.290 | 0.376 | 0.454 |  0.524 | 0.545 | 0.646 | 0.770 |  0.842 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     | 0.077 | 0.140 | 0.214 | 0.278 | 0.366 | 0.455 |  0.521 | 0.544 | 0.646 | 0.775 |  0.847 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     | 0.071 | 0.149 | 0.227 | 0.295 | 0.368 | 0.453 |  0.517 | 0.537 | 0.650 | 0.766 |  0.847 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     | 0.075 | 0.156 | 0.217 | 0.304 | 0.379 | 0.472 |  0.553 | 0.567 | 0.658 | 0.766 |  0.839 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     | 0.078 | 0.159 | 0.237 | 0.297 | 0.373 | 0.454 |  0.521 | 0.544 | 0.646 | 0.772 |  0.847 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     | 0.068 | 0.155 | 0.222 | 0.300 | 0.389 | 0.479 |  0.556 | 0.575 | 0.662 | 0.773 |  0.851 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     | 0.093 | 0.182 | 0.283 | 0.374 | 0.473 | 0.570 |  0.656 | 0.675 | 0.784 | 0.889 |  0.939 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     | 0.097 | 0.193 | 0.283 | 0.385 | 0.493 | 0.606 |  0.682 | 0.696 | 0.800 | 0.907 |  0.950 |
| opensmile_hetero_b0_ens5 (artist)                    | V     | 0.088 | 0.187 | 0.290 | 0.387 | 0.492 | 0.576 |  0.665 | 0.680 | 0.795 | 0.903 |  0.948 |
| opensmile_hetero_b0_ens5 (artist)                    | A     | 0.101 | 0.197 | 0.298 | 0.406 | 0.511 | 0.618 |  0.701 | 0.716 | 0.817 | 0.919 |  0.963 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     | 0.092 | 0.194 | 0.280 | 0.368 | 0.464 | 0.560 |  0.651 | 0.667 | 0.771 | 0.881 |  0.934 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     | 0.095 | 0.196 | 0.308 | 0.407 | 0.506 | 0.611 |  0.685 | 0.704 | 0.796 | 0.902 |  0.955 |
| opensmile_ridge_homo (artist, seed 0)                | V     | 0.100 | 0.206 | 0.300 | 0.404 | 0.494 | 0.591 |  0.672 | 0.688 | 0.802 | 0.896 |  0.948 |
| opensmile_ridge_homo (artist, seed 0)                | A     | 0.090 | 0.190 | 0.296 | 0.397 | 0.494 | 0.597 |  0.683 | 0.703 | 0.800 | 0.902 |  0.950 |
| opensmile_ridge_homo (random, seed 0)                | V     | 0.101 | 0.199 | 0.300 | 0.399 | 0.500 | 0.600 |  0.677 | 0.704 | 0.802 | 0.904 |  0.948 |
| opensmile_ridge_homo (random, seed 0)                | A     | 0.102 | 0.199 | 0.298 | 0.388 | 0.500 | 0.608 |  0.685 | 0.704 | 0.799 | 0.899 |  0.951 |
| opensmile_svr_homo (artist, seed 0)                  | V     | 0.093 | 0.201 | 0.300 | 0.392 | 0.497 | 0.585 |  0.673 | 0.696 | 0.801 | 0.896 |  0.951 |
| opensmile_svr_homo (artist, seed 0)                  | A     | 0.096 | 0.201 | 0.294 | 0.386 | 0.491 | 0.582 |  0.671 | 0.695 | 0.795 | 0.892 |  0.943 |
| opensmile_svr_homo (random, seed 0)                  | V     | 0.108 | 0.203 | 0.310 | 0.407 | 0.503 | 0.601 |  0.675 | 0.696 | 0.793 | 0.898 |  0.950 |
| opensmile_svr_homo (random, seed 0)                  | A     | 0.090 | 0.188 | 0.295 | 0.389 | 0.494 | 0.592 |  0.678 | 0.700 | 0.802 | 0.893 |  0.950 |

### z-scores and selective risk

z = (y − μ̂)/σ̂; a calibrated Gaussian gives mean 0, variance 1, P(|z|>2) = 0.046, P(|z|>3) = 0.003. AURC: mean squared error of the retained clips, averaged over all coverages, keeping the clips with the smallest score first; the |μ̂| ordering (distance from the scale centre) is the C7 comparison, oracle orders by the true error, random equals the overall MSE.

| run                                                  | dim   |   z_mean |   z_var |   P(abs(z)>2) |   P(abs(z)>3) | AURC sigma           | AURC abs_mu_hat      |   AURC oracle |   AURC random |
|:-----------------------------------------------------|:------|---------:|--------:|--------------:|--------------:|:---------------------|:---------------------|--------------:|--------------:|
| mert_deterministic_mlp_ens5 (artist)                 | V     |  -0.0423 |  2.0210 |        0.1525 |        0.0356 | 0.031 [0.028, 0.034] | 0.034 [0.031, 0.037] |        0.0072 |        0.0326 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |  -0.0253 |  2.0680 |        0.1588 |        0.0407 | 0.028 [0.025, 0.030] | 0.032 [0.028, 0.036] |        0.0065 |        0.0285 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |  -0.0163 |  2.0026 |        0.1514 |        0.0356 | 0.032 [0.028, 0.035] | 0.035 [0.031, 0.038] |        0.0077 |        0.0353 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |  -0.0262 |  2.0036 |        0.1594 |        0.0304 | 0.029 [0.026, 0.032] | 0.033 [0.030, 0.037] |        0.0071 |        0.0309 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |  -0.0068 |  1.0874 |        0.0539 |        0.0063 | 0.029 [0.027, 0.033] | 0.034 [0.031, 0.038] |        0.0075 |        0.0344 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |   0.0017 |  1.0401 |        0.0499 |        0.0046 | 0.027 [0.024, 0.030] | 0.032 [0.029, 0.035] |        0.0070 |        0.0305 |
| mert_hetero_b0_ens5 (artist)                         | V     |  -0.0343 |  1.0134 |        0.0453 |        0.0046 | 0.031 [0.027, 0.035] | 0.033 [0.030, 0.037] |        0.0072 |        0.0328 |
| mert_hetero_b0_ens5 (artist)                         | A     |  -0.0199 |  0.9465 |        0.0367 |        0.0046 | 0.026 [0.024, 0.028] | 0.033 [0.029, 0.037] |        0.0068 |        0.0292 |
| mert_hetero_stirn_ens5 (artist)                      | V     |  -0.0442 |  1.2223 |        0.0734 |        0.0086 | 0.035 [0.030, 0.039] | 0.035 [0.032, 0.038] |        0.0077 |        0.0355 |
| mert_hetero_stirn_ens5 (artist)                      | A     |  -0.0190 |  1.0858 |        0.0579 |        0.0069 | 0.031 [0.028, 0.034] | 0.034 [0.030, 0.038] |        0.0070 |        0.0311 |
| mert_ridge_homo (artist, seed 0)                     | V     |  -0.0034 |  1.1341 |        0.0625 |        0.0075 | 0.034 [0.031, 0.038] | 0.034 [0.031, 0.037] |        0.0076 |        0.0326 |
| mert_ridge_homo (artist, seed 0)                     | A     |   0.0001 |  1.0936 |        0.0533 |        0.0052 | 0.029 [0.025, 0.032] | 0.030 [0.027, 0.033] |        0.0062 |        0.0270 |
| mert_ridge_homo (random, seed 0)                     | V     |  -0.0125 |  1.0618 |        0.0550 |        0.0034 | 0.031 [0.028, 0.034] | 0.034 [0.031, 0.038] |        0.0070 |        0.0313 |
| mert_ridge_homo (random, seed 0)                     | A     |   0.0051 |  1.0687 |        0.0528 |        0.0046 | 0.026 [0.024, 0.029] | 0.030 [0.027, 0.033] |        0.0061 |        0.0262 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |  -0.0184 |  2.0510 |        0.1462 |        0.0338 | 0.047 [0.042, 0.054] | 0.046 [0.042, 0.050] |        0.0104 |        0.0463 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |  -0.0009 |  1.9257 |        0.1433 |        0.0292 | 0.031 [0.029, 0.034] | 0.035 [0.032, 0.038] |        0.0077 |        0.0329 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |  -0.0124 |  1.9679 |        0.1474 |        0.0304 | 0.046 [0.042, 0.051] | 0.049 [0.044, 0.054] |        0.0109 |        0.0480 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |  -0.0240 |  1.8486 |        0.1514 |        0.0264 | 0.032 [0.029, 0.035] | 0.037 [0.033, 0.040] |        0.0082 |        0.0360 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |  -0.0209 |  1.9271 |        0.1422 |        0.0298 | 0.047 [0.042, 0.053] | 0.048 [0.043, 0.053] |        0.0110 |        0.0485 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |  -0.0181 |  1.8249 |        0.1399 |        0.0247 | 0.033 [0.030, 0.037] | 0.037 [0.033, 0.040] |        0.0082 |        0.0361 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |  -0.0252 |  1.1128 |        0.0545 |        0.0063 | 0.037 [0.034, 0.040] | 0.047 [0.042, 0.052] |        0.0109 |        0.0482 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |  -0.0136 |  1.0036 |        0.0459 |        0.0017 | 0.031 [0.028, 0.033] | 0.036 [0.033, 0.039] |        0.0085 |        0.0361 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |   0.0086 |  1.0377 |        0.0493 |        0.0034 | 0.036 [0.033, 0.039] | 0.047 [0.043, 0.052] |        0.0107 |        0.0466 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |  -0.0017 |  0.9105 |        0.0344 |        0.0006 | 0.029 [0.026, 0.031] | 0.037 [0.033, 0.040] |        0.0083 |        0.0351 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |  -0.0022 |  1.1653 |        0.0608 |        0.0069 | 0.039 [0.036, 0.043] | 0.049 [0.044, 0.054] |        0.0109 |        0.0480 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |  -0.0435 |  0.9844 |        0.0424 |        0.0034 | 0.031 [0.029, 0.034] | 0.036 [0.033, 0.039] |        0.0084 |        0.0366 |
| opensmile_ridge_homo (artist, seed 0)                | V     |  -0.0127 |  1.0421 |        0.0470 |        0.0040 | 0.047 [0.042, 0.052] | 0.048 [0.044, 0.053] |        0.0108 |        0.0472 |
| opensmile_ridge_homo (artist, seed 0)                | A     |  -0.0203 |  1.0540 |        0.0470 |        0.0069 | 0.037 [0.033, 0.042] | 0.037 [0.033, 0.041] |        0.0082 |        0.0361 |
| opensmile_ridge_homo (random, seed 0)                | V     |  -0.0060 |  1.0241 |        0.0487 |        0.0069 | 0.048 [0.043, 0.052] | 0.047 [0.043, 0.052] |        0.0105 |        0.0462 |
| opensmile_ridge_homo (random, seed 0)                | A     |  -0.0102 |  1.0439 |        0.0459 |        0.0057 | 0.039 [0.035, 0.043] | 0.037 [0.034, 0.041] |        0.0081 |        0.0360 |
| opensmile_svr_homo (artist, seed 0)                  | V     |  -0.0150 |  1.0480 |        0.0459 |        0.0063 | 0.045 [0.040, 0.050] | 0.050 [0.045, 0.054] |        0.0106 |        0.0463 |
| opensmile_svr_homo (artist, seed 0)                  | A     |   0.0070 |  1.0762 |        0.0510 |        0.0069 | 0.034 [0.031, 0.038] | 0.037 [0.033, 0.041] |        0.0077 |        0.0336 |
| opensmile_svr_homo (random, seed 0)                  | V     |  -0.0117 |  1.0386 |        0.0447 |        0.0063 | 0.047 [0.042, 0.052] | 0.047 [0.043, 0.052] |        0.0100 |        0.0447 |
| opensmile_svr_homo (random, seed 0)                  | A     |  -0.0074 |  1.0420 |        0.0459 |        0.0023 | 0.036 [0.031, 0.042] | 0.036 [0.033, 0.040] |        0.0078 |        0.0335 |

### Reliability bins (RMV = root mean σ̂², per bin)

| run                                                  | dim   |   bin |   n |   RMV |   RMSE |
|:-----------------------------------------------------|:------|------:|----:|------:|-------:|
| mert_deterministic_mlp_ens5 (artist)                 | V     |     1 | 175 | 0.112 |  0.171 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     2 | 175 | 0.116 |  0.178 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     3 | 175 | 0.120 |  0.175 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     4 | 175 | 0.123 |  0.163 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     5 | 174 | 0.126 |  0.183 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     6 | 174 | 0.128 |  0.204 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     7 | 174 | 0.130 |  0.179 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     8 | 174 | 0.133 |  0.180 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |     9 | 174 | 0.138 |  0.178 |
| mert_deterministic_mlp_ens5 (artist)                 | V     |    10 | 174 | 0.150 |  0.193 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     1 | 175 | 0.101 |  0.160 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     2 | 175 | 0.107 |  0.166 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     3 | 175 | 0.111 |  0.173 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     4 | 175 | 0.114 |  0.170 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     5 | 174 | 0.117 |  0.166 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     6 | 174 | 0.119 |  0.175 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     7 | 174 | 0.121 |  0.160 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     8 | 174 | 0.124 |  0.167 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |     9 | 174 | 0.129 |  0.182 |
| mert_deterministic_mlp_ens5 (artist)                 | A     |    10 | 174 | 0.142 |  0.168 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     1 | 175 | 0.117 |  0.180 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     2 | 175 | 0.120 |  0.184 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     3 | 175 | 0.122 |  0.168 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     4 | 175 | 0.125 |  0.168 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     5 | 174 | 0.127 |  0.175 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     6 | 174 | 0.130 |  0.184 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     7 | 174 | 0.134 |  0.179 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     8 | 174 | 0.138 |  0.199 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |     9 | 174 | 0.145 |  0.192 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | V     |    10 | 174 | 0.171 |  0.241 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     1 | 175 | 0.109 |  0.171 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     2 | 175 | 0.112 |  0.174 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     3 | 175 | 0.114 |  0.157 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     4 | 175 | 0.116 |  0.175 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     5 | 174 | 0.119 |  0.163 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     6 | 174 | 0.122 |  0.176 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     7 | 174 | 0.126 |  0.169 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     8 | 174 | 0.130 |  0.178 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |     9 | 174 | 0.137 |  0.174 |
| mert_deterministic_mlp_hinit_ens5 (artist)           | A     |    10 | 174 | 0.163 |  0.215 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     1 | 175 | 0.144 |  0.158 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     2 | 175 | 0.156 |  0.157 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     3 | 175 | 0.163 |  0.191 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     4 | 175 | 0.168 |  0.180 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     5 | 174 | 0.173 |  0.168 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     6 | 174 | 0.178 |  0.185 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     7 | 174 | 0.184 |  0.203 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     8 | 174 | 0.191 |  0.178 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |     9 | 174 | 0.202 |  0.204 |
| mert_hetero_b0.5_ens5 (artist)                       | V     |    10 | 174 | 0.228 |  0.220 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     1 | 175 | 0.141 |  0.155 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     2 | 175 | 0.151 |  0.165 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     3 | 175 | 0.157 |  0.167 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     4 | 175 | 0.162 |  0.173 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     5 | 174 | 0.167 |  0.173 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     6 | 174 | 0.171 |  0.168 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     7 | 174 | 0.177 |  0.166 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     8 | 174 | 0.184 |  0.183 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |     9 | 174 | 0.194 |  0.198 |
| mert_hetero_b0.5_ens5 (artist)                       | A     |    10 | 174 | 0.223 |  0.195 |
| mert_hetero_b0_ens5 (artist)                         | V     |     1 | 175 | 0.142 |  0.180 |
| mert_hetero_b0_ens5 (artist)                         | V     |     2 | 175 | 0.156 |  0.175 |
| mert_hetero_b0_ens5 (artist)                         | V     |     3 | 175 | 0.163 |  0.160 |
| mert_hetero_b0_ens5 (artist)                         | V     |     4 | 175 | 0.169 |  0.168 |
| mert_hetero_b0_ens5 (artist)                         | V     |     5 | 174 | 0.176 |  0.178 |
| mert_hetero_b0_ens5 (artist)                         | V     |     6 | 174 | 0.182 |  0.165 |
| mert_hetero_b0_ens5 (artist)                         | V     |     7 | 174 | 0.190 |  0.187 |
| mert_hetero_b0_ens5 (artist)                         | V     |     8 | 174 | 0.199 |  0.182 |
| mert_hetero_b0_ens5 (artist)                         | V     |     9 | 174 | 0.210 |  0.179 |
| mert_hetero_b0_ens5 (artist)                         | V     |    10 | 174 | 0.240 |  0.228 |
| mert_hetero_b0_ens5 (artist)                         | A     |     1 | 175 | 0.140 |  0.154 |
| mert_hetero_b0_ens5 (artist)                         | A     |     2 | 175 | 0.152 |  0.171 |
| mert_hetero_b0_ens5 (artist)                         | A     |     3 | 175 | 0.159 |  0.149 |
| mert_hetero_b0_ens5 (artist)                         | A     |     4 | 175 | 0.165 |  0.162 |
| mert_hetero_b0_ens5 (artist)                         | A     |     5 | 174 | 0.171 |  0.165 |
| mert_hetero_b0_ens5 (artist)                         | A     |     6 | 174 | 0.177 |  0.173 |
| mert_hetero_b0_ens5 (artist)                         | A     |     7 | 174 | 0.184 |  0.177 |
| mert_hetero_b0_ens5 (artist)                         | A     |     8 | 174 | 0.192 |  0.178 |
| mert_hetero_b0_ens5 (artist)                         | A     |     9 | 174 | 0.204 |  0.180 |
| mert_hetero_b0_ens5 (artist)                         | A     |    10 | 174 | 0.237 |  0.196 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     1 | 175 | 0.145 |  0.180 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     2 | 175 | 0.155 |  0.201 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     3 | 175 | 0.160 |  0.175 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     4 | 175 | 0.164 |  0.167 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     5 | 174 | 0.168 |  0.194 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     6 | 174 | 0.172 |  0.177 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     7 | 174 | 0.177 |  0.190 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     8 | 174 | 0.182 |  0.188 |
| mert_hetero_stirn_ens5 (artist)                      | V     |     9 | 174 | 0.190 |  0.193 |
| mert_hetero_stirn_ens5 (artist)                      | V     |    10 | 174 | 0.207 |  0.214 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     1 | 175 | 0.143 |  0.187 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     2 | 175 | 0.153 |  0.172 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     3 | 175 | 0.159 |  0.163 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     4 | 175 | 0.163 |  0.160 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     5 | 174 | 0.168 |  0.173 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     6 | 174 | 0.172 |  0.167 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     7 | 174 | 0.177 |  0.182 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     8 | 174 | 0.183 |  0.177 |
| mert_hetero_stirn_ens5 (artist)                      | A     |     9 | 174 | 0.190 |  0.186 |
| mert_hetero_stirn_ens5 (artist)                      | A     |    10 | 174 | 0.208 |  0.194 |
| mert_ridge_homo (artist, seed 0)                     | V     |     1 | 175 | 0.161 |  0.185 |
| mert_ridge_homo (artist, seed 0)                     | V     |     2 | 175 | 0.163 |  0.174 |
| mert_ridge_homo (artist, seed 0)                     | V     |     3 | 175 | 0.164 |  0.188 |
| mert_ridge_homo (artist, seed 0)                     | V     |     4 | 175 | 0.166 |  0.198 |
| mert_ridge_homo (artist, seed 0)                     | V     |     5 | 174 | 0.169 |  0.193 |
| mert_ridge_homo (artist, seed 0)                     | V     |     6 | 174 | 0.169 |  0.173 |
| mert_ridge_homo (artist, seed 0)                     | V     |     7 | 174 | 0.170 |  0.178 |
| mert_ridge_homo (artist, seed 0)                     | V     |     8 | 174 | 0.173 |  0.163 |
| mert_ridge_homo (artist, seed 0)                     | V     |     9 | 174 | 0.181 |  0.176 |
| mert_ridge_homo (artist, seed 0)                     | V     |    10 | 174 | 0.191 |  0.175 |
| mert_ridge_homo (artist, seed 0)                     | A     |     1 | 175 | 0.151 |  0.177 |
| mert_ridge_homo (artist, seed 0)                     | A     |     2 | 175 | 0.151 |  0.174 |
| mert_ridge_homo (artist, seed 0)                     | A     |     3 | 175 | 0.151 |  0.155 |
| mert_ridge_homo (artist, seed 0)                     | A     |     4 | 175 | 0.153 |  0.147 |
| mert_ridge_homo (artist, seed 0)                     | A     |     5 | 174 | 0.157 |  0.180 |
| mert_ridge_homo (artist, seed 0)                     | A     |     6 | 174 | 0.158 |  0.162 |
| mert_ridge_homo (artist, seed 0)                     | A     |     7 | 174 | 0.161 |  0.162 |
| mert_ridge_homo (artist, seed 0)                     | A     |     8 | 174 | 0.162 |  0.167 |
| mert_ridge_homo (artist, seed 0)                     | A     |     9 | 174 | 0.163 |  0.161 |
| mert_ridge_homo (artist, seed 0)                     | A     |    10 | 174 | 0.173 |  0.153 |
| mert_ridge_homo (random, seed 0)                     | V     |     1 | 175 | 0.157 |  0.176 |
| mert_ridge_homo (random, seed 0)                     | V     |     2 | 175 | 0.160 |  0.167 |
| mert_ridge_homo (random, seed 0)                     | V     |     3 | 175 | 0.167 |  0.164 |
| mert_ridge_homo (random, seed 0)                     | V     |     4 | 175 | 0.168 |  0.184 |
| mert_ridge_homo (random, seed 0)                     | V     |     5 | 174 | 0.171 |  0.173 |
| mert_ridge_homo (random, seed 0)                     | V     |     6 | 174 | 0.171 |  0.175 |
| mert_ridge_homo (random, seed 0)                     | V     |     7 | 174 | 0.176 |  0.203 |
| mert_ridge_homo (random, seed 0)                     | V     |     8 | 174 | 0.178 |  0.178 |
| mert_ridge_homo (random, seed 0)                     | V     |     9 | 174 | 0.180 |  0.181 |
| mert_ridge_homo (random, seed 0)                     | V     |    10 | 174 | 0.198 |  0.163 |
| mert_ridge_homo (random, seed 0)                     | A     |     1 | 175 | 0.146 |  0.151 |
| mert_ridge_homo (random, seed 0)                     | A     |     2 | 175 | 0.146 |  0.159 |
| mert_ridge_homo (random, seed 0)                     | A     |     3 | 175 | 0.150 |  0.170 |
| mert_ridge_homo (random, seed 0)                     | A     |     4 | 175 | 0.152 |  0.174 |
| mert_ridge_homo (random, seed 0)                     | A     |     5 | 174 | 0.153 |  0.148 |
| mert_ridge_homo (random, seed 0)                     | A     |     6 | 174 | 0.158 |  0.171 |
| mert_ridge_homo (random, seed 0)                     | A     |     7 | 174 | 0.162 |  0.157 |
| mert_ridge_homo (random, seed 0)                     | A     |     8 | 174 | 0.165 |  0.148 |
| mert_ridge_homo (random, seed 0)                     | A     |     9 | 174 | 0.168 |  0.165 |
| mert_ridge_homo (random, seed 0)                     | A     |    10 | 174 | 0.170 |  0.170 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     1 | 175 | 0.129 |  0.223 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     2 | 175 | 0.139 |  0.213 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     3 | 175 | 0.144 |  0.225 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     4 | 175 | 0.148 |  0.210 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     5 | 174 | 0.151 |  0.220 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     6 | 174 | 0.154 |  0.203 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     7 | 174 | 0.157 |  0.222 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     8 | 174 | 0.160 |  0.217 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |     9 | 174 | 0.164 |  0.206 |
| opensmile_deterministic_mlp_ens5 (artist)            | V     |    10 | 174 | 0.175 |  0.209 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     1 | 175 | 0.112 |  0.171 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     2 | 175 | 0.119 |  0.174 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     3 | 175 | 0.124 |  0.166 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     4 | 175 | 0.127 |  0.179 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     5 | 174 | 0.130 |  0.190 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     6 | 174 | 0.132 |  0.180 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     7 | 174 | 0.135 |  0.204 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     8 | 174 | 0.139 |  0.186 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |     9 | 174 | 0.144 |  0.181 |
| opensmile_deterministic_mlp_ens5 (artist)            | A     |    10 | 174 | 0.156 |  0.181 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     1 | 175 | 0.144 |  0.210 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     2 | 175 | 0.147 |  0.212 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     3 | 175 | 0.149 |  0.222 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     4 | 175 | 0.150 |  0.223 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     5 | 174 | 0.152 |  0.220 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     6 | 174 | 0.154 |  0.206 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     7 | 174 | 0.157 |  0.218 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     8 | 174 | 0.161 |  0.212 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |     9 | 174 | 0.167 |  0.227 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | V     |    10 | 174 | 0.187 |  0.238 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     1 | 175 | 0.125 |  0.174 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     2 | 175 | 0.129 |  0.180 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     3 | 175 | 0.131 |  0.171 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     4 | 175 | 0.133 |  0.172 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     5 | 174 | 0.135 |  0.196 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     6 | 174 | 0.137 |  0.178 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     7 | 174 | 0.140 |  0.193 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     8 | 174 | 0.144 |  0.198 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |     9 | 174 | 0.149 |  0.191 |
| opensmile_deterministic_mlp_hinit_clip_ens5 (artist) | A     |    10 | 174 | 0.169 |  0.238 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     1 | 175 | 0.140 |  0.224 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     2 | 175 | 0.146 |  0.217 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     3 | 175 | 0.150 |  0.201 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     4 | 175 | 0.153 |  0.200 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     5 | 174 | 0.155 |  0.211 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     6 | 174 | 0.157 |  0.220 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     7 | 174 | 0.160 |  0.234 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     8 | 174 | 0.163 |  0.200 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |     9 | 174 | 0.169 |  0.204 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | V     |    10 | 174 | 0.193 |  0.280 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     1 | 175 | 0.124 |  0.174 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     2 | 175 | 0.128 |  0.184 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     3 | 175 | 0.131 |  0.194 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     4 | 175 | 0.134 |  0.183 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     5 | 174 | 0.138 |  0.208 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     6 | 174 | 0.140 |  0.182 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     7 | 174 | 0.142 |  0.182 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     8 | 174 | 0.146 |  0.180 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |     9 | 174 | 0.152 |  0.178 |
| opensmile_deterministic_mlp_hinit_ens5 (artist)      | A     |    10 | 174 | 0.179 |  0.229 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     1 | 175 | 0.159 |  0.180 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     2 | 175 | 0.176 |  0.181 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     3 | 175 | 0.185 |  0.199 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     4 | 175 | 0.193 |  0.193 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     5 | 174 | 0.200 |  0.208 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     6 | 174 | 0.208 |  0.211 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     7 | 174 | 0.216 |  0.214 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     8 | 174 | 0.225 |  0.244 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |     9 | 174 | 0.236 |  0.252 |
| opensmile_hetero_b0.5_ens5 (artist)                  | V     |    10 | 174 | 0.262 |  0.287 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     1 | 175 | 0.144 |  0.167 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     2 | 175 | 0.161 |  0.168 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     3 | 175 | 0.171 |  0.179 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     4 | 175 | 0.179 |  0.184 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     5 | 174 | 0.186 |  0.180 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     6 | 174 | 0.193 |  0.184 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     7 | 174 | 0.200 |  0.169 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     8 | 174 | 0.208 |  0.190 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |     9 | 174 | 0.219 |  0.218 |
| opensmile_hetero_b0.5_ens5 (artist)                  | A     |    10 | 174 | 0.243 |  0.247 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     1 | 175 | 0.159 |  0.172 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     2 | 175 | 0.177 |  0.201 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     3 | 175 | 0.187 |  0.181 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     4 | 175 | 0.196 |  0.189 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     5 | 174 | 0.203 |  0.192 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     6 | 174 | 0.211 |  0.208 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     7 | 174 | 0.220 |  0.234 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     8 | 174 | 0.231 |  0.224 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |     9 | 174 | 0.245 |  0.238 |
| opensmile_hetero_b0_ens5 (artist)                    | V     |    10 | 174 | 0.277 |  0.294 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     1 | 175 | 0.147 |  0.167 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     2 | 175 | 0.165 |  0.149 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     3 | 175 | 0.175 |  0.150 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     4 | 175 | 0.184 |  0.183 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     5 | 174 | 0.191 |  0.179 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     6 | 174 | 0.198 |  0.180 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     7 | 174 | 0.206 |  0.195 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     8 | 174 | 0.216 |  0.207 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |     9 | 174 | 0.226 |  0.215 |
| opensmile_hetero_b0_ens5 (artist)                    | A     |    10 | 174 | 0.256 |  0.230 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     1 | 175 | 0.161 |  0.200 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     2 | 175 | 0.176 |  0.174 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     3 | 175 | 0.185 |  0.193 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     4 | 175 | 0.192 |  0.183 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     5 | 174 | 0.198 |  0.214 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     6 | 174 | 0.204 |  0.214 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     7 | 174 | 0.210 |  0.241 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     8 | 174 | 0.218 |  0.232 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |     9 | 174 | 0.228 |  0.247 |
| opensmile_hetero_stirn_ens5 (artist)                 | V     |    10 | 174 | 0.250 |  0.274 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     1 | 175 | 0.152 |  0.170 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     2 | 175 | 0.168 |  0.174 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     3 | 175 | 0.177 |  0.182 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     4 | 175 | 0.184 |  0.169 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     5 | 174 | 0.190 |  0.188 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     6 | 174 | 0.196 |  0.173 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     7 | 174 | 0.202 |  0.212 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     8 | 174 | 0.209 |  0.205 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |     9 | 174 | 0.218 |  0.209 |
| opensmile_hetero_stirn_ens5 (artist)                 | A     |    10 | 174 | 0.237 |  0.224 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     1 | 175 | 0.194 |  0.226 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     2 | 175 | 0.196 |  0.188 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     3 | 175 | 0.198 |  0.208 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     4 | 175 | 0.201 |  0.227 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     5 | 174 | 0.211 |  0.198 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     6 | 174 | 0.218 |  0.236 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     7 | 174 | 0.221 |  0.221 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     8 | 174 | 0.226 |  0.189 |
| opensmile_ridge_homo (artist, seed 0)                | V     |     9 | 174 | 0.234 |  0.260 |
| opensmile_ridge_homo (artist, seed 0)                | V     |    10 | 174 | 0.235 |  0.209 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     1 | 175 | 0.166 |  0.181 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     2 | 175 | 0.174 |  0.216 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     3 | 175 | 0.175 |  0.175 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     4 | 175 | 0.176 |  0.207 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     5 | 174 | 0.178 |  0.180 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     6 | 174 | 0.187 |  0.208 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     7 | 174 | 0.193 |  0.188 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     8 | 174 | 0.197 |  0.176 |
| opensmile_ridge_homo (artist, seed 0)                | A     |     9 | 174 | 0.210 |  0.187 |
| opensmile_ridge_homo (artist, seed 0)                | A     |    10 | 174 | 0.213 |  0.178 |
| opensmile_ridge_homo (random, seed 0)                | V     |     1 | 175 | 0.199 |  0.218 |
| opensmile_ridge_homo (random, seed 0)                | V     |     2 | 175 | 0.201 |  0.214 |
| opensmile_ridge_homo (random, seed 0)                | V     |     3 | 175 | 0.208 |  0.222 |
| opensmile_ridge_homo (random, seed 0)                | V     |     4 | 175 | 0.209 |  0.206 |
| opensmile_ridge_homo (random, seed 0)                | V     |     5 | 174 | 0.213 |  0.209 |
| opensmile_ridge_homo (random, seed 0)                | V     |     6 | 174 | 0.214 |  0.219 |
| opensmile_ridge_homo (random, seed 0)                | V     |     7 | 174 | 0.220 |  0.201 |
| opensmile_ridge_homo (random, seed 0)                | V     |     8 | 174 | 0.220 |  0.220 |
| opensmile_ridge_homo (random, seed 0)                | V     |     9 | 174 | 0.220 |  0.224 |
| opensmile_ridge_homo (random, seed 0)                | V     |    10 | 174 | 0.225 |  0.214 |
| opensmile_ridge_homo (random, seed 0)                | A     |     1 | 175 | 0.168 |  0.201 |
| opensmile_ridge_homo (random, seed 0)                | A     |     2 | 175 | 0.177 |  0.199 |
| opensmile_ridge_homo (random, seed 0)                | A     |     3 | 175 | 0.180 |  0.189 |
| opensmile_ridge_homo (random, seed 0)                | A     |     4 | 175 | 0.181 |  0.182 |
| opensmile_ridge_homo (random, seed 0)                | A     |     5 | 174 | 0.183 |  0.186 |
| opensmile_ridge_homo (random, seed 0)                | A     |     6 | 174 | 0.187 |  0.203 |
| opensmile_ridge_homo (random, seed 0)                | A     |     7 | 174 | 0.195 |  0.182 |
| opensmile_ridge_homo (random, seed 0)                | A     |     8 | 174 | 0.197 |  0.175 |
| opensmile_ridge_homo (random, seed 0)                | A     |     9 | 174 | 0.200 |  0.196 |
| opensmile_ridge_homo (random, seed 0)                | A     |    10 | 174 | 0.204 |  0.180 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     1 | 175 | 0.191 |  0.198 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     2 | 175 | 0.197 |  0.203 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     3 | 175 | 0.197 |  0.232 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     4 | 175 | 0.197 |  0.200 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     5 | 174 | 0.209 |  0.219 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     6 | 174 | 0.217 |  0.192 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     7 | 174 | 0.219 |  0.238 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     8 | 174 | 0.219 |  0.221 |
| opensmile_svr_homo (artist, seed 0)                  | V     |     9 | 174 | 0.229 |  0.217 |
| opensmile_svr_homo (artist, seed 0)                  | V     |    10 | 174 | 0.235 |  0.225 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     1 | 175 | 0.164 |  0.178 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     2 | 175 | 0.165 |  0.185 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     3 | 175 | 0.166 |  0.197 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     4 | 175 | 0.168 |  0.191 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     5 | 174 | 0.173 |  0.196 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     6 | 174 | 0.177 |  0.178 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     7 | 174 | 0.181 |  0.172 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     8 | 174 | 0.191 |  0.180 |
| opensmile_svr_homo (artist, seed 0)                  | A     |     9 | 174 | 0.193 |  0.166 |
| opensmile_svr_homo (artist, seed 0)                  | A     |    10 | 174 | 0.209 |  0.187 |
| opensmile_svr_homo (random, seed 0)                  | V     |     1 | 175 | 0.192 |  0.216 |
| opensmile_svr_homo (random, seed 0)                  | V     |     2 | 175 | 0.197 |  0.212 |
| opensmile_svr_homo (random, seed 0)                  | V     |     3 | 175 | 0.205 |  0.206 |
| opensmile_svr_homo (random, seed 0)                  | V     |     4 | 175 | 0.209 |  0.216 |
| opensmile_svr_homo (random, seed 0)                  | V     |     5 | 174 | 0.209 |  0.215 |
| opensmile_svr_homo (random, seed 0)                  | V     |     6 | 174 | 0.211 |  0.217 |
| opensmile_svr_homo (random, seed 0)                  | V     |     7 | 174 | 0.213 |  0.212 |
| opensmile_svr_homo (random, seed 0)                  | V     |     8 | 174 | 0.213 |  0.190 |
| opensmile_svr_homo (random, seed 0)                  | V     |     9 | 174 | 0.214 |  0.220 |
| opensmile_svr_homo (random, seed 0)                  | V     |    10 | 174 | 0.217 |  0.208 |
| opensmile_svr_homo (random, seed 0)                  | A     |     1 | 175 | 0.169 |  0.189 |
| opensmile_svr_homo (random, seed 0)                  | A     |     2 | 175 | 0.175 |  0.188 |
| opensmile_svr_homo (random, seed 0)                  | A     |     3 | 175 | 0.176 |  0.177 |
| opensmile_svr_homo (random, seed 0)                  | A     |     4 | 175 | 0.177 |  0.181 |
| opensmile_svr_homo (random, seed 0)                  | A     |     5 | 174 | 0.178 |  0.197 |
| opensmile_svr_homo (random, seed 0)                  | A     |     6 | 174 | 0.178 |  0.184 |
| opensmile_svr_homo (random, seed 0)                  | A     |     7 | 174 | 0.179 |  0.178 |
| opensmile_svr_homo (random, seed 0)                  | A     |     8 | 174 | 0.187 |  0.189 |
| opensmile_svr_homo (random, seed 0)                  | A     |     9 | 174 | 0.189 |  0.176 |
| opensmile_svr_homo (random, seed 0)                  | A     |    10 | 174 | 0.193 |  0.171 |

## σ and the listener SD s (descriptive)

Ceiling = √(split-half reliability of s) with a clip-bootstrap 95 % CI (results/h2c.md). Constant-σ models are left out. The partial ρ on μ, μ̂ residualises ranks on cubic polynomials in μ and μ̂.

| run                                  | dim   |   rho(sigma,s) | rho(sigma,s)_CI   | ceiling_s         |   partial rho(sigma,s) given mu, mu_hat |   rho(abs_e,s) |   partial rho(sigma,s) given abs_e |   rho(sigma,s_adj) | rho(sigma,s_adj)_CI   | ceiling_s_adj     |   partial rho(sigma,s_adj) given mu, mu_hat |   rho(abs_e,s_adj) |   partial rho(sigma,s_adj) given abs_e |   rho(sigma, s/sqrt(n)) |
|:-------------------------------------|:------|---------------:|:------------------|:------------------|----------------------------------------:|---------------:|-----------------------------------:|-------------------:|:----------------------|:------------------|--------------------------------------------:|-------------------:|---------------------------------------:|------------------------:|
| mert_hetero_b0.5_ens5 (artist)       | V     |          0.057 | [0.004, 0.108]    | 0.00 [0.00, 0.26] |                                   0.045 |         -0.061 |                              0.062 |              0.108 | [0.058, 0.159]        | 0.46 [0.38, 0.51] |                                       0.083 |              0.007 |                                  0.108 |                   0.059 |
| mert_hetero_b0.5_ens5 (artist)       | A     |          0.074 | [0.026, 0.121]    | 0.21 [0.00, 0.33] |                                   0.080 |         -0.112 |                              0.086 |              0.138 | [0.091, 0.186]        | 0.36 [0.26, 0.44] |                                       0.128 |             -0.048 |                                  0.144 |                   0.074 |
| mert_hetero_b0_ens5 (artist)         | V     |          0.087 | [0.038, 0.136]    | 0.00 [0.00, 0.26] |                                   0.078 |         -0.055 |                              0.091 |              0.141 | [0.094, 0.191]        | 0.46 [0.38, 0.51] |                                       0.119 |              0.021 |                                  0.140 |                   0.089 |
| mert_hetero_b0_ens5 (artist)         | A     |          0.039 | [-0.010, 0.088]   | 0.21 [0.00, 0.33] |                                   0.045 |         -0.111 |                              0.048 |              0.135 | [0.087, 0.187]        | 0.36 [0.26, 0.44] |                                       0.124 |             -0.023 |                                  0.137 |                   0.039 |
| mert_hetero_stirn_ens5 (artist)      | V     |          0.050 | [-0.000, 0.101]   | 0.00 [0.00, 0.26] |                                   0.047 |         -0.046 |                              0.051 |              0.096 | [0.046, 0.146]        | 0.46 [0.38, 0.51] |                                       0.085 |              0.004 |                                  0.096 |                   0.050 |
| mert_hetero_stirn_ens5 (artist)      | A     |          0.027 | [-0.020, 0.079]   | 0.21 [0.00, 0.33] |                                   0.050 |         -0.087 |                              0.032 |              0.078 | [0.028, 0.126]        | 0.36 [0.26, 0.44] |                                       0.076 |             -0.037 |                                  0.080 |                   0.030 |
| opensmile_hetero_b0.5_ens5 (artist)  | V     |          0.041 | [-0.007, 0.092]   | 0.00 [0.00, 0.26] |                                   0.123 |         -0.111 |                              0.061 |              0.073 | [0.023, 0.123]        | 0.46 [0.38, 0.51] |                                       0.124 |              0.019 |                                  0.071 |                   0.040 |
| opensmile_hetero_b0.5_ens5 (artist)  | A     |          0.039 | [-0.006, 0.083]   | 0.21 [0.00, 0.33] |                                   0.055 |         -0.095 |                              0.051 |              0.063 | [0.016, 0.109]        | 0.36 [0.26, 0.44] |                                       0.072 |             -0.039 |                                  0.068 |                   0.039 |
| opensmile_hetero_b0_ens5 (artist)    | V     |          0.061 | [0.014, 0.111]    | 0.00 [0.00, 0.26] |                                   0.124 |         -0.123 |                              0.084 |              0.105 | [0.055, 0.154]        | 0.46 [0.38, 0.51] |                                       0.139 |              0.015 |                                  0.104 |                   0.061 |
| opensmile_hetero_b0_ens5 (artist)    | A     |          0.068 | [0.018, 0.116]    | 0.21 [0.00, 0.33] |                                   0.090 |         -0.122 |                              0.087 |              0.084 | [0.037, 0.135]        | 0.36 [0.26, 0.44] |                                       0.094 |             -0.038 |                                  0.091 |                   0.066 |
| opensmile_hetero_stirn_ens5 (artist) | V     |          0.074 | [0.028, 0.123]    | 0.00 [0.00, 0.26] |                                   0.148 |         -0.106 |                              0.090 |              0.079 | [0.030, 0.128]        | 0.46 [0.38, 0.51] |                                       0.119 |              0.011 |                                  0.078 |                   0.073 |
| opensmile_hetero_stirn_ens5 (artist) | A     |          0.062 | [0.015, 0.109]    | 0.21 [0.00, 0.33] |                                   0.095 |         -0.088 |                              0.069 |              0.047 | [-0.003, 0.099]       | 0.36 [0.26, 0.44] |                                       0.062 |             -0.031 |                                  0.050 |                   0.063 |

## σ decomposition (descriptive)

OLS of the standardised mean member variance on standardised s²/n (label noise), seed-ensemble variance (epistemic; ensembles only) and |μ̂| (distance from the centre). `unique R2` is the drop in R² without that term. The ensemble σ̂² is mean member variance + ensemble variance; the second part is given as its own share.

| run                                  | dim   |   ensemble share of sigma^2 |    R2 |   beta[s2/n] |   unique R2[s2/n] |   beta[abs_mu_hat] |   unique R2[abs_mu_hat] |   beta[ensemble var] |   unique R2[ensemble var] |
|:-------------------------------------|:------|----------------------------:|------:|-------------:|------------------:|-------------------:|------------------------:|---------------------:|--------------------------:|
| mert_hetero_b0.5_ens5 (artist)       | V     |                       0.140 | 0.039 |        0.098 |             0.010 |              0.022 |                   0.000 |                0.172 |                     0.030 |
| mert_hetero_b0.5_ens5 (artist)       | A     |                       0.141 | 0.097 |        0.099 |             0.010 |             -0.016 |                   0.000 |                0.295 |                     0.087 |
| mert_hetero_b0_ens5 (artist)         | V     |                       0.090 | 0.068 |        0.107 |             0.011 |              0.040 |                   0.002 |                0.234 |                     0.054 |
| mert_hetero_b0_ens5 (artist)         | A     |                       0.101 | 0.127 |        0.064 |             0.004 |              0.007 |                   0.000 |                0.350 |                     0.122 |
| mert_hetero_stirn_ens5 (artist)      | V     |                       0.108 | 0.013 |        0.085 |             0.007 |              0.081 |                   0.006 |               -0.022 |                     0.000 |
| mert_hetero_stirn_ens5 (artist)      | A     |                       0.107 | 0.013 |        0.046 |             0.002 |              0.064 |                   0.004 |               -0.088 |                     0.008 |
| opensmile_hetero_b0.5_ens5 (artist)  | V     |                       0.113 | 0.016 |        0.081 |             0.006 |             -0.097 |                   0.009 |                0.017 |                     0.000 |
| opensmile_hetero_b0.5_ens5 (artist)  | A     |                       0.121 | 0.006 |        0.048 |             0.002 |             -0.053 |                   0.003 |                0.023 |                     0.001 |
| opensmile_hetero_b0_ens5 (artist)    | V     |                       0.079 | 0.009 |        0.078 |             0.006 |             -0.051 |                   0.003 |                0.031 |                     0.001 |
| opensmile_hetero_b0_ens5 (artist)    | A     |                       0.091 | 0.023 |        0.059 |             0.003 |             -0.011 |                   0.000 |                0.138 |                     0.019 |
| opensmile_hetero_stirn_ens5 (artist) | V     |                       0.089 | 0.026 |        0.099 |             0.010 |             -0.096 |                   0.009 |               -0.061 |                     0.004 |
| opensmile_hetero_stirn_ens5 (artist) | A     |                       0.095 | 0.009 |        0.064 |             0.004 |              0.035 |                   0.001 |               -0.069 |                     0.005 |

## Paired comparisons (B − A)

Per-fold differences; `P_B_better` with its fold-bootstrap CI; for R² also the pooled ΔR² with artist-grouped 95 % and 90 % CIs and the TOST verdict at ±0.02.

| A                        | B                          | split_type   | dim   | metric   |   mean_diff |   P_B_better |   P_lo |   P_hi | folds_B_better   |   wilcoxon_p |   pooled_dR2 |   dR2_lo95 |   dR2_hi95 |   dR2_lo90 |   dR2_hi90 | TOST         |   wilcoxon_p_holm |
|:-------------------------|:---------------------------|:-------------|:------|:---------|------------:|-------------:|-------:|-------:|:-----------------|-------------:|-------------:|-----------:|-----------:|-----------:|-----------:|:-------------|------------------:|
| opensmile_ridge          | mert_ridge                 | artist       | V     | R2       |       0.191 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.190 |      0.156 |      0.224 |      0.161 |      0.218 | different    |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | V     | RMSE     |      -0.036 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | V     | CCC      |       0.162 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | V     | r        |       0.138 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | A     | R2       |       0.083 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.082 |      0.057 |      0.107 |      0.061 |      0.103 | different    |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | A     | RMSE     |      -0.025 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | A     | CCC      |       0.053 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | artist       | A     | r        |       0.049 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | V     | R2       |       0.195 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.195 |      0.163 |      0.230 |      0.168 |      0.224 | different    |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | V     | RMSE     |      -0.038 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | V     | CCC      |       0.164 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | V     | r        |       0.139 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | A     | R2       |       0.088 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.088 |      0.063 |      0.116 |      0.067 |      0.111 | different    |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | A     | RMSE     |      -0.028 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | A     | CCC      |       0.056 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge          | mert_ridge                 | random       | A     | r        |       0.051 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | V     | R2       |       0.185 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.179 |      0.145 |      0.212 |      0.149 |      0.206 | different    |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | V     | RMSE     |      -0.035 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | V     | CCC      |       0.160 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | V     | r        |       0.132 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | A     | R2       |       0.061 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.059 |      0.038 |      0.082 |      0.042 |      0.078 | different    |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | A     | RMSE     |      -0.019 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | A     | CCC      |       0.038 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | artist       | A     | r        |       0.035 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | V     | R2       |       0.176 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.175 |      0.144 |      0.207 |      0.149 |      0.203 | different    |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | V     | RMSE     |      -0.035 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | V     | CCC      |       0.144 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | V     | r        |       0.123 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | A     | R2       |       0.066 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.066 |      0.045 |      0.089 |      0.049 |      0.085 | different    |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | A     | RMSE     |      -0.021 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | A     | CCC      |       0.043 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_svr            | mert_ridge                 | random       | A     | r        |       0.038 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | V     | R2       |       0.191 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.190 |      0.156 |      0.224 |      0.161 |      0.218 | different    |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | V     | RMSE     |      -0.036 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | V     | CCC      |       0.162 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | V     | r        |       0.138 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | V     | NLL      |      -0.179 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.020 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | A     | R2       |       0.083 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.082 |      0.057 |      0.107 |      0.061 |      0.103 | different    |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | A     | RMSE     |      -0.025 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | A     | CCC      |       0.053 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | A     | r        |       0.049 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | artist       | A     | NLL      |      -0.148 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.020 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | V     | R2       |       0.195 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.195 |      0.163 |      0.230 |      0.168 |      0.224 | different    |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | V     | RMSE     |      -0.038 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | V     | CCC      |       0.164 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | V     | r        |       0.139 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | V     | NLL      |      -0.192 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.020 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | A     | R2       |       0.088 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |        0.088 |      0.063 |      0.116 |      0.067 |      0.111 | different    |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | A     | RMSE     |      -0.028 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | A     | CCC      |       0.056 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | A     | r        |       0.051 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.035 |
| opensmile_ridge_homo     | mert_ridge_homo            | random       | A     | NLL      |      -0.163 |        1.000 |  1.000 |  1.000 | 10/10            |        0.002 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.020 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | V     | R2       |       0.003 |        0.500 |  0.200 |  0.800 | 5/10             |        0.922 |        0.007 |     -0.024 |      0.037 |     -0.019 |      0.032 | inconclusive |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | V     | RMSE     |      -0.001 |        0.500 |  0.200 |  0.800 | 5/10             |        0.922 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | V     | CCC      |       0.015 |        0.400 |  0.100 |  0.700 | 4/10             |        0.922 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | V     | r        |       0.002 |        0.400 |  0.100 |  0.700 | 4/10             |        0.770 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | V     | NLL      |      -0.026 |        0.800 |  0.500 |  1.000 | 8/10             |        0.014 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.082 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | A     | R2       |       0.008 |        0.600 |  0.300 |  0.900 | 6/10             |        0.625 |        0.009 |     -0.010 |      0.029 |     -0.007 |      0.025 | inconclusive |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | A     | RMSE     |      -0.002 |        0.600 |  0.300 |  0.900 | 6/10             |        0.625 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | A     | CCC      |       0.007 |        0.500 |  0.200 |  0.800 | 5/10             |        1.000 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | A     | r        |       0.005 |        0.500 |  0.200 |  0.800 | 5/10             |        0.770 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0_ens5   | artist       | A     | NLL      |      -0.030 |        0.600 |  0.300 |  0.900 | 6/10             |        0.375 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | V     | R2       |      -0.019 |        0.300 |  0.100 |  0.600 | 3/10             |        0.322 |       -0.013 |     -0.049 |      0.021 |     -0.044 |      0.016 | inconclusive |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | V     | RMSE     |       0.003 |        0.300 |  0.000 |  0.600 | 3/10             |        0.322 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | V     | CCC      |       0.023 |        0.600 |  0.300 |  0.900 | 6/10             |        0.275 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | V     | r        |      -0.005 |        0.300 |  0.000 |  0.600 | 3/10             |        0.432 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | V     | NLL      |      -0.006 |        0.500 |  0.200 |  0.800 | 5/10             |        0.846 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | A     | R2       |      -0.001 |        0.500 |  0.200 |  0.800 | 5/10             |        1.000 |        0.000 |     -0.020 |      0.020 |     -0.017 |      0.016 | equivalent   |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | A     | RMSE     |       0.001 |        0.500 |  0.200 |  0.800 | 5/10             |        0.922 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | A     | CCC      |       0.007 |        0.500 |  0.200 |  0.800 | 5/10             |        0.695 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | A     | r        |       0.001 |        0.500 |  0.200 |  0.800 | 5/10             |        0.922 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_ridge_homo     | opensmile_hetero_b0.5_ens5 | artist       | A     | NLL      |      -0.013 |        0.500 |  0.200 |  0.800 | 5/10             |        0.770 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | V     | R2       |      -0.021 |        0.200 |  0.000 |  0.500 | 2/10             |        0.027 |       -0.020 |     -0.038 |     -0.004 |     -0.035 |     -0.007 | inconclusive |             0.164 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | V     | RMSE     |       0.004 |        0.200 |  0.000 |  0.500 | 2/10             |        0.027 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.164 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | V     | CCC      |       0.008 |        0.600 |  0.300 |  0.900 | 6/10             |        0.322 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | V     | r        |      -0.007 |        0.200 |  0.000 |  0.500 | 2/10             |        0.375 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | V     | NLL      |       0.020 |        0.200 |  0.000 |  0.500 | 2/10             |        0.027 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.137 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | A     | R2       |      -0.008 |        0.300 |  0.000 |  0.600 | 3/10             |        0.131 |       -0.009 |     -0.017 |     -0.001 |     -0.015 |     -0.002 | equivalent   |             0.654 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | A     | RMSE     |       0.002 |        0.300 |  0.000 |  0.600 | 3/10             |        0.160 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.801 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | A     | CCC      |       0.000 |        0.600 |  0.300 |  0.900 | 6/10             |        0.770 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | A     | r        |      -0.003 |        0.400 |  0.100 |  0.700 | 4/10             |        0.193 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             1.000 |
| opensmile_hetero_b0_ens5 | opensmile_hetero_b0.5_ens5 | artist       | A     | NLL      |       0.017 |        0.200 |  0.000 |  0.500 | 2/10             |        0.105 |      nan     |    nan     |    nan     |    nan     |    nan     | nan          |             0.422 |
