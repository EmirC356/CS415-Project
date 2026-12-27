# eval/ (owner: Emir)

A single shared metrics script reads `results/predictions/*.csv` and `splits/*.csv` and nothing else. No model code computes its own reported metrics.

## Version 1 (for the progress report)

Computed per dimension (V and A) and per fold, then summarised as mean ± SD over folds:

- R², taken against the test fold's own mean (sklearn definition)
- RMSE, on both the [−1, 1] scale and the 1–9 scale
- CCC and Pearson r
- For σ models: PICP at 68% and 95%, plain Gaussian NLL, and Spearman ρ(σ, |e|)
- Paired per-fold differences between two models (e.g. `mert_ridge` vs `opensmile_ridge`)

Test this version against a fake prediction file before real results arrive.

## Version 2 (`evaluate_v2.py`)

Reuses the version 1 metric functions and adds the post-report analyses (framework §4.2–4.4):

- Artist-grouped bootstrap CIs on the pooled out-of-fold predictions (artists drawn with replacement; the same draws for every model, so differences are paired)
- Seed ensembles `<model>_ens<k>` for every model with several seeds (mean of member means; variance = mean member variance + variance of member means)
- Paired comparisons over folds: P(B>A) with a fold-bootstrap CI (rule P ≥ 0.75), Wilcoxon with Holm, and pooled ΔR² with a TOST verdict at ±0.02
- Calibration curve, z-scores, ENCE and reliability bins with a perfectly-calibrated simulation reference
- ρ(σ, |e|) with its simulated ceiling and the partial ρ on |μ̂|; AURC for σ, |μ̂|, oracle and random orderings
- ρ(σ, s) raw and rater-adjusted with ceilings, partial ρ on μ and μ̂, ρ(|e|, s), ρ(σ, s | |e|), ρ(σ, s/√n)
- σ decomposition: σ̂² regressed on s²/n, seed-ensemble variance and |μ̂|
- The C1–C7 report (`--criteria`)

```bash
python eval/evaluate_v2.py results/predictions/*.csv --out results/metrics_v2.md --criteria results/criteria.md \
    --compare opensmile_ridge mert_ridge --compare opensmile_svr mert_ridge \
    --compare opensmile_ridge_homo mert_ridge_homo \
    --compare opensmile_ridge_homo opensmile_hetero_b0_ens5 --compare opensmile_ridge_homo opensmile_hetero_b0.5_ens5 \
    --compare opensmile_hetero_b0_ens5 opensmile_hetero_b0.5_ens5
pytest eval/test_evaluate_v2.py     # synthetic checks, no data needed
```

`--no-spread` skips everything that uses the listener SD s. The committed `results/metrics_v2.md` was made with it, because the machine that ran it did not have the label file of record. This is the command that made the committed files (plus `--no-spread`); the simulation columns depend on the comparison list, so keep it when you rerun. Rerun without the flag on `data/interim/labels_fixed.csv` to fill in the s analyses and the σ decomposition.

Model names used by the criteria report (change `DEFAULT_CRITERIA` if yours differ): `opensmile_ridge`, `opensmile_svr`, `mert_ridge`, `panns_ridge`, `opensmile_deterministic_mlp` with 5 seeds, scored as `_ens5` (MSE twin of the heteroscedastic MLP, for C4; this is the name `src/train.py --model deterministic_mlp` writes), `opensmile_hetero_b0.5` / `opensmile_hetero_b0` (5 seeds).

C5 reference: a constant σ on the same μ̂ (`const_sigma_nll`). For test fold k, σ is the RMS of the out-of-fold residuals on its validation fold (k+1) mod 10. The residuals are the fold model's own when `val/<same file name>` exists next to the prediction files (`src/train.py` writes it). Otherwise they come from the out-of-fold predictions, a proxy, and the status says so; set `const_ref` to a model name to compare against that model's NLL instead.
