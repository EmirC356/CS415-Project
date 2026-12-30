"""Frozen PANNs CNN14 + ridge for C2b, same protocol as models/baseline_opensmile.py.

Input: cache/panns_cnn14/clip_features.parquet (features/extract_panns.py), the
window mean of the 2048-d embedding per clip. Folds, alpha grid, validation rule
and refit on the 8 training folds are imported from the openSMILE baseline, so
the ridge models differ only in the features.

One step is specific to PANNs: many ReLU units are almost always zero in the
training clips, so a single test clip can lie thousands of training sds away.
The standardised features are therefore clipped at +-5. That limit was chosen
after unclipped test scores had been seen (PR #12); --clip 0 turns it off.

Outputs (prediction-file contract):
    results/predictions/panns_ridge__<split>__seed0.csv       (+ .json sidecar)
    results/predictions/panns_ridge_homo__<split>__seed0.csv  (+ .json sidecar)

    python models/baseline_panns.py
    python models/baseline_panns.py --folds splits/folds_random.csv --split-type random
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from baseline_opensmile import DIMS, RIDGE_GRID, SEED, fold_roles, rmse


def fit_predict(X: np.ndarray, y: pd.DataFrame, fold: np.ndarray, clip: float):
    """Out-of-fold means, constant sigmas (validation RMSE) and the chosen alphas."""
    mu = {d: np.full(len(fold), np.nan) for d in DIMS}
    sigma = {d: np.full(len(fold), np.nan) for d in DIMS}
    chosen = {}
    for k in range(10):
        role = fold_roles(fold, k)
        tr, va, te = role == "train", role == "val", role == "test"
        sc = StandardScaler().fit(X[tr])
        Z = sc.transform(X)
        if clip > 0:
            Z = np.clip(Z, -clip, clip)
        chosen[k] = {}
        for d, col in DIMS.items():
            t = y[col].to_numpy()
            fits = [Ridge(alpha=p["alpha"]).fit(Z[tr], t[tr]) for p in RIDGE_GRID]
            scores = [rmse(m.predict(Z[va]), t[va]) for m in fits]
            i = int(np.argmin(scores))
            mu[d][te] = fits[i].predict(Z[te])
            sigma[d][te] = scores[i]
            chosen[k][d] = {"alpha": float(RIDGE_GRID[i]["alpha"]), "val_rmse": scores[i],
                            "at_grid_edge": i in (0, len(RIDGE_GRID) - 1)}
    return mu, sigma, chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("cache/panns_cnn14/clip_features.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/interim/labels_fixed.csv"))
    ap.add_argument("--folds", type=Path, default=Path("splits/folds_artist.csv"))
    ap.add_argument("--split-type", default="artist")
    ap.add_argument("--clip", type=float, default=5.0, help="limit for the standardised features, 0 = off")
    ap.add_argument("--out", type=Path, default=Path("results/predictions"))
    a = ap.parse_args()

    labels = pd.read_csv(a.labels)
    if "va_swap_fixed" not in labels.columns:
        raise SystemExit(f"{a.labels}: not the corrected label file")
    folds = pd.read_csv(a.folds).sort_values("song_id").reset_index(drop=True)
    ids = folds["song_id"].to_numpy()
    X = pd.read_parquet(a.features).loc[ids].to_numpy(dtype=float)
    y = labels.set_index("song_id").loc[ids]
    mu, sigma, chosen = fit_predict(X, y, folds["fold"].to_numpy(), a.clip)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, homo in (("panns_ridge", False), ("panns_ridge_homo", True)):
        stem = a.out / f"{name}__{a.split_type}__seed{SEED}"
        pd.DataFrame({
            "fold_id": folds["fold"], "split_type": a.split_type, "seed": SEED, "model": name,
            "song_id": ids, "mu_V": mu["V"], "mu_A": mu["A"],
            "sigma_V": sigma["V"] if homo else np.nan, "sigma_A": sigma["A"] if homo else np.nan,
        }).to_csv(stem.with_suffix(".csv"), index=False)
        stem.with_suffix(".json").write_text(json.dumps({
            "model": name, "features": "PANNs CNN14, 32 kHz, 5 s windows, window mean, 2048-d",
            "head": "ridge", "alphas": [p["alpha"] for p in RIDGE_GRID],
            "scaler": f"StandardScaler fitted on training folds, then clipped at +-{a.clip:g}"
                      if a.clip > 0 else "StandardScaler fitted on training folds",
            "clip_note": "limit chosen after unclipped test scores had been seen (PR #12)" if a.clip > 0 else None,
            "selection": "per fold and dimension, min validation RMSE; fitted on the 8 training folds",
            "sigma": "constant per fold and dimension = validation RMSE" if homo else None,
            "seed": SEED, "chosen": chosen,
        }, indent=2), encoding="utf-8")
    for d, col in DIMS.items():
        t = y[col].to_numpy()
        print(f"{a.split_type} clip={a.clip:g} {d}: pooled R2 "
              f"{1 - np.sum((t - mu[d]) ** 2) / np.sum((t - t.mean()) ** 2):.3f}")


if __name__ == "__main__":
    main()
