"""Tables for results/panns_sigma.md (rules S1-S3 of docs/panns_sigma_protocol.md).

Uses the estimators of eval/evaluate_v2.py. 5-seed ensembles, artist-grouped folds.

    python eval/panns_sigma_tables.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats

import evaluate_v2 as v

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/predictions"
FEATURES = ("opensmile", "mert", "panns")
HEADS = {"MSE": "deterministic_mlp", "MSE, matched start": "deterministic_mlp_hinit", "β = 0.5": "hetero_b0.5",
         "β = 0": "hetero_b0", "faithful": "hetero_stirn"}
SIGMA = ("β = 0.5", "β = 0", "faithful")
N_BOOT = 2000


def r2(y, p) -> float:
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def verdict(lo: float, hi: float) -> str:
    if -0.02 <= lo and hi <= 0.02:
        return "equivalent"
    if lo > 0.02 or hi < -0.02:
        return "different"
    return "inconclusive, not worse" if lo > 0 else "inconclusive"


def fold_nll(g, d):
    s2 = g[f"sigma_{d}"] ** 2
    return (0.5 * np.log(2 * np.pi * s2) + 0.5 * (g[f"y_{d}"] - g[f"mu_{d}"]) ** 2 / s2).groupby(g["fold_id"]).mean()


def main() -> None:
    paths = [p for f in FEATURES for h in HEADS.values() for p in sorted(PRED.glob(f"{f}_{h}__artist__seed*.csv"))]
    runs = v.run_table(v.add_ensembles(v.load(paths, ROOT / "data/interim/labels_fixed.csv", ROOT / "splits/folds_artist.csv")))
    val = v.load_val(paths, runs)
    get = lambda f, h: runs[(f"{f}_{HEADS[h]}_ens5", "artist", -1)]  # noqa: E731
    idx = v.boot_indices(get("panns", "MSE")["artist_norm"].to_numpy(), N_BOOT, np.random.default_rng(v.SEED))

    print("R² (V / A), 5-seed ensembles\n")
    print("| features | " + " | ".join(HEADS) + " |\n|" + "---|" * (len(HEADS) + 1))
    for f in FEATURES:
        print(f"| {f} | " + " | ".join(" / ".join(f"{r2(get(f, h)[f'y_{d}'], get(f, h)[f'mu_{d}']):.3f}" for d in "VA") for h in HEADS) + " |")

    print("\nS1: ΔR² against the MSE networks, 90 % CI\n")
    print("| features | head | against | ΔR² V | ΔR² A |\n|---|---|---|---|---|")
    for f in FEATURES:
        for h in SIGMA:
            for ref in ("MSE", "MSE, matched start"):
                cells = []
                for d in "VA":
                    a, b = get(f, ref), get(f, h)
                    y, pa, pb = a[f"y_{d}"].to_numpy(), a[f"mu_{d}"].to_numpy(), b[f"mu_{d}"].to_numpy()
                    lo, hi = np.percentile([r2(y[i], pb[i]) - r2(y[i], pa[i]) for i in idx], [5, 95])
                    cells.append(f"{r2(y, pb) - r2(y, pa):+.3f} [{lo:.3f}, {hi:.3f}], {verdict(lo, hi)}")
                print(f"| {f} | {h} | {ref} | {cells[0]} | {cells[1]} |")

    print("\nS2 and S3\n")
    print("| features | head | dim | PICP68 / 95, fold medians | NLL learned / constant, mean | folds won | ρ(σ, abs e) | AURC σ / abs μ̂ | folds won |")
    print("|" + "---|" * 9)
    for f in FEATURES:
        for h in SIGMA:
            g, key = get(f, h), (f"{f}_{HEADS[h]}_ens5", "artist", -1)
            for d in "VA":
                n, c = fold_nll(g, d), v.const_sigma_nll(g, d, val[key])
                z = (g[f"y_{d}"] - g[f"mu_{d}"]).abs() / g[f"sigma_{d}"]
                cov = [float((z <= stats.norm.ppf((1 + q) / 2)).groupby(g["fold_id"]).mean().median()) for q in (0.68, 0.95)]
                e2 = ((g[f"y_{d}"] - g[f"mu_{d}"]) ** 2).to_numpy()
                s, m = g[f"sigma_{d}"].to_numpy(), g[f"mu_{d}"].abs().to_numpy()
                won = sum(v.aurc(e2[k], s[k]) < v.aurc(e2[k], m[k]) for k in ((g["fold_id"] == i).to_numpy() for i in range(10)))
                print(f"| {f} | {h} | {d} | {cov[0]:.3f} / {cov[1]:.3f} | {n.mean():.3f} / {c.mean():.3f} | {int((n < c).sum())}/10 | "
                      f"{stats.spearmanr(s, np.sqrt(e2))[0]:.2f} | {v.aurc(e2, s):.4f} / {v.aurc(e2, m):.4f} | {won}/10 |")


if __name__ == "__main__":
    main()
