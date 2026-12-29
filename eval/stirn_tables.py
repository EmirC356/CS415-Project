"""Tables behind results/stirn.md: 5-seed ensembles, artist folds, V and A.

    python eval/stirn_tables.py --labels data/interim/labels_fixed.csv [--evaluate-v2 path/to/eval]

Uses the functions of eval/evaluate_v2.py with exact C5 reference (PR #17, on its way to main through #9). Until it is there,
give the eval folder of a checkout of that branch with --evaluate-v2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEADS = ["hetero_b0.5", "hetero_b0", "hetero_stirn"]
TWINS = ["deterministic_mlp", "deterministic_mlp_hinit", "deterministic_mlp_hinit_clip"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--evaluate-v2", type=Path, default=ROOT / "eval")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    sys.path.insert(0, str(args.evaluate_v2.resolve()))
    import evaluate_v2 as v

    pred, folds = ROOT / "results/predictions", ROOT / "splits/folds_artist.csv"
    paths = [p for f in ("opensmile", "mert") for m in HEADS + TWINS for p in sorted(pred.glob(f"{f}_{m}__artist__seed*.csv"))]
    fold = pd.read_csv(folds).set_index("song_id")["fold"]
    for p in paths:                                      # test fold k, validation fold (k + 1) mod 10
        for q, shift in ((p, 0), (pred / "val" / p.name, 1)):
            a = pd.read_csv(q)
            assert len(a) == 1744 and a["song_id"].is_unique and np.isfinite(a.select_dtypes("number")).all().all(), q
            assert (a[["sigma_V", "sigma_A"]] > 0).all().all() and (fold.loc[a["song_id"]].to_numpy() == (a["fold_id"] + shift) % 10).all(), q
    print(f"{len(paths)} runs, test and validation files valid")

    runs = v.run_table(v.add_ensembles(v.load(paths, args.labels, folds)))
    val = v.load_val(paths, runs)
    idx = v.boot_indices(next(iter(runs.values()))["artist_norm"].to_numpy(), args.n_boot, np.random.default_rng(v.SEED))
    key = lambda f, m: (f"{f}_{m}_ens5", "artist", -1)  # noqa: E731

    def fold_nll(g, d):
        s2 = g[f"sigma_{d}"] ** 2
        return (0.5 * np.log(2 * np.pi * s2) + 0.5 * (g[f"y_{d}"] - g[f"mu_{d}"]) ** 2 / s2).groupby(g["fold_id"]).mean().to_numpy()

    for f in ("opensmile", "mert"):
        have = [m for m in HEADS + TWINS if key(f, m) in runs]
        print(f"\n## {f}: pooled R2 (V / A)")
        for m in have:
            g = runs[key(f, m)]
            print(f"{m:30s}", " / ".join(f"{1 - ((g[f'y_{d}'] - g[f'mu_{d}'])**2).sum() / ((g[f'y_{d}'] - g[f'y_{d}'].mean())**2).sum():.3f}" for d in "VA"))
        print(f"\n## {f}: pooled dR2, first minus second [90 % CI], C4 margin")
        pairs = [(a, b) for b in TWINS for a in HEADS + TWINS if a != b and TWINS.index(b) < (TWINS.index(a) if a in TWINS else 9)]
        for a, b in pairs + [("hetero_stirn", "hetero_b0"), ("hetero_stirn", "hetero_b0.5")]:
            if a in have and b in have:
                r = [v.pooled_delta_r2(runs[key(f, b)], runs[key(f, a)], d, idx) for d in "VA"]
                print(f"{a} - {b}: " + "; ".join(f"{d} {x['pooled_dR2']:+.3f} [{x['dR2_lo90']:+.3f}, {x['dR2_hi90']:+.3f}] {x['TOST']}" for d, x in zip("VA", r)))
        print(f"\n## {f}: sigma, medians over the 10 test folds (means in brackets)")
        for m in HEADS:
            g = runs[key(f, m)]
            for d in "VA":
                z = ((g[f"y_{d}"] - g[f"mu_{d}"]) / g[f"sigma_{d}"]).abs()
                c68, c95 = ((z <= q).groupby(g["fold_id"]).mean().median() for q in (0.99446, 1.95996))
                n, k, s = fold_nll(g, d), np.asarray(v.const_sigma_nll(g, d, val[key(f, m)])), fold_nll(runs[key(f, "hetero_stirn")], d)
                print(f"{m} {d}: PICP {c68:.3f} / {c95:.3f}, NLL {np.median(n):.3f} ({n.mean():.3f}) vs constant {np.median(k):.3f} ({k.mean():.3f}), "
                      f"folds won {(n < k).sum()}/10" + (f", Stirn lower in {(s < n).sum()}/10" if m != "hetero_stirn" else ""))


if __name__ == "__main__":
    main()
