"""H2c, step 2: the check (H2c-1) and the test (H2c-2) of docs/h2c_protocol.md.

Reads cache/h2c/heads.npz (models/train_h2c.py) and writes results/h2c.md and
results/h2c_perfold.csv.

    python models/analyse_h2c.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "data" / "audit")]

G = np.linspace(0, 1, 21)
FLOOR = 0.2
P_RULE = 0.75
SEED = 415
LOG_SD = 0.20           # clip-specific log-sd of the variance in the detection check
RAW, ADJ, MEAN, RATER, B05, B0 = 0, 1, 0, 1, 0, 1


# ------------------------------------------------------------------------ rule
def score(h, w):
    """Quasi-likelihood loss of a predicted variance h for a measured variance w."""
    return 0.5 * (np.log(h) + w / h)


def quadratic(mu: np.ndarray) -> np.ndarray:
    v, a = mu[:, 0], mu[:, 1]
    return np.column_stack([np.ones(len(mu)), v, a, v * v, a * a, v * a])


def fit_reference(X: np.ndarray, w: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """exp(X b) with b minimising the score on the training clips (convex in b)."""
    X, w0 = np.asarray(X, float), w[tr].mean()
    f = lambda b: score(np.exp(X[tr] @ b), w[tr] / w0).mean()                                  # noqa: E731
    jac = lambda b: 0.5 * X[tr].T @ (1 - w[tr] / w0 * np.exp(-X[tr] @ b)) / tr.sum()           # noqa: E731
    return w0 * np.exp(X @ minimize(f, np.zeros(X.shape[1]), jac=jac, method="BFGS").x)


def fold_gain(d, r, w, va, te) -> dict:
    """Gain on the test fold from adding the heads' spread d to the reference r."""
    floor = FLOOR * np.median(d[va])
    if floor <= 0:
        raise ValueError("sigma_rater^2 - sigma_mean^2 is not positive for most validation clips")
    dd = np.maximum(d, floor)
    level = lambda h: h * (w[va] / h[va]).mean()                                               # noqa: E731
    r = level(r)
    lift = np.log(dd) - np.log(r)
    lift = lift - lift[va].mean()                  # level is refitted below; keeps d == r exactly neutral
    cand = [level(r * np.exp(g * lift)) for g in G]
    i = int(np.argmin([score(h[va], w[va]).mean() for h in cand]))
    gain = 0.0 if i == 0 else float((score(r[te], w[te]) - score(cand[i][te], w[te])).mean())
    if np.allclose(lift, 0):
        gain = 0.0
    return {"gain": gain, "g": float(G[i]), "floored": float((d < floor).mean()), "lift": lift}


# ------------------------------------------------------------------ statistics
def p_better(x) -> float:
    x = np.asarray(x)
    return float(np.mean((x > 0) + 0.5 * (x == 0)))


def wilcoxon_greater(x) -> float:
    return 1.0 if np.all(np.asarray(x) == 0) else float(stats.wilcoxon(x, alternative="greater").pvalue)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1.0)
    return out


def ensemble(mu, sigma):
    """Mean, mean member variance, and total variance; members on axis 0."""
    member = (sigma**2).mean(0)
    return mu.mean(0), member, member + mu.var(0)


def coverage(y, mu, sigma, fold) -> np.ndarray:
    """Fold medians of the 68 % and 95 % interval coverage."""
    z = np.abs(y - mu) / sigma
    q = stats.norm.ppf([0.84, 0.975])
    return np.median([[np.mean(z[fold == k] <= c) for c in q] for k in np.unique(fold)], axis=0)


def boot_rho(x, y, groups, n=2000) -> tuple[float, float, float]:
    """Spearman rho with an artist-grouped bootstrap 95 % CI."""
    rng = np.random.default_rng(SEED)
    g = pd.factorize(groups)[0]
    members = [np.flatnonzero(g == i) for i in range(g.max() + 1)]
    rho = lambda i: np.corrcoef(stats.rankdata(x[i]), stats.rankdata(y[i]))[0, 1]              # noqa: E731
    b = [rho(np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])) for _ in range(n)]
    return float(rho(np.arange(len(x)))), *(float(q) for q in np.percentile(b, [2.5, 97.5]))


def sd_ceiling(X, splits=100, boots=300) -> tuple[float, float, float]:
    """Highest reachable correlation with a clip's rating sd, sqrt(split-half reliability), with a
    clip-bootstrap 95 % CI. X: (clips, 10) ratings; negative reliabilities count as 0."""
    rng = np.random.default_rng(SEED)
    n, half = len(X), X.shape[1] // 2
    S = []
    for _ in range(splits):
        Y = rng.permuted(X, axis=1)
        S.append((Y[:, :half].std(1, ddof=1), Y[:, half:].std(1, ddof=1)))
    S = np.array(S)

    def ceil(i):
        x = S[:, :, i] - S[:, :, i].mean(2, keepdims=True)
        r = ((x[:, 0] * x[:, 1]).sum(1) / np.sqrt((x[:, 0] ** 2).sum(1) * (x[:, 1] ** 2).sum(1))).mean()
        return np.sqrt(max(0.0, 2 * r / (1 + r)))

    b = [ceil(rng.integers(0, n, n)) for _ in range(boots)]
    return float(ceil(np.arange(n))), *(float(q) for q in np.percentile(b, [2.5, 97.5]))


# --------------------------------------------------------------------- analysis
def h2c2(H, rating: int, beta: int, extra=None) -> dict:
    """Per fold and dimension: gain, g, floored share, the spread d and the reference r."""
    fold, N = H["fold"], len(H["fold"])
    out = {n: np.zeros((10, 2)) for n in ("gain", "g", "floored")}
    out["d_test"], out["ref"], out["lift"] = np.zeros((N, 2)), np.zeros((10, N, 2)), np.zeros((10, N, 2))
    for k in range(10):
        va, te = fold == (k + 1) % 10, fold == k
        X = quadratic(H["mu_ridge"][k])
        X = X if extra is None else np.column_stack([X, extra])
        var = (H["sigma"][rating, :, beta, :, k] ** 2).mean(1)              # (condition, N, 2)
        for j in range(2):
            w, d = H["stats"][k, rating, 2, :, j], var[RATER, :, j] - var[MEAN, :, j]
            r = fit_reference(X, w, ~va & ~te)
            q = fold_gain(d, r, w, va, te)
            for n in ("gain", "g", "floored"):
                out[n][k, j] = q[n]
            out["d_test"][te, j], out["ref"][k, :, j], out["lift"][k, :, j] = d[te], r, q["lift"]
    return out


def detection(H, res, shares=(0.0, 0.25, 0.5, 1.0), n_sim=400) -> pd.DataFrame:
    """How often the P(gain > 0) rule fires if the heads' own signal had correlation r with the
    clip-specific part of the listener spread."""
    rng = np.random.default_rng(SEED)
    fold, rows = H["fold"], []
    n = 10
    for j, dim in enumerate("VA"):
        for r in shares:
            hits = 0
            for _ in range(n_sim):
                gains = []
                for k in range(10):
                    va, te = fold == (k + 1) % 10, fold == k
                    use = va | te
                    l, ref = res["lift"][k, use, j], res["ref"][k, use, j]
                    z = (l - l.mean()) / l.std()
                    z = r * z + np.sqrt(1 - r * r) * rng.normal(size=len(l))
                    w = ref * np.exp(LOG_SD * z) * rng.chisquare(n - 1, len(l)) / (n - 1)
                    gains.append(fold_gain(ref * np.exp(l), ref, w, va[use], te[use])["gain"])
                hits += p_better(gains) >= P_RULE
            rows.append({"dim": dim, "r": r, "fires": hits / n_sim})
    return pd.DataFrame(rows)


def main() -> None:
    from audit_deam import adjust_raters
    from train_h2c import load_ratings
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=Path, default=ROOT / "cache/h2c/heads.npz")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--folds", type=Path, default=ROOT / "splits/folds_artist.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    H = dict(np.load(a.heads))
    ids, fold = H["ids"], H["fold"]
    N = len(ids)
    lab = pd.read_csv(a.labels).set_index("song_id").loc[ids]
    artist = pd.read_csv(a.folds).set_index("song_id").loc[ids, "artist_norm"].to_numpy()
    rr = load_ratings(a.raw, lab)
    pos = pd.Series(np.arange(N), index=ids).loc[rr["song_id"]].to_numpy()
    R = (rr[["V", "A"]].to_numpy(float) - 5) / 4
    pick = lambda x: x[fold, np.arange(N)]                 # (10, N, ...) -> out-of-fold (N, ...)  # noqa: E731

    def heads(rating, cond, beta, seeds=slice(None)):
        mu = np.stack([pick(x) for x in H["mu"][rating, cond, beta][seeds]])
        sg = np.stack([pick(x) for x in H["sigma"][rating, cond, beta][seeds]])
        return ensemble(mu, sg)

    L = ["# H2c results", "",
         "Generated by `models/analyse_h2c.py`. Protocol: `docs/h2c_protocol.md`, committed before any head was trained. "
         "5-seed ensembles on frozen MERT, artist-grouped folds.", "",
         f"Layer per fold: {', '.join(map(str, H['layers']))}.", ""]

    # H2c-1
    L += ["## H2c-1: does each σ have the size of its own error? (raw ratings)", "",
          "| β | dim | σ from | mean σ | covers single ratings, 68 / 95 % | covers the mean rating, 68 / 95 % | check |",
          "|---|---|---|---|---|---|---|"]
    ok = {}
    for b, bn in ((B05, "0.5"), (B0, "0")):
        for j, dim in enumerate("VA"):
            cov = {}
            rows = []
            for c, cn in ((MEAN, "mean ratings"), (RATER, "single ratings")):
                mu, _, tot = heads(RAW, c, b)
                s = np.sqrt(tot[:, j])
                cov[c] = coverage(R[:, j], mu[pos, j], s[pos], fold[pos])
                m = coverage(pick(H["stats"][:, RAW, 0])[:, j], mu[:, j], s, fold)
                rows.append((cn, s.mean(), cov[c], m))
            ok[b, j] = bool(0.60 <= cov[RATER][0] <= 0.76 and 0.90 <= cov[RATER][1] <= 0.98
                            and cov[MEAN][0] < 0.60 and cov[MEAN][1] < 0.90)
            for i, (cn, s, x, m) in enumerate(rows):
                L.append(f"| {bn} | {dim} | {cn} | {s:.3f} | {x[0]:.2f} / {x[1]:.2f} | {m[0]:.2f} / {m[1]:.2f} | "
                         f"{('**passes**' if ok[b, j] else '**fails**') if i else ''} |")

    # H2c-2
    batch = (lab["batch"].to_numpy() == 2014).astype(float)
    runs = {"primary (adjusted, β = 0.5)": h2c2(H, ADJ, B05), "β = 0": h2c2(H, ADJ, B0),
            "raw ratings": h2c2(H, RAW, B05), "batch in the reference": h2c2(H, ADJ, B05, batch)}
    main_ = runs["primary (adjusted, β = 0.5)"]
    p = holm([wilcoxon_greater(main_["gain"][:, j]) for j in range(2)])
    L += ["", "## H2c-2: do the heads tell which clips divide listeners, beyond the predicted mean?", "",
          "| dim | mean gain | folds better / equal / worse | P(gain > 0) | p (Holm) | verdict |", "|---|---|---|---|---|---|"]
    for j, dim in enumerate("VA"):
        x = main_["gain"][:, j]
        P = p_better(x)
        v = ("not interpreted (check fails)" if not ok[B05, j]
             else "supported" if P >= P_RULE and p[j] < 0.05 else "not supported")
        L.append(f"| {dim} | {x.mean():.4f} | {(x > 0).sum()} / {(x == 0).sum()} / {(x < 0).sum()} | {P:.2f} | {p[j]:.3f} | **{v}** |")
    L += ["", "| run | dim | mean gain | P(gain > 0) | weight g, median | floored clips |", "|---|---|---|---|---|---|"]
    for name, q in runs.items():
        for j, dim in enumerate("VA"):
            L.append(f"| {name} | {dim} | {q['gain'][:, j].mean():.4f} | {p_better(q['gain'][:, j]):.2f} | "
                     f"{np.median(q['g'][:, j]):.2f} | {q['floored'][:, j].mean():.1%} |")
    det = detection(H, main_)
    L += ["", f"Detection check with the trained heads (clip-specific log-sd of the variance {LOG_SD:.2f}); r = correlation of the "
          "heads' signal with the true clip-specific spread:", "",
          "| dim | " + " | ".join(f"r = {r:g}" for r in sorted(det["r"].unique())) + " |", "|---|---|---|---|---|"]
    for dim in "VA":
        L.append(f"| {dim} | " + " | ".join(f"{x:.0%}" for x in det[det["dim"] == dim].sort_values("r")["fires"]) + " |")

    # descriptive
    ceilings = {}
    for rn, q in (("raw", rr), ("adj", adjust_raters(rr, scale=True))):
        q = q[q.groupby("song_id")["V"].transform("size") == 10].sort_values("song_id", kind="stable")
        for dim in "VA":
            ceilings[rn, dim] = "{:.2f} [{:.2f}, {:.2f}]".format(*sd_ceiling(q[dim].to_numpy(float).reshape(-1, 10)))
    L += ["", "## Descriptive (β = 0.5)", "",
          "Ceiling = highest reachable correlation with s, from its split-half reliability; the brackets are 95 % CIs.", "",
          "| ratings | dim | mean of σ_rater² − σ_mean² | expected s²·(1 − 1/n) | ρ(σ_rater, s) | ρ(σ_mean, s) | ρ(difference, s) | ceiling |",
          "|---|---|---|---|---|---|---|---|"]
    for r, rn in ((RAW, "raw"), (ADJ, "adj")):
        var = {c: heads(r, c, B05)[1] for c in (MEAN, RATER)}
        w, v = pick(H["stats"][:, r, 2]), pick(H["stats"][:, r, 1])
        for j, dim in enumerate("VA"):
            s = np.sqrt(w[:, j])
            d = var[RATER][:, j] - var[MEAN][:, j]
            c = " | ".join("{:.3f} [{:.3f}, {:.3f}]".format(*boot_rho(x, s, artist))
                           for x in (var[RATER][:, j], var[MEAN][:, j], d))
            L.append(f"| {rn} | {dim} | {d.mean():.4f} | {v[:, j].mean():.4f} | {c} | {ceilings[rn, dim]} |")
    L += ["", "| ratings | dim | ρ(σ_rater, σ_mean) | seed-to-seed ρ of σ_rater | of σ_mean | R² of the mean, σ_mean head | σ_rater head "
          "| best epoch, mean / rater | σ near a bound, mean / rater |", "|---|---|---|---|---|---|---|---|---|"]
    for r, rn in ((RAW, "raw"), (ADJ, "adj")):
        m = pick(H["stats"][:, r, 0])
        for j, dim in enumerate("VA"):
            e = {c: heads(r, c, B05) for c in (MEAN, RATER)}
            rep, r2 = {}, {}
            for c in (MEAN, RATER):
                sg = np.stack([pick(x)[:, j] for x in H["sigma"][r, c, B05]])
                rep[c] = stats.spearmanr(sg.T).statistic[np.triu_indices(len(sg), 1)].mean()
                r2[c] = np.mean([1 - ((m[t, j] - e[c][0][t, j]) ** 2).sum() / ((m[t, j] - m[t, j].mean()) ** 2).sum()
                                 for t in (fold == k for k in range(10))])
            L.append(f"| {rn} | {dim} | {stats.spearmanr(e[MEAN][1][:, j], e[RATER][1][:, j]).statistic:.2f} | {rep[RATER]:.2f} | {rep[MEAN]:.2f} | "
                     f"{r2[MEAN]:.3f} | {r2[RATER]:.3f} | {H['epoch'][r, MEAN, B05].mean():.0f} / {H['epoch'][r, RATER, B05].mean():.0f} | "
                     f"{H['near_bound'][r, MEAN, B05].mean():.1%} / {H['near_bound'][r, RATER, B05].mean():.1%} |")
    L += ["", "Single seeds instead of the ensemble, coverage of single raw ratings by σ_rater (68 / 95 %), range over seeds:", ""]
    for j, dim in enumerate("VA"):
        c = np.array([coverage(R[:, j], *(lambda e: (e[0][pos, j], np.sqrt(e[2][pos, j])))(heads(RAW, RATER, B05, slice(s, s + 1))), fold[pos])
                      for s in range(H["mu"].shape[3])])
        L.append(f"- {dim}: {c[:, 0].min():.2f}-{c[:, 0].max():.2f} / {c[:, 1].min():.2f}-{c[:, 1].max():.2f}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "h2c.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame([{"run": n, "fold": k, "dim": d, "layer": int(H["layers"][k]), "gain": q["gain"][k, j], "g": q["g"][k, j],
                   "floored": q["floored"][k, j]} for n, q in runs.items() for k in range(10) for j, d in enumerate("VA")]
                 ).to_csv(a.out / "h2c_perfold.csv", index=False, float_format="%.6f")
    print("\n".join(L))


if __name__ == "__main__":
    main()
