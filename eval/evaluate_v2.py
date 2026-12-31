"""Shared metrics, version 2 (eval/README.md; docs/framework.md §4.2-4.4).

Reads prediction files in the contract format, the label file of record and
splits/folds_artist.csv (for the artist key), and nothing else. Point metrics
come from evaluate_v1 unchanged; this script adds the post-report analyses:

* Artist-grouped bootstrap CIs on the pooled out-of-fold (OOF) predictions.
* Paired comparisons over folds: P(B>A), its bootstrap CI, Wilcoxon + Holm,
  and a pooled ΔR² with a TOST verdict (margin ±0.02, 90 % CI).
* For σ models: calibration curve, z-scores, ENCE and reliability bins with a
  perfectly-calibrated simulation reference, ρ(σ,|e|) with its simulated
  ceiling and the partial ρ given |μ̂|, AURC (σ vs. |μ̂| vs. oracle).
* With the listener SD s (skip with --no-spread): ρ(σ,s) raw and rater-adjusted
  with ceilings, partial ρ on μ and μ̂, ρ(|e|,s), ρ(σ,s | |e|), ρ(σ,s/√n), and
  the σ decomposition (σ̂² on s²/n, seed-ensemble variance and |μ̂|).
* The criteria report C1-C7 (--criteria).

Estimators (also written into the output header):
* A model with several seeds is also evaluated as a seed ensemble, named
  `<model>_ens<k>` (mean of member means; variance = mean member variance +
  variance of member means, ddof 0; same as report/hetero_extra_metrics.py).
* Grouped bootstrap: artists (artist_norm) are drawn with replacement, every
  clip of a drawn artist enters with that multiplicity; the same draws are
  used for every model, so differences are paired. Percentile intervals.
* P(B>A) = share of test folds in which B is better (ties count ½), with a
  model's per-fold metric averaged over its seeds; CI by resampling folds.
  Decision rule (Bouthillier et al. 2021, framework §4.2): P ≥ 0.75.

    python eval/evaluate_v2.py results/predictions/*.csv --out results/metrics_v2.md \
        --compare opensmile_ridge mert_ridge --criteria results/criteria.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_v1 as v1  # noqa: E402  (same folder)

DIMS = v1.DIMS
PRED_COLS = ["fold_id", "split_type", "seed", "model", "song_id", "mu_V", "mu_A", "sigma_V", "sigma_A"]
SEED = 415
MARGIN = 0.02  # TOST margin on ΔR² (C4)
P_RULE = 0.75  # P(A>B) decision rule
# Highest reachable correlation with the listener SD, √(split-half reliability to 10 raters), with a
# clip-bootstrap 95 % CI (results/h2c.md; point values as in data/audit/audit_report.md).
CEILING = {"s": {"V": "0.00 [0.00, 0.26]", "A": "0.21 [0.00, 0.33]"},
           "s_adj": {"V": "0.46 [0.38, 0.51]", "A": "0.36 [0.26, 0.44]"}}
REFERENCES_C1 = {"Cheuk 2020 (artist split not stated)": (0.32, 0.64),
                 "Castellon 2021 (artist-stratified MFCC)": (0.27, 0.48)}


# --------------------------------------------------------------------------- data

def load(paths: list[Path], labels: Path, folds: Path) -> pd.DataFrame:
    df = v1.load(paths, labels)
    lab = pd.read_csv(labels)
    extra = [c for c in ["s_V_adj", "s_A_adj", "n_raters"] if c in lab.columns]
    df = df.merge(lab[["song_id", *extra]], on="song_id", how="left", validate="many_to_one")
    spread = [c for c in ["s_V", "s_A", "s_V_adj", "s_A_adj"] if c in df]
    df[spread] = df[spread].round(6)  # float noise splits ties in s, so ranks would depend on the machine
    art = pd.read_csv(folds)[["song_id", "artist_norm"]]
    df = df.merge(art, on="song_id", how="left", validate="many_to_one")
    assert df["artist_norm"].notna().all(), "prediction ids missing from the fold file"
    assert df[["y_V", "y_A"]].notna().all().all(), "prediction ids missing from the label file"
    return df


def add_ensembles(df: pd.DataFrame) -> pd.DataFrame:
    """Append `<model>_ens<k>` (seed -1) for every (model, split_type) with k > 1 seeds."""
    out = [df]
    for (model, split), g in df.groupby(["model", "split_type"]):
        seeds = g["seed"].unique()
        if len(seeds) < 2:
            continue
        assert (g.groupby("song_id")["fold_id"].nunique() == 1).all(), f"{model}: folds differ across seeds"
        assert (g.groupby("song_id").size() == len(seeds)).all(), f"{model}: a seed misses clips"
        by = g.groupby("song_id")
        e = by[["fold_id"] + [c for c in g.columns if c not in PRED_COLS]].first()
        for d in DIMS:
            e[f"mu_{d}"] = by[f"mu_{d}"].mean()
            e[f"ens_var_{d}"] = by[f"mu_{d}"].var(ddof=0)
            sig = g[f"sigma_{d}"]
            e[f"sigma_{d}"] = (np.sqrt((sig**2).groupby(g["song_id"]).mean() + e[f"ens_var_{d}"])
                               if sig.notna().all() else np.nan)
        e = e.reset_index().assign(model=f"{model}_ens{len(seeds)}", split_type=split, seed=-1)
        out.append(e)
    return pd.concat(out, ignore_index=True)


def run_table(df: pd.DataFrame) -> dict[tuple, pd.DataFrame]:
    """(model, split_type, seed) -> rows sorted by song_id (all runs cover the same clips)."""
    runs = {k: g.sort_values("song_id").reset_index(drop=True)
            for k, g in df.groupby(["model", "split_type", "seed"])}
    ids = {tuple(g["song_id"]) for g in runs.values()}
    assert len(ids) == 1, "runs cover different clip sets; evaluate them separately"
    return runs


def primary_runs(runs: dict) -> list[tuple]:
    """Runs reported in full: seed ensembles and models that have a single seed."""
    multi = {(m, s) for (m, s, sd) in runs if sd == -1}
    base = {(m.rsplit("_ens", 1)[0], s) for (m, s) in multi}
    return [k for k in runs if k[2] == -1 or (k[0], k[1]) not in base]


def has_sigma(g: pd.DataFrame) -> bool:
    return all(g[f"sigma_{d}"].notna().all() for d in DIMS)


# ------------------------------------------------------------------ point metrics

def fold_r2(y, p, fold) -> np.ndarray:
    f = pd.factorize(fold)[0]
    n = np.bincount(f)
    sy, syy, see = np.bincount(f, y), np.bincount(f, y * y), np.bincount(f, (y - p) ** 2)
    return 1 - see / (syy - sy**2 / n)


def ence(y, p, s, bins: int = 10) -> float:
    """Expected normalised calibration error (Levi et al. 2022), equal-count bins on σ."""
    order = np.argsort(s, kind="stable")
    parts = np.array_split(order, bins)
    rmv = np.array([np.sqrt(np.mean(s[i] ** 2)) for i in parts])
    rmse = np.array([np.sqrt(np.mean((y[i] - p[i]) ** 2)) for i in parts])
    return float(np.mean(np.abs(rmv - rmse) / rmv))


def reliability_bins(y, p, s, bins: int = 10) -> pd.DataFrame:
    parts = np.array_split(np.argsort(s, kind="stable"), bins)
    return pd.DataFrame({"bin": range(1, bins + 1), "n": [len(i) for i in parts],
                         "RMV": [np.sqrt(np.mean(s[i] ** 2)) for i in parts],
                         "RMSE": [np.sqrt(np.mean((y[i] - p[i]) ** 2)) for i in parts]})


def coverage_curve(y, p, s, levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.68, 0.7, 0.8, 0.9, 0.95)) -> dict:
    a = np.abs(y - p)
    return {f"{q:g}": float(np.mean(a <= stats.norm.ppf(0.5 + q / 2) * s)) for q in levels}


def z_stats(y, p, s) -> dict:
    z = (y - p) / s
    return {"z_mean": float(z.mean()), "z_var": float(z.var(ddof=1)),
            "P(abs(z)>2)": float(np.mean(np.abs(z) > 2)), "P(abs(z)>3)": float(np.mean(np.abs(z) > 3))}


def aurc(loss, score) -> float:
    """Area under the risk-coverage curve: keep the clips with the lowest score first."""
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(loss[order]) / np.arange(1, len(loss) + 1)
    return float(cum.mean())


def holm(p) -> np.ndarray:
    """Holm step-down adjustment (same as report/hetero_extra_metrics.py); NaN stays NaN."""
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    out = np.empty_like(q)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (len(q) - i) * q[idx])
        out[idx] = min(1.0, run)
    adj[ok] = out
    return adj


def partial_spearman(x, y, z) -> float:
    """Ranks of x and y residualised linearly on the rank of z (as in hetero_extra_metrics.py)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    return float(stats.pearsonr(res(rx), res(ry))[0])


def partial_spearman_flex(x, y, controls: list[np.ndarray]) -> float:
    """Ranks of x and y residualised on a cubic polynomial in each control (flexible control)."""
    Z = np.column_stack([np.ones(len(x))] + [c**k for c in controls for k in (1, 2, 3)])
    res = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]  # noqa: E731
    return float(stats.pearsonr(res(stats.rankdata(x)), res(stats.rankdata(y)))[0])


def tost(ci90: tuple[float, float], margin: float = MARGIN) -> str:
    lo, hi = ci90
    if -margin <= lo and hi <= margin:
        return "equivalent"
    if hi < -margin or lo > margin:
        return "different"
    return "inconclusive"


def p_better(diff: np.ndarray, higher_is_better: bool, n_boot: int, rng) -> tuple[float, float, float]:
    """P(B>A) over folds (ties ½) and a percentile 95 % CI by resampling folds."""
    d = diff if higher_is_better else -diff
    score = (d > 0) + 0.5 * (d == 0)
    boot = score[rng.integers(0, len(score), (n_boot, len(score)))].mean(axis=1)
    return float(score.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


# -------------------------------------------------------------------- bootstrap

def boot_indices(artists: np.ndarray, n_boot: int, rng) -> list[np.ndarray]:
    """Clip indices of n_boot artist-grouped resamples (same draws for every run)."""
    codes, uniq = pd.factorize(artists)
    n_art = len(uniq)
    out = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_art, n_art), minlength=n_art)
        out.append(np.repeat(np.arange(len(codes)), counts[codes]))
    return out


def ci(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)


def run_stats(g: pd.DataFrame, d: str, idx_list) -> dict:
    """Point estimates and grouped-bootstrap CIs for one run and dimension."""
    y, p, f = g[f"y_{d}"].to_numpy(), g[f"mu_{d}"].to_numpy(), g["fold_id"].to_numpy()
    s = g[f"sigma_{d}"].to_numpy(dtype=float)
    sig = not np.isnan(s).any()

    def metrics(i):
        yi, pi = y[i], p[i]
        m = {k: v for k, v in v1.point_metrics(yi, pi).items() if k != "RMSE_19"}
        m["R2_fold_median"] = float(np.median(fold_r2(yi, pi, f[i])))
        if sig:
            si = s[i]
            m |= v1.sigma_metrics(yi, pi, si)
            m["ENCE"] = ence(yi, pi, si)
            m["rho_sigma_abs_e"] = float(stats.spearmanr(si, np.abs(yi - pi))[0])
            m["AURC_sigma"] = aurc((yi - pi) ** 2, si)
            m["AURC_abs_mu"] = aurc((yi - pi) ** 2, np.abs(pi))
        return m

    point = metrics(np.arange(len(y)))
    boots = [metrics(i) for i in idx_list]
    return {k: (point[k], *ci([b[k] for b in boots])) for k in point}


def sim_reference(s: np.ndarray, n_sim: int, rng) -> dict:
    """ENCE and ρ(σ,|e|) if the errors really were N(0, σ̂²): reference level and ceiling."""
    en, rho = [], []
    for _ in range(n_sim):
        e = s * rng.standard_normal(len(s))
        en.append(ence(e, np.zeros_like(e), s))
        rho.append(stats.spearmanr(s, np.abs(e))[0])
    return {"ENCE_ref": float(np.mean(en)), "ENCE_ref_95": float(np.quantile(en, 0.95)),
            "rho_ceiling": float(np.mean(rho)), "rho_ceiling_lo": float(np.quantile(rho, 0.025)),
            "rho_ceiling_hi": float(np.quantile(rho, 0.975))}


# ------------------------------------------------------------------- comparisons

def paired(pf: pd.DataFrame, runs: dict, a: str, b: str, idx_list, n_boot: int, rng) -> list[dict]:
    rows = []
    fold_means = pf.groupby(["model", "split_type", "dim", "fold"]).mean(numeric_only=True)
    for split in sorted(pf["split_type"].unique()):
        ra, rb = pooled_run(runs, a, split), pooled_run(runs, b, split)
        for d in DIMS:
            try:
                fa, fb = fold_means.loc[(a, split, d)], fold_means.loc[(b, split, d)]
            except KeyError:
                continue
            for met, hib in [("R2", True), ("RMSE", False), ("CCC", True), ("r", True), ("NLL", False)]:
                if met not in fa or fa[met].isna().any() or fb[met].isna().any():
                    continue
                diff = (fb[met] - fa[met]).to_numpy()
                p, lo, hi = p_better(diff, hib, n_boot, rng)
                w = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan
                row = dict(split_type=split, dim=d, metric=met, mean_diff=diff.mean(), P_B_better=p,
                           P_lo=lo, P_hi=hi, folds_B_better=f"{int(np.sum(diff > 0 if hib else diff < 0))}/{len(diff)}",
                           wilcoxon_p=w)
                if met == "R2" and ra is not None and rb is not None:
                    dl = pooled_delta_r2(ra, rb, d, idx_list)
                    row |= dl
                rows.append(row)
    return rows


def pooled_run(runs: dict, model: str, split: str):
    keys = [k for k in runs if k[0] == model and k[1] == split]
    if len(keys) == 1:
        return runs[keys[0]]
    ens = [k for k in runs if k[0].startswith(model + "_ens") and k[1] == split]
    return runs[ens[0]] if ens else None


def pooled_delta_r2(ga: pd.DataFrame, gb: pd.DataFrame, d: str, idx_list) -> dict:
    y = ga[f"y_{d}"].to_numpy()
    pa, pb = ga[f"mu_{d}"].to_numpy(), gb[f"mu_{d}"].to_numpy()
    r2 = lambda i, p: 1 - np.sum((y[i] - p[i]) ** 2) / np.sum((y[i] - y[i].mean()) ** 2)  # noqa: E731
    full = np.arange(len(y))
    boots = np.array([r2(i, pb) - r2(i, pa) for i in idx_list])
    lo90, hi90 = np.quantile(boots, [0.05, 0.95])
    lo95, hi95 = np.quantile(boots, [0.025, 0.975])
    return dict(pooled_dR2=r2(full, pb) - r2(full, pa), dR2_lo95=lo95, dR2_hi95=hi95,
                dR2_lo90=lo90, dR2_hi90=hi90, TOST=tost((lo90, hi90)))


# ------------------------------------------------------------- spread analyses

def spread_stats(g: pd.DataFrame, d: str, idx_list) -> dict:
    y, p, s = g[f"y_{d}"].to_numpy(), g[f"mu_{d}"].to_numpy(), g[f"sigma_{d}"].to_numpy()
    e = np.abs(y - p)
    out = {}
    for key, col in [("s", f"s_{d}"), ("s_adj", f"s_{d}_adj")]:
        if col not in g:
            continue
        sv = g[col].to_numpy()
        rho = float(stats.spearmanr(s, sv)[0])
        lo, hi = ci([stats.spearmanr(s[i], sv[i])[0] for i in idx_list])
        out[f"rho(sigma,{key})"] = rho
        out[f"rho(sigma,{key})_CI"] = f"[{lo:.3f}, {hi:.3f}]"
        out[f"ceiling_{key}"] = CEILING[key][d]
        out[f"partial rho(sigma,{key}) given mu, mu_hat"] = partial_spearman_flex(s, sv, [y, p])
        out[f"rho(abs_e,{key})"] = float(stats.spearmanr(e, sv)[0])
        out[f"partial rho(sigma,{key}) given abs_e"] = partial_spearman(s, sv, e)
    if "n_raters" in g:
        out["rho(sigma, s/sqrt(n))"] = float(stats.spearmanr(s, g[f"s_{d}"] / np.sqrt(g["n_raters"]))[0])
    return out


def load_val(preds: list[Path], runs: dict) -> dict[tuple, pd.DataFrame]:
    """(model, split_type, seed) -> validation-fold predictions of the fold models, indexed by (fold_id, song_id).

    Read from `val/<same file name>` next to each prediction file (src/train.py writes them); there `fold_id` is
    the fold model's test fold. A seed ensemble gets the mean over its members and is left out if a member is missing.
    """
    v = [pd.read_csv(q) for q in (p.parent / "val" / p.name for p in preds) if q.is_file()]
    if not v:
        return {}
    v = pd.concat(v, ignore_index=True)
    out = {}
    for m, s, sd in runs:
        base, _, k = m.rpartition("_ens") if sd == -1 else (m, "", "1")
        q = v[(v["model"] == base) & (v["split_type"] == s) & ((v["seed"] == sd) | (sd == -1))]
        if len(q) and q["seed"].nunique() == int(k):
            out[(m, s, sd)] = q.groupby(["fold_id", "song_id"])[["mu_V", "mu_A"]].mean()
    return out


def const_sigma_nll(g: pd.DataFrame, d: str, val: pd.DataFrame | None = None) -> pd.Series:
    """Per-fold NLL of a constant σ on the run's own μ̂ (the C5 reference, framework §4.4).

    For test fold k, σ is the RMS of the out-of-fold residuals on its validation
    fold (k+1) % K. With `val` (load_val) they are the fold-k model's own
    residuals there, as §4.4 asks. Without it they are a proxy: they come from the
    model that had fold k+1 as its test fold. The test-fold residuals are never used.
    """
    e = (g[f"y_{d}"] - g[f"mu_{d}"]).to_numpy()
    folds = g["fold_id"].to_numpy()
    ks = np.sort(np.unique(folds))
    y = g.set_index("song_id")[f"y_{d}"] if val is not None else None
    out = {}
    for k in ks:
        if val is None:
            s2 = np.mean(e[folds == (k + 1) % len(ks)] ** 2)
        else:
            mu = val.loc[k, f"mu_{d}"]
            assert set(mu.index) == set(g.loc[folds == (k + 1) % len(ks), "song_id"]), f"fold {k}: wrong validation clips"
            s2 = np.mean((y.loc[mu.index] - mu).to_numpy() ** 2)
        ek = e[folds == k]
        out[k] = float(np.mean(0.5 * np.log(2 * np.pi * s2) + 0.5 * ek**2 / s2))
    return pd.Series(out)


def member_var(g: pd.DataFrame, d: str) -> np.ndarray:
    """Learned variance: σ̂² without the seed-ensemble variance."""
    ens = g[f"ens_var_{d}"].fillna(0).to_numpy() if f"ens_var_{d}" in g else 0
    return g[f"sigma_{d}"].to_numpy(dtype=float) ** 2 - ens


def learns_sigma(g: pd.DataFrame) -> bool:
    """False for constant-σ models, whose variance only differs between folds."""
    return any(not np.allclose(v, v.groupby(g["fold_id"]).transform("mean"))
               for v in (pd.Series(member_var(g, d), index=g.index) for d in DIMS))


def sigma_decomposition(g: pd.DataFrame, d: str) -> dict:
    """Descriptive OLS of the mean member variance on standardised s²/n, seed-ensemble variance and |μ̂|.

    The ensemble σ̂² contains the ensemble variance, so it cannot be the target; that share is reported on its own.
    """
    cols = {"s2/n": (g[f"s_{d}"] ** 2 / g["n_raters"]).to_numpy(), "abs_mu_hat": np.abs(g[f"mu_{d}"].to_numpy())}
    if f"ens_var_{d}" in g and g[f"ens_var_{d}"].notna().all():
        cols["ensemble var"] = g[f"ens_var_{d}"].to_numpy()
    target = member_var(g, d)
    zs = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    X = np.column_stack([zs(v) for v in cols.values()])
    t = zs(target)

    def r2(Xs):
        Xs = np.column_stack([np.ones(len(t)), Xs]) if Xs.size else np.ones((len(t), 1))
        b = np.linalg.lstsq(Xs, t, rcond=None)[0]
        return 1 - np.sum((t - Xs @ b) ** 2) / np.sum(t**2), b

    full, b = r2(X)
    out = {"ensemble share of sigma^2": 1 - target.mean() / np.mean(g[f"sigma_{d}"] ** 2), "R2": full}
    for j, name in enumerate(cols):
        out[f"beta[{name}]"] = b[j + 1]
        out[f"unique R2[{name}]"] = full - r2(np.delete(X, j, axis=1))[0]
    return out


# ------------------------------------------------------------------------ output

def md(df: pd.DataFrame, digits: int = 3) -> str:
    return df.to_markdown(index=False, floatfmt=f".{digits}f")


def fmt_ci(t) -> str:
    v, lo, hi = t
    return "—" if np.isnan(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def name(k: tuple) -> str:
    m, s, sd = k
    return f"{m} ({s})" if sd == -1 else f"{m} ({s}, seed {sd})"


def criteria_report(res: dict, cfg: dict) -> str:
    """C1-C7 (framework §4.4). `res` holds the per-run stats and comparisons computed in main()."""
    st, pf, runs = res["stats"], res["pf"], res["runs"]
    rows = []

    def run_key(model, split="artist"):
        r = [k for k in st if k[0] == model and k[1] == split]
        return r[0] if r else None

    # C1
    ev = []
    for m in cfg["baseline"]:
        k = run_key(m)
        if k:
            ev.append(f"{m}: median fold R² V {fmt_ci(st[k]['V']['R2_fold_median'])}, "
                      f"A {fmt_ci(st[k]['A']['R2_fold_median'])}")
    refs = "; ".join(f"{n} {v:.2f}/{a:.2f}" for n, (v, a) in REFERENCES_C1.items())
    rows.append(("C1", "robustness check", "reported" if ev else "not run",
                 ("<br>".join(ev) + f"<br>References: {refs}") if ev else "baseline predictions missing"))

    # C2, C2b
    for code, (a, b), label in [("C2", cfg["same_head"], "primary"), ("C2b", cfg["panns"], "secondary")]:
        comp = [r for r in res["compare"].get((a, b), []) if r["split_type"] == "artist" and r["metric"] == "R2"]
        if len(comp) < 2:
            rows.append((code, label, "not run", f"needs predictions for `{a}` and `{b}` (artist split)"))
            continue
        ok = all(r["P_B_better"] >= P_RULE for r in comp)
        ev = "<br>".join(f"{r['dim']}: P({b} better) = {r['P_B_better']:.2f} [{r['P_lo']:.2f}, {r['P_hi']:.2f}], "
                         f"{r['folds_B_better']} folds, pooled ΔR² {r['pooled_dR2']:+.3f} "
                         f"[{r['dR2_lo95']:+.3f}, {r['dR2_hi95']:+.3f}]" for r in comp)
        rows.append((code, label, "met" if ok else "not met", ev))

    # C3
    comp = {r["dim"]: r for r in res["compare"].get(tuple(cfg["same_head"]), [])
            if r["split_type"] == "artist" and r["metric"] == "R2"}
    if len(comp) == 2:
        dv, da = comp["V"]["pooled_dR2"], comp["A"]["pooled_dR2"]
        rows.append(("C3", "secondary, descriptive", "ΔR²V > ΔR²A" if dv > da else "ΔR²V ≤ ΔR²A",
                     f"pooled ΔR² V {dv:+.3f}, A {da:+.3f}; not a test (ceilings differ)"))
    else:
        rows.append(("C3", "secondary, descriptive", "not run", "needs C2"))

    # C4
    a, b = cfg["c4"]
    comp = [r for r in res["compare"].get((a, b), []) if r["split_type"] == "artist" and r["metric"] == "R2"]
    if len(comp) == 2:
        ev = "<br>".join(f"{r['dim']}: ΔR² {r['pooled_dR2']:+.3f}, 90 % CI [{r['dR2_lo90']:+.3f}, "
                         f"{r['dR2_hi90']:+.3f}] → {r['TOST']}" for r in comp)
        verdicts = {r["TOST"] for r in comp}
        rows.append(("C4", "secondary", "met" if verdicts == {"equivalent"} else
                     ("inconclusive" if "inconclusive" in verdicts else "not met"), ev))
    else:
        rows.append(("C4", "secondary", "not run",
                     f"needs the MSE twin `{a}` (same MLP, mean only) next to `{b}`"))

    # C5 and C7 for each heteroscedastic run
    for code in ("C5", "C7"):
        for m in cfg["hetero"]:
            k = run_key(m)
            if not k:
                rows.append((code, "primary", "not run", f"`{m}` missing"))
                continue
            fm = pf[(pf.model == m) & (pf.split_type == "artist")].groupby(["dim", "fold"]).mean(numeric_only=True)
            ev, ok, note = [], True, ""
            for d in DIMS:
                f = fm.loc[d]
                if code == "C5":
                    p68, p95 = f["PICP68"].median(), f["PICP95"].median()
                    ok &= 0.60 <= p68 <= 0.76 and 0.90 <= p95 <= 0.98
                    line = f"{d}: median PICP68 {p68:.3f}, PICP95 {p95:.3f}"
                    ref = cfg["const_ref"]
                    if ref is None:  # constant σ on the same μ̂, from the validation-fold residuals
                        val = res["val"].get(k)
                        rf, ref_name = const_sigma_nll(runs[k], d, val), "constant σ on the same μ̂"
                        note = (" Constant σ for test fold k = RMS of the fold-k model's own residuals on its "
                                "validation fold (k+1) mod 10." if val is not None else " Constant σ for test fold k = RMS of the out-of-fold residuals on its validation "
                                "fold (k+1) mod 10 (proxy: the files hold no validation-fold predictions of the "
                                "fold-k model).")
                    elif run_key(ref):
                        rf = pf[(pf.model == ref) & (pf.split_type == "artist") & (pf.dim == d)]
                        rf, ref_name = rf.groupby("fold")["NLL"].mean(), f"`{ref}`"
                        if not np.allclose(runs[k][f"mu_{d}"], runs[run_key(ref)][f"mu_{d}"]):
                            note = (" Provisional: the constant-σ reference uses a different μ̂ (§4.4 asks for "
                                    "the same μ̂).")
                    else:
                        rf = None
                    if rf is not None:
                        diff = f["NLL"].to_numpy() - rf.reindex(f.index).to_numpy()
                        pb, lo, hi = p_better(diff, False, 2000, np.random.default_rng(SEED))
                        ok &= pb >= P_RULE
                        line += (f"; NLL {f['NLL'].median():.3f} vs {rf.median():.3f} (fold medians), "
                                 f"P(better than {ref_name}) = {pb:.2f} [{lo:.2f}, {hi:.2f}]")
                    else:
                        ok = False
                        line += f"; reference `{ref}` missing"
                else:
                    diff = (f["AURC_sigma"] - f["AURC_abs_mu"]).to_numpy() if "AURC_sigma" in f else None
                    pb, lo, hi = p_better(diff, False, 2000, np.random.default_rng(SEED))
                    ok &= pb >= P_RULE
                    line = (f"{d}: AURC σ {st[k][d]['AURC_sigma'][0]:.4f} vs abs(μ̂) {st[k][d]['AURC_abs_mu'][0]:.4f}; "
                            f"P(σ better) = {pb:.2f} [{lo:.2f}, {hi:.2f}]")
                ev.append(line)
            status = "met" if ok else "not met"
            if note.startswith(" Provisional"):
                status += " (provisional)"
            elif "(proxy" in note:
                status += " (proxy reference)"
            rows.append((code, "primary", status, f"`{m}`: " + "<br>".join(ev) + note))
    rows.append(("C6a, C6b", "after the report", "not covered here", "separate H2b probe, not computed by this script"))

    out = ["# Criteria C1-C7 (eval/evaluate_v2.py --criteria)", "",
           "Definitions: docs/framework.md §4.4. Artist-grouped folds only. P = share of test folds in which the "
           "candidate is better (ties ½), 95 % CI by resampling folds; rule P ≥ 0.75. Bracketed ΔR² intervals are "
           "artist-grouped bootstrap percentiles.", "",
           "| code | status in framework | result | evidence |", "|---|---|---|---|"]
    out += [f"| {c} | {s} | {r} | {e} |" for c, s, r, e in rows]
    return "\n".join(out) + "\n"


DEFAULT_CRITERIA = {
    "baseline": ["opensmile_ridge", "opensmile_svr"],
    "same_head": ["opensmile_ridge", "mert_ridge"],
    "panns": ["panns_ridge", "mert_ridge"],
    "c4": ["opensmile_deterministic_mlp_ens5", "opensmile_hetero_b0.5_ens5"],  # src/train.py --model deterministic_mlp, 5 seeds
    "hetero": ["opensmile_hetero_b0.5_ens5", "opensmile_hetero_b0_ens5"],
    "const_ref": None,  # None = constant σ on the same μ̂ (const_sigma_nll); or a model name
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, default=Path("data/interim/labels_fixed.csv"))
    ap.add_argument("--folds", type=Path, default=Path("splits/folds_artist.csv"))
    ap.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"), default=[])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--criteria", type=Path, default=None, help="write the C1-C7 report here")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-sim", type=int, default=1000)
    ap.add_argument("--no-spread", action="store_true",
                    help="skip analyses that use the listener SD s (when the label file of record is not available)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    df = add_ensembles(load(args.preds, args.labels, args.folds))
    runs = run_table(df)
    idx_list = boot_indices(next(iter(runs.values()))["artist_norm"].to_numpy(), args.n_boot, rng)
    pf = v1.per_fold(df)
    if any(has_sigma(g) for g in runs.values()):
        extra = []
        for (m, s, sd, k), g in df.groupby(["model", "split_type", "seed", "fold_id"]):
            for d in DIMS:
                sig = g[f"sigma_{d}"].to_numpy(dtype=float)
                if not np.isnan(sig).any():
                    loss = (g[f"y_{d}"] - g[f"mu_{d}"]).to_numpy() ** 2
                    extra.append(dict(model=m, split_type=s, seed=sd, fold=k, dim=d,
                                      AURC_sigma=aurc(loss, sig), AURC_abs_mu=aurc(loss, np.abs(g[f"mu_{d}"].to_numpy()))))
        if extra:
            pf = pf.merge(pd.DataFrame(extra), on=["model", "split_type", "seed", "fold", "dim"], how="left")

    prim = primary_runs(runs)
    st = {k: {d: run_stats(runs[k], d, idx_list) for d in DIMS} for k in prim}
    compare = {}
    cfg = DEFAULT_CRITERIA
    pairs = list(args.compare)
    if args.criteria:
        pairs += [tuple(cfg["same_head"]), tuple(cfg["panns"]), tuple(cfg["c4"])]
    for a, b in dict.fromkeys(map(tuple, pairs)):
        compare[(a, b)] = paired(pf, runs, a, b, idx_list, args.n_boot, rng)

    L = ["# Metrics, version 2 (eval/evaluate_v2.py)", "",
         "Inputs: " + ", ".join(f"`{p.as_posix()}`" for p in args.preds), "",
         f"Labels: `{args.labels.as_posix()}`. Artist key: `{args.folds.as_posix()}`. "
         f"Bootstrap: {args.n_boot} artist-grouped resamples, seed {SEED}, percentile 95 % CI in brackets. "
         f"Simulation reference: {args.n_sim} draws of e ~ N(0, σ̂²).", "",
         "Estimators: a model with several seeds is also scored as a seed ensemble `<model>_ens<k>` (mean of member "
         "means; variance = mean member variance + variance of member means, ddof 0). Artists are resampled with "
         "replacement and all their clips enter with that multiplicity; every run uses the same draws, so bootstrap "
         "differences are paired. P(B>A) is the share of test folds in which B is better (ties ½, per-fold metrics "
         "averaged over seeds), with a CI from resampling folds; the decision rule is P ≥ 0.75 (framework §4.2). "
         "Holm adjusts the Wilcoxon p-values of each metric across all rows of the comparison tables.", ""]

    rows = []
    for k in prim:
        for d in DIMS:
            r = st[k][d]
            rows.append({"run": name(k), "dim": d, **{m: fmt_ci(r[m]) for m in
                                                       ["R2", "R2_fold_median", "RMSE", "CCC", "r"]}})
    L += ["## Pooled out-of-fold metrics with artist-grouped 95 % CI", "",
          "`R2_fold_median` is the median of the 10 per-fold R² values (C1).", "",
          pd.DataFrame(rows).to_markdown(index=False), ""]

    sig_runs = [k for k in prim if has_sigma(runs[k])]
    if sig_runs:
        rows, cal, zr, bins = [], [], [], []
        for k in sig_runs:
            g = runs[k]
            for d in DIMS:
                y, p, s = (g[c].to_numpy() for c in (f"y_{d}", f"mu_{d}", f"sigma_{d}"))
                r, ref = st[k][d], sim_reference(s, args.n_sim, rng)
                rows.append({"run": name(k), "dim": d, "PICP68": fmt_ci(r["PICP68"]), "PICP95": fmt_ci(r["PICP95"]),
                             "NLL": fmt_ci(r["NLL"]), "ENCE": fmt_ci(r["ENCE"]),
                             "ENCE if calibrated (mean, 95th pct)": f"{ref['ENCE_ref']:.3f}, {ref['ENCE_ref_95']:.3f}",
                             "rho(sigma,abs_e)": fmt_ci(r["rho_sigma_abs_e"]),
                             "ceiling (sim.)": f"{ref['rho_ceiling']:.3f} [{ref['rho_ceiling_lo']:.3f}, "
                                               f"{ref['rho_ceiling_hi']:.3f}]",
                             "partial rho given abs_mu_hat": f"{partial_spearman(s, np.abs(y - p), np.abs(p)):.3f}"})
                cal.append({"run": name(k), "dim": d, **coverage_curve(y, p, s)})
                loss = (y - p) ** 2
                zr.append({"run": name(k), "dim": d, **z_stats(y, p, s), "AURC sigma": fmt_ci(r["AURC_sigma"]),
                           "AURC abs_mu_hat": fmt_ci(r["AURC_abs_mu"]), "AURC oracle": aurc(loss, loss),
                           "AURC random": float(loss.mean())})
                bins.append(reliability_bins(y, p, s).assign(run=name(k), dim=d))
        L += ["## Calibration and ranking of σ (pooled OOF)", "",
              "ENCE: Levi et al. 2022, 10 equal-count bins on σ̂; the reference is its value when the errors really "
              "are N(0, σ̂²), so an observed ENCE inside the reference range is what a perfectly calibrated σ̂ gives "
              "with this many clips. The ρ ceiling is the same simulation's Spearman ρ(σ̂, |e|). The partial ρ "
              "residualises ranks on the rank of |μ̂|.", "",
              pd.DataFrame(rows).to_markdown(index=False), "",
              "### Coverage of central intervals μ̂ ± z·σ̂ (nominal level in the header)", "",
              md(pd.DataFrame(cal)), "",
              "### z-scores and selective risk", "",
              "z = (y − μ̂)/σ̂; a calibrated Gaussian gives mean 0, variance 1, P(|z|>2) = 0.046, P(|z|>3) = 0.003. "
              "AURC: mean squared error of the retained clips, averaged over all coverages, keeping the clips with "
              "the smallest score first; the |μ̂| ordering (distance from the scale centre) is the C7 comparison, "
              "oracle orders by the true error, random equals the overall MSE.", "",
              pd.DataFrame(zr).to_markdown(index=False, floatfmt=".4f"), "",
              "### Reliability bins (RMV = root mean σ̂², per bin)", "",
              md(pd.concat(bins)[["run", "dim", "bin", "n", "RMV", "RMSE"]]), ""]

        if args.no_spread:
            L += ["## Listener SD s and the σ decomposition", "",
                  "Skipped (`--no-spread`): these analyses need s, s_adj and n from the label file of record.", ""]
        else:
            learned = [k for k in sig_runs if learns_sigma(runs[k])]
            sp = [{"run": name(k), "dim": d, **spread_stats(runs[k], d, idx_list)} for k in learned for d in DIMS]
            dec = [{"run": name(k), "dim": d, **sigma_decomposition(runs[k], d)} for k in learned for d in DIMS]
            L += ["## σ and the listener SD s (descriptive)", "",
                  "Ceiling = √(split-half reliability of s) with a clip-bootstrap 95 % CI (results/h2c.md). Constant-σ models are left out. The partial ρ on μ, μ̂ "
                  "residualises ranks on cubic polynomials in μ and μ̂.", "",
                  pd.DataFrame(sp).to_markdown(index=False, floatfmt=".3f"), "",
                  "## σ decomposition (descriptive)", "",
                  "OLS of the standardised mean member variance on standardised s²/n (label noise), seed-ensemble variance (epistemic; "
                  "ensembles only) and |μ̂| (distance from the centre). `unique R2` is the drop in R² without that term. "
                  "The ensemble σ̂² is mean member variance + ensemble variance; the second part is given as its own share.",
                  "", pd.DataFrame(dec).to_markdown(index=False, floatfmt=".3f"), ""]

    shown = [(a, b) for a, b in compare if (a, b) in map(tuple, args.compare)]
    if shown:
        allrows = [dict(A=a, B=b, **r) for a, b in shown for r in compare[(a, b)]]
        t = pd.DataFrame(allrows)
        t["wilcoxon_p_holm"] = np.nan
        for met, g in t.groupby("metric"):
            t.loc[g.index, "wilcoxon_p_holm"] = holm(g["wilcoxon_p"].to_numpy())
        L += ["## Paired comparisons (B − A)", "",
              "Per-fold differences; `P_B_better` with its fold-bootstrap CI; for R² also the pooled ΔR² with "
              "artist-grouped 95 % and 90 % CIs and the TOST verdict at ±0.02.", "",
              md(t), ""]

    text = "\n".join(L)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    if args.criteria:
        res = {"stats": st, "pf": pf, "runs": runs, "compare": compare, "val": load_val(args.preds, runs)}
        args.criteria.parent.mkdir(parents=True, exist_ok=True)
        args.criteria.write_text(criteria_report(res, cfg), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
