"""H2b probe: does frozen MERT explain listener disagreement (s) beyond mu?

The analysis is fixed in docs/h2b_protocol.md; this script implements it and
writes results/h2b_probe.md and results/h2b_probe_perfold.csv.

The full model is least squares on the reference terms (unpenalised) plus
ridge on the standardised embedding. It is fitted by projecting the reference
terms out of features and target on the training clips (Frisch-Waugh-Lovell),
so one decomposition per fold and layer serves every target and every alpha.

    python models/probe_h2b.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "audit"))
sys.path.insert(0, str(ROOT / "models"))
from audit_deam import adjust_raters, load_raters, swap_va  # noqa: E402
from baseline_mert import fold_roles  # noqa: E402

ALPHAS = np.logspace(-1, 7, 33)          # ridge-baseline grid, extended upwards
P_RULE = 0.75
SEED = 415
RELIABILITY = {"V": 0.211, "A": 0.125}   # adjusted s, data/audit/audit_report.md
SHARES = (0.0, 0.02, 0.05, 0.10)         # detection check
N_SIM = 50
JOBS = 4


# ------------------------------------------------------------------- reference
def reference_terms(mu: np.ndarray) -> np.ndarray:
    v, a = mu[:, 0], mu[:, 1]
    return np.column_stack([np.ones(len(mu)), v, a, v * v, a * a, v * a])


def spline_terms(mu: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Cubic splines in each mean (5 knots at training quantiles) and their product."""
    from sklearn.preprocessing import SplineTransformer
    st = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False,
                           extrapolation="linear").fit(mu[tr])
    return np.column_stack([np.ones(len(mu)), st.transform(mu), mu[:, 0] * mu[:, 1]])


# ----------------------------------------------------------------------- probe
class RidgePath:
    """Reference terms B (unpenalised) + ridge on standardised X, fitted on `tr`."""

    def __init__(self, X: np.ndarray, B: np.ndarray, tr: np.ndarray, clip: float = np.inf):
        X = X.astype(np.float64)
        sd = X[tr].std(0)
        Z = np.clip((X - X[tr].mean(0)) / np.where(sd > 0, sd, 1.0), -clip, clip)
        Z = Z - Z[tr].mean(0)
        self.B, self.tr = B, tr
        self.pinv = np.linalg.pinv(B[tr])
        R = Z - B @ (self.pinv @ Z[tr])
        # eigendecomposition of R'R: same ridge path as an SVD of R, much faster
        ev, V = np.linalg.eigh(R[tr].T @ R[tr])
        self.ev = np.clip(ev, 0.0, None)
        self.RV = R @ V

    def reference(self, y: np.ndarray) -> np.ndarray:
        return self.B @ (self.pinv @ y[self.tr])

    def predict(self, y: np.ndarray, alphas, rows=slice(None)) -> np.ndarray:
        """(len(alphas), rows) for y (N,), or (len(alphas), rows, T) for y (N, T)."""
        ref = self.reference(y)
        g = self.RV[self.tr].T @ (y[self.tr] - ref[self.tr])
        RV = self.RV[rows]
        out = []
        for a in alphas:
            w = 1.0 / (self.ev + a)
            out.append(ref[rows] + RV @ (w[:, None] * g if g.ndim == 2 else w * g))
        return np.stack(out)


def r2(y, p) -> np.ndarray:
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def _probe_fold(k: int, X: np.ndarray, B: np.ndarray, y: np.ndarray, fold: np.ndarray,
                clip: float = np.inf) -> dict:
    """One test fold of `probe`; y (N, T)."""
    role = fold_roles(fold, k)
    tr, va, te = role == "train", role == "val", role == "test"
    T, L = y.shape[1], X.shape[1]
    t = np.arange(T)
    best = np.full(T, np.inf)
    out = {"layer": np.zeros(T), "alpha": np.zeros(T), "curve": np.zeros((L, T)),
           "pred": np.zeros((te.sum(), T)), "y": y[te]}
    for layer in range(L):
        path = RidgePath(X[:, layer], B, tr, clip)
        mse = ((path.predict(y, ALPHAS, va) - y[va]) ** 2).mean(1)      # (alphas, T)
        i = mse.argmin(0)
        p_te = path.predict(y, ALPHAS, te)[i, :, t].T
        out["ref"] = path.reference(y)[te]
        out["curve"][layer] = r2(y[te], p_te) - r2(y[te], out["ref"])
        win = mse[i, t] < best
        best = np.where(win, mse[i, t], best)
        out["pred"][:, win] = p_te[:, win]
        out["layer"][win], out["alpha"][win] = layer, ALPHAS[i][win]
    out["r2_ref"], out["r2_full"] = r2(y[te], out["ref"]), r2(y[te], out["pred"])
    out["dr2"] = out["r2_full"] - out["r2_ref"]
    return out


def probe(X: np.ndarray, B, Y: np.ndarray, fold: np.ndarray, jobs: int = 1,
          clip: float = np.inf) -> dict:
    """Nested selection of layer and alpha on the validation fold, test once.

    X (N, layers, D); B (N, p) or one (N, p) per fold; Y (10, N) or (10, N, T),
    the target as seen by each fold. Folds are independent, so `jobs` only
    changes the speed.
    """
    squeeze = Y.ndim == 2
    Y = Y[..., None] if squeeze else Y
    with parallel_config("loky", inner_max_num_threads=2):
        parts = Parallel(n_jobs=jobs)(delayed(_probe_fold)(
            k, X, B[k] if isinstance(B, list) else B, Y[k], fold, clip) for k in range(10))
    res = {}
    for key in parts[0]:
        if key in ("pred", "ref", "y"):
            res[key] = np.zeros((len(fold), Y.shape[2]))
            for k in range(10):
                res[key][fold == k] = parts[k][key]
        else:
            res[key] = np.stack([q[key] for q in parts])
    return {k: v[..., 0] for k, v in res.items()} if squeeze else res


def choose_by_fold(a: dict, b: dict, use_b: np.ndarray, fold: np.ndarray) -> dict:
    """Combine two probe results of shape (..., T): b where use_b[fold, T]."""
    out = {}
    for k, v in a.items():
        m = use_b[fold] if v.shape[0] == len(fold) else use_b
        out[k] = np.where(m[:, None, :] if v.ndim == 3 else m, b[k], v)
    return out


# ------------------------------------------------------------------ statistics
def p_better(d: np.ndarray) -> float:
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def wilcoxon_greater(d: np.ndarray) -> float:
    return 1.0 if np.all(d == 0) else float(stats.wilcoxon(d, alternative="greater").pvalue)


def c6b(p_ref: float, p_rand: float, p_adj: float) -> bool:
    return bool(p_ref >= P_RULE and p_rand >= P_RULE and p_adj < 0.05)


def partial_spearman(x, y, B) -> float:
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    H = B @ np.linalg.pinv(B)
    return float(np.corrcoef(rx - H @ rx, ry - H @ ry)[0, 1])


def std_gate(dyn, s, s_norm, B, tr) -> dict:
    """Label pre-analysis for adding the window std (training clips only)."""
    rho = partial_spearman(dyn[tr], s[tr], B[tr])
    rho_n = partial_spearman(dyn[tr], s_norm[tr], B[tr])
    dof = tr.sum() - B.shape[1] - 1
    p = float(stats.t.sf(rho * np.sqrt(dof / (1 - rho ** 2)), dof))
    return {"rho": rho, "p": p, "rho_norm": rho_n, "passed": bool(p < 0.05 and rho >= 0.10 and rho_n > 0)}


def pooled_gain(y, ref, full, fold, groups, n_boot=10_000, seed=SEED):
    """Pooled out-of-fold delta R2 and its artist-grouped bootstrap 95 % CI."""
    fm = pd.Series(y).groupby(fold).transform("mean").to_numpy()
    num = (y - ref) ** 2 - (y - full) ** 2
    den = (y - fm) ** 2
    g = pd.factorize(groups)[0]
    n, d = np.bincount(g, num), np.bincount(g, den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (n_boot, len(n)))
    lo, hi = np.percentile(n[idx].sum(1) / d[idx].sum(1), [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


# ------------------------------------------------------------------------ data
def load_windows(cache: Path, ids, std: bool) -> np.ndarray:
    """(N, layers, D): window mean, with the window std appended if asked."""
    out = []
    for i in ids:
        w = np.load(cache / f"{i}.npy").astype(np.float32)
        w = w[:, None] if w.ndim == 2 else w
        out.append(np.concatenate([w.mean(0), w.std(0)], axis=1) if std else w.mean(0))
    return np.stack(out)


def within_clip_sd(raw: Path, ids) -> np.ndarray:
    """(N, 2): sd over time of the averaged dynamic V and A curves."""
    out = []
    for name in ("valence.csv", "arousal.csv"):
        f = next(p for p in raw.rglob(name) if "averaged per song" in p.as_posix())
        out.append(pd.read_csv(f).set_index("song_id").reindex(ids).std(axis=1, ddof=1).to_numpy())
    return np.column_stack(out)


def targets(raw: Path, lab: pd.DataFrame, fold: np.ndarray) -> dict[str, np.ndarray]:
    """Each (10, N, 2), last axis V, A. Adjusted s is refitted per fold."""
    f = [p for p in raw.rglob("*.csv") if "each rater" in p.as_posix()
         and ("static" in p.as_posix().lower() or "song_level" in p.as_posix())]
    rr = load_raters(f)
    ids = lab.index.to_numpy()
    rr = rr[rr["song_id"].isin(ids)]
    rr = swap_va(rr, set(ids[lab["va_swap_fixed"].to_numpy(bool)]), [("V", "A")])
    sd = lambda d: d.groupby("song_id")[["V", "A"]].std(ddof=1).loc[ids].to_numpy() / 4  # noqa: E731
    adj = np.stack([sd(adjust_raters(rr, scale=True, fit_clips=set(ids[fold_roles(fold, k) == "train"])))
                    for k in range(10)])
    mu = lab[["mu_V", "mu_A"]].to_numpy()
    bound = np.sqrt((1 - mu) * (1 + mu))                     # Bhatia-Davis on [-1, 1]
    if (bound <= 0).any():
        raise ValueError("a clip mean lies at the end of the scale")
    return {"adj": adj, "raw": np.repeat(sd(rr)[None], 10, 0), "adj_norm": adj / bound,
            "all_clips": sd(adjust_raters(rr, scale=True))}


# --------------------------------------------------------------- extra analyses
def detection_check(X6, B, Y, fold, X, shares=SHARES, n_sim=N_SIM, jobs=1) -> pd.DataFrame:
    """How often the P(dR2 > 0) >= 0.75 rule fires on targets with a known signal."""
    rng = np.random.default_rng(SEED)
    Z = (X6 - X6.mean(0)) / X6.std(0)
    H = np.linalg.pinv(B)
    rows = []
    for j, d in enumerate("VA"):
        y = Y[..., j].mean(0)
        ref = B @ (H @ y)
        e = y - ref
        sims, tags = [], []
        for f in shares:
            for _ in range(n_sim):
                sig = Z @ rng.normal(size=Z.shape[1])
                sig = sig - B @ (H @ sig)
                sig *= np.sqrt(f * y.var()) / sig.std()
                noise = rng.permutation(e) * np.sqrt(max(0.0, 1 - f * y.var() / e.var()))
                sims.append(ref + sig + noise)
                tags.append(f)
        S = np.column_stack(sims)
        dr2 = probe(X, B, np.repeat(S[None], 10, 0), fold, jobs)["dr2"]
        t = np.array(tags)
        for f in shares:
            x = dr2[:, t == f]
            rows.append({"dim": d, "planted share": f, "mean found dR2": x.mean(),
                         "rule fires": np.mean([p_better(c) >= P_RULE for c in x.T])})
    return pd.DataFrame(rows)


def _mlp_fold(k, X, B, y2, fold, layers, seeds, epochs) -> np.ndarray:
    from sklearn.neural_network import MLPRegressor
    role = fold_roles(fold, k)
    tr, va, te = role == "train", role == "val", role == "test"
    out = np.zeros(2)
    for j in range(2):
        path = RidgePath(X[:, int(layers[j])], B, tr)
        R = path.RV * np.sqrt(tr.sum() / path.ev[-1])
        y = y2[:, j]
        ref = path.reference(y)
        e = y - ref
        sc = e[tr].std()
        nets = [MLPRegressor(hidden_layer_sizes=(512,), alpha=1.0, random_state=s) for s in range(seeds)]
        hist = [np.zeros(len(y))]
        for _ in range(epochs):
            hist.append(np.mean([n.partial_fit(R[tr], e[tr] / sc).predict(R) for n in nets], 0) * sc)
        P = ref + np.array(hist)
        b = ((P[:, va] - y[va]) ** 2).mean(1).argmin()
        out[j] = r2(y[te], P[b][te]) - r2(y[te], ref[te])
    return out


def mlp_probe(X, B, Y, fold, layers, seeds=3, epochs=40, jobs=1) -> np.ndarray:
    """dR2 (10, 2) of a 512-unit MLP on the ridge-selected layer. Reference terms
    are projected out as in the ridge; the epoch (0 = reference) is chosen on validation."""
    with parallel_config("loky", inner_max_num_threads=2):
        return np.stack(Parallel(n_jobs=jobs)(delayed(_mlp_fold)(
            k, X, B, Y[k], fold, layers[k], seeds, epochs) for k in range(10)))


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--folds", type=Path, default=ROOT / "splits/folds_artist.csv")
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731

    folds = pd.read_csv(a.folds).sort_values("song_id").reset_index(drop=True)
    ids, fold = folds["song_id"].to_numpy(), folds["fold"].to_numpy()
    artist = folds["artist_norm"].to_numpy()
    lab = pd.read_csv(a.labels).set_index("song_id").loc[ids]
    if int(lab["va_swap_fixed"].sum()) != 744:
        raise ValueError("labels file does not carry the 2013 V/A fix")
    mu = lab[["mu_V", "mu_A"]].to_numpy()
    Y = targets(a.raw, lab, fold)
    gap = np.abs(Y["all_clips"] - lab[["s_V_adj", "s_A_adj"]].to_numpy()).max()
    log(f"targets ready; all-clip fit vs labels file, max difference {gap:.1e}")
    B = reference_terms(mu)
    one = np.ones((len(ids), 1))

    reps = {}
    for name, d in [("mert", "mert95m"), ("random", "mert95m_random"), ("panns", "panns_cnn14")]:
        reps[name] = load_windows(a.cache / d, ids, std=False)
    log("features loaded")

    # label pre-analysis
    dyn = within_clip_sd(a.raw, ids)
    gate = pd.DataFrame([{"fold": k, "dim": d, **std_gate(
        dyn[:, j], Y["adj"][k][:, j], Y["adj_norm"][k][:, j], B, fold_roles(fold, k) == "train")}
        for k in range(10) for j, d in enumerate("VA")])
    use_std = gate["passed"].to_numpy().reshape(10, 2)
    log(f"window-std gate passed: V {use_std[:, 0].sum()}/10, A {use_std[:, 1].sum()}/10")

    # C6a: predict mu, no reference terms
    M = np.repeat(mu[None], 10, 0)
    c6a = {n: probe(reps[n], one, M, fold, JOBS)["r2_full"] for n in ("mert", "random")}
    log("C6a done")

    # main probe
    main_, same_ref = {}, {}
    Y3 = np.concatenate([Y["adj"], Y["raw"], Y["adj_norm"]], axis=2)     # same reference: one pass
    for n, d in [("mert", "mert95m"), ("random", "mert95m_random")]:
        same_ref[n] = probe(reps[n], B, Y3, fold, JOBS)
        main_[n] = {k: v[..., :2] for k, v in same_ref[n].items()}
        if use_std.any():
            alt = probe(load_windows(a.cache / d, ids, std=True), B, Y["adj"], fold, JOBS)
            main_[n] = choose_by_fold(main_[n], alt, use_std, fold)
        log(f"main probe: {n}")
    dm, dr = main_["mert"]["dr2"], main_["random"]["dr2"]

    # sensitivity
    batch = (lab["batch"].to_numpy() == 2014).astype(float)
    splines = [spline_terms(mu, fold_roles(fold, k) == "train") for k in range(10)]
    sens = {}
    for n in ("mert", "random", "panns"):
        d3 = (same_ref[n] if n in same_ref else probe(reps[n], B, Y3, fold, JOBS))["dr2"]
        sens[("window mean only", n)] = d3[:, :2]
        sens[("raw s", n)] = d3[:, 2:4]
        sens[("s / Bhatia-Davis maximum", n)] = d3[:, 4:]
        sens[("spline reference", n)] = probe(reps[n], splines, Y["adj"], fold, JOBS)["dr2"]
        sens[("reference + batch", n)] = probe(reps[n], np.column_stack([B, batch]), Y["adj"], fold, JOBS)["dr2"]
        if n != "panns":
            sens[("MLP probe", n)] = mlp_probe(reps[n], B, Y["adj"], fold, main_[n]["layer"], jobs=JOBS)
        log(f"sensitivity: {n}")
    # post hoc: some PANNs units are almost always 0 in training, so single test clips
    # reach thousands of training sds and dominate the plain PANNs rows
    sens[("window mean only, z clipped at 5 (post hoc)", "panns")] = probe(
        reps["panns"], B, Y["adj"], fold, JOBS, clip=5.0)["dr2"]
    batch_only = np.array([[r2(Y["adj"][k][te, j], RidgePath(batch[:, None], B, tr).predict(
        Y["adj"][k][:, j], [1e-6], te)[0]) - main_["mert"]["r2_ref"][k, j] for j in range(2)]
        for k in range(10) for tr, te in [(fold_roles(fold, k) == "train", fold == k)]])
    sens[("batch indicator only, no embedding", "none")] = batch_only
    det = detection_check(reps["mert"][:, 6], B, Y["adj"], fold, reps["mert"], jobs=JOBS)
    log("detection check done")

    # ---- report
    L = ["# H2b probe results", "",
         "Generated by `models/probe_h2b.py`. Protocol: `docs/h2b_protocol.md`. "
         "s = rater-adjusted sd of the listeners' ratings; ΔR² = gain over the μ reference on the test fold.", ""]
    pa = [p_better(c6a["mert"][:, j] - c6a["random"][:, j]) for j in range(2)]
    L += ["## C6a: linear probe on μ (positive control)", "",
          "| dim | R² MERT | R² random MERT | P(MERT > random) | C6a |", "|---|---|---|---|---|"]
    L += [f"| {d} | {c6a['mert'][:, j].mean():.3f} | {c6a['random'][:, j].mean():.3f} | {pa[j]:.2f} | "
          f"{'pass' if pa[j] >= P_RULE else 'fail'} |" for j, d in enumerate("VA")]
    p_raw = [max(wilcoxon_greater(dm[:, j]), wilcoxon_greater(dm[:, j] - dr[:, j])) for j in range(2)]
    p_adj = holm(p_raw)
    L += ["", "## C6b: s beyond μ", "",
          "| dim | R² reference | ΔR² MERT (mean ± sd over folds) | ΔR² random | P(ΔR² > 0) | P(MERT > random) "
          "| p (Holm) | C6b |", "|---|---|---|---|---|---|---|---|"]
    verdict = []
    for j, d in enumerate("VA"):
        p1, p2 = p_better(dm[:, j]), p_better(dm[:, j] - dr[:, j])
        ok = c6b(p1, p2, p_adj[j])
        verdict.append("not interpreted (C6a fails)" if pa[j] < P_RULE else "supported" if ok else "not supported")
        L.append(f"| {d} | {main_['mert']['r2_ref'][:, j].mean():.4f} | {dm[:, j].mean():.4f} ± {dm[:, j].std(ddof=1):.4f} "
                 f"| {dr[:, j].mean():.4f} | {p1:.2f} | {p2:.2f} | {p_adj[j]:.3f} | **{verdict[-1]}** |")
    L += ["", "| dim | pooled ΔR² MERT [95 % CI] | pooled ΔR² random [95 % CI] | reliability of s | ΔR² MERT / reliability "
          "| partial ρ MERT | partial ρ random |", "|---|---|---|---|---|---|---|"]
    for j, d in enumerate("VA"):
        c, rho = [], []
        for n in ("mert", "random"):
            m = main_[n]
            c.append(pooled_gain(m["y"][:, j], m["ref"][:, j], m["pred"][:, j], fold, artist))
            rho.append(np.mean([partial_spearman(m["pred"][fold == k, j], m["y"][fold == k, j], B[fold == k])
                                for k in range(10)]))
        L.append(f"| {d} | " + " | ".join(f"{e:.4f} [{lo:.4f}, {hi:.4f}]" for e, lo, hi in c)
                 + f" | {RELIABILITY[d]:.3f} | {c[0][0] / RELIABILITY[d]:.2f} | {rho[0]:.3f} | {rho[1]:.3f} |")
    L += ["", "## Window-std pre-analysis (training clips)", "",
          "| dim | partial ρ, min to max over folds | folds passed |", "|---|---|---|"]
    L += [f"| {d} | {g['rho'].min():.3f} to {g['rho'].max():.3f} | {int(g['passed'].sum())}/10 |"
          for d, g in sorted(gate.groupby("dim"), reverse=True)]
    L += ["", "## Detection check (simulated signal, MERT)", "",
          "| dim | planted share of Var(s) | mean ΔR² found | P(ΔR² > 0) ≥ 0.75 in |", "|---|---|---|---|"]
    L += [f"| {r['dim']} | {r['planted share']:.2f} | {r['mean found dR2']:.4f} | {r['rule fires']:.0%} of runs |"
          for _, r in det.iterrows()]
    L += ["", "## Sensitivity (does not change the verdict)", "",
          "| run | features | ΔR² V, mean | median | P(> 0) V | ΔR² A, mean | median | P(> 0) A |",
          "|---|---|---|---|---|---|---|---|"]
    for (run, n), x in sorted(sens.items()):
        L.append(f"| {run} | {n} | " + " | ".join(
            f"{v.mean():.4f} | {np.median(v):.4f} | {p_better(v):.2f}" for v in x.T) + " |")
    L += ["", "## Layer curve (descriptive)", "",
          "Mean test ΔR² per layer, alpha chosen on validation.", "",
          "| layer | V MERT | V random | A MERT | A random |", "|---|---|---|---|---|"]
    cm, cr = main_["mert"]["curve"].mean(0), main_["random"]["curve"].mean(0)
    L += [f"| {i} | {cm[i, 0]:.4f} | {cr[i, 0]:.4f} | {cm[i, 1]:.4f} | {cr[i, 1]:.4f} |" for i in range(13)]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "h2b_probe.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame([{"fold": k, "dim": d, "features": n, "layer": int(m["layer"][k, j]), "alpha": m["alpha"][k, j],
                   "window_std": bool(use_std[k, j]), "r2_ref": m["r2_ref"][k, j], "r2_full": m["r2_full"][k, j],
                   "dr2": m["dr2"][k, j], "r2_mu": c6a[n][k, j]}
                  for n, m in main_.items() for k in range(10) for j, d in enumerate("VA")]
                 ).to_csv(a.out / "h2b_probe_perfold.csv", index=False, float_format="%.6f")
    print("\n".join(L))
    log("done")


if __name__ == "__main__":
    main()
