"""H2c, step 1: train the same head on mean ratings and on individual ratings.

Protocol: docs/h2c_protocol.md. Writes everything the analysis needs to
cache/h2c/heads.npz (local): per fold the chosen layer, the ridge predicted
means, the clip statistics of the ratings, and mu/sigma of every trained head.

    python models/train_h2c.py            # 400 small trainings, on the CPU
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "data" / "audit")]
from audit_deam import adjust_raters, load_raters, swap_va  # noqa: E402
from baseline_mert import ALPHAS, fold_roles, load_mert  # noqa: E402
from src.models import HeteroscedasticMLP  # noqa: E402

CONDITIONS = ("mean", "rater")
RATINGS = ("raw", "adj")
BETAS = (0.5, 0.0)
SEEDS = 5
# src/train.py defaults (train_fold_heteroscedastic)
HIDDEN, DROPOUT, LR, DECAY, BATCH = 128, 0.2, 1e-3, 1e-4, 32
WARMUP, EPOCHS, PATIENCE, MIN_GAIN = 15, 60, 10, 1e-4
SIGMA_MIN, SIGMA_MAX_FACTOR = 0.01, 2.0


# --------------------------------------------------------------------- ratings
def clip_stats(rr: pd.DataFrame, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, variance (ddof 0) and variance (ddof 1) of each clip's ratings on [-1, 1]; columns V, A."""
    g = rr.assign(V=(rr["V"] - 5) / 4, A=(rr["A"] - 5) / 4).groupby("song_id")[["V", "A"]]
    return tuple(x.loc[ids].to_numpy() for x in (g.mean(), g.var(ddof=0), g.var(ddof=1)))


def load_ratings(raw: Path, lab: pd.DataFrame) -> pd.DataFrame:
    files = [p for p in raw.rglob("*.csv") if "each rater" in p.as_posix() and "song_level" in p.as_posix()]
    ids = lab.index.to_numpy()
    rr = load_raters(files)
    rr = rr[rr["song_id"].isin(ids)]
    return swap_va(rr, set(ids[lab["va_swap_fixed"].to_numpy(bool)]), [("V", "A")]).reset_index(drop=True)


# ----------------------------------------------------------------------- ridge
def ridge_path(X: np.ndarray, y: np.ndarray, fit: np.ndarray, alphas) -> np.ndarray:
    """(alphas, N, 2) ridge predictions; standardised and centred on the `fit` clips."""
    sd = X[fit].std(0)
    Z = (X - X[fit].mean(0)) / np.where(sd > 0, sd, 1.0)
    ev, V = np.linalg.eigh(Z[fit].T @ Z[fit])
    ZV, ym = Z @ V, y[fit].mean(0)
    g = ZV[fit].T @ (y[fit] - ym)
    return np.stack([ym + ZV @ (g / (np.clip(ev, 0, None) + a)[:, None]) for a in alphas])


def layer_and_mu(E: np.ndarray, y: np.ndarray, fold: np.ndarray, k: int) -> tuple[int, np.ndarray]:
    """Layer with the lowest validation RMSE averaged over V and A (alpha per dimension), and
    the predicted means of every clip: training clips by leaving out one training fold at a
    time, validation and test clips from the ridge on all 8 training folds."""
    role = fold_roles(fold, k)
    tr, va = role == "train", role == "val"
    best = (np.inf, None, None, None)
    for layer in range(E.shape[1]):
        X = E[:, layer].astype(np.float64)
        P = ridge_path(X, y, tr, ALPHAS)
        rmse = np.sqrt(((P[:, va] - y[va]) ** 2).mean(1))
        i = rmse.argmin(0)
        score = rmse[i, [0, 1]].mean()
        if score < best[0]:
            best = (score, layer, i, np.column_stack([P[i[0], :, 0], P[i[1], :, 1]]))
    _, layer, i, mu = best
    X = E[:, layer].astype(np.float64)
    for f in np.unique(fold[tr]):
        out = tr & (fold == f)
        P = ridge_path(X, y, tr & ~out, ALPHAS[i])
        mu[out] = np.column_stack([P[0, out, 0], P[1, out, 1]])
    return layer, mu


# ------------------------------------------------------------------------ head
def clip_nll(mu, sigma, m, v, beta: float = 0.0):
    """Mean Gaussian (beta-)NLL over a clip's ratings with mean m and variance v (ddof 0).
    With v = 0 this is src.models.gaussian_nll_loss on the mean rating."""
    var = torch.clamp(sigma**2, min=1e-6)
    loss = 0.5 * (torch.log(var) + ((m - mu) ** 2 + v) / var)
    if beta > 0:
        loss = loss * var.detach() ** beta
    return loss.mean()


def train_head(X: np.ndarray, m: np.ndarray, v: np.ndarray, role: np.ndarray, seed: int, beta: float) -> dict:
    """Same procedure as src/train.py:train_fold_heteroscedastic, with the clip-averaged loss."""
    tr, va = role == "train", role == "val"
    sd = X[tr].std(0)
    Z = torch.tensor((X - X[tr].mean(0)) / np.where(sd > 0, sd, 1.0), dtype=torch.float32)
    M, S = torch.tensor(m, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)
    sigma_max = SIGMA_MAX_FACTOR * np.sqrt(m[tr].var(0) + v[tr].mean(0))      # sd of the training target
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = HeteroscedasticMLP(X.shape[1], HIDDEN, DROPOUT, SIGMA_MIN, sigma_max)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    itr, iva = torch.tensor(np.flatnonzero(tr)), torch.tensor(np.flatnonzero(va))
    best, state, wait, best_epoch = np.inf, copy.deepcopy(net.state_dict()), 0, WARMUP
    for epoch in range(1, WARMUP + EPOCHS + 1):
        net.train()
        for idx in itr[torch.randperm(len(itr), generator=gen)].split(BATCH):
            opt.zero_grad()
            mu, sigma = net(Z[idx])
            loss = (torch.nn.functional.mse_loss(mu, M[idx]) if epoch <= WARMUP
                    else clip_nll(mu, sigma, M[idx], S[idx], beta))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        if epoch <= WARMUP:
            continue
        net.eval()
        with torch.no_grad():
            val = clip_nll(*net(Z[iva]), M[iva], S[iva]).item()
        if val < best - MIN_GAIN:
            best, state, wait, best_epoch = val, copy.deepcopy(net.state_dict()), 0, epoch
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        mu, sigma = (x.numpy().astype(np.float64) for x in net(Z))
    near = 0.05 * (sigma_max - SIGMA_MIN)
    te = role == "test"
    return {"mu": mu, "sigma": sigma, "epoch": best_epoch,
            "near_bound": float(((sigma[te] <= SIGMA_MIN + near) | (sigma[te] >= sigma_max - near)).mean())}


def _job(X, m, v, role, seed, beta):
    torch.set_num_threads(1)
    return train_head(X, m, v, role, seed, beta)


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--folds", type=Path, default=ROOT / "splits/folds_artist.csv")
    ap.add_argument("--cache", type=Path, default=ROOT / "cache/mert95m")
    ap.add_argument("--out", type=Path, default=ROOT / "cache/h2c/heads.npz")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    folds = pd.read_csv(a.folds).sort_values("song_id")
    ids, fold = folds["song_id"].to_numpy(), folds["fold"].to_numpy()
    lab = pd.read_csv(a.labels).set_index("song_id").loc[ids]
    if int(lab["va_swap_fixed"].sum()) != 744:
        raise ValueError("labels file does not carry the 2013 V/A fix")
    y = lab[["mu_V", "mu_A"]].to_numpy()
    E = load_mert(a.cache, ids)
    rr = load_ratings(a.raw, lab)

    N = len(ids)
    layers, mu_ridge = np.zeros(10, int), np.zeros((10, N, 2))
    stats = np.zeros((10, len(RATINGS), 3, N, 2))                 # fold, rating type, (m, v, w)
    for k in range(10):
        layers[k], mu_ridge[k] = layer_and_mu(E, y, fold, k)
        train_ids = set(ids[fold_roles(fold, k) == "train"])
        stats[k, 0] = clip_stats(rr, ids)
        stats[k, 1] = clip_stats(adjust_raters(rr, scale=True, fit_clips=train_ids), ids)
    print(f"[{time.time() - t0:4.0f}s] layers per fold: {layers.tolist()}", flush=True)

    keys = [(r, c, b, s, k) for r in range(2) for c in range(2) for b in range(2)
            for s in range(SEEDS) for k in range(10)]
    res = Parallel(n_jobs=a.jobs)(delayed(_job)(
        E[:, layers[k]], stats[k, r, 0], stats[k, r, 1] * (CONDITIONS[c] == "rater"),
        fold_roles(fold, k), s, BETAS[b]) for r, c, b, s, k in keys)
    shape = (2, 2, 2, SEEDS, 10)                                   # rating type, condition, beta, seed, fold
    out = {n: np.stack([q[n] for q in res]).reshape(*shape, *np.shape(res[0][n]))
           for n in ("mu", "sigma", "epoch", "near_bound")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, ids=ids, fold=fold, layers=layers, mu_ridge=mu_ridge, stats=stats, **out)
    print(f"[{time.time() - t0:4.0f}s] {len(keys)} heads saved to {a.out}")


if __name__ == "__main__":
    main()
