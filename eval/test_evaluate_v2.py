"""Synthetic tests for eval/evaluate_v2.py (no data needed): pytest eval/test_evaluate_v2.py"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "report"))
import evaluate_v2 as v2  # noqa: E402


def test_calibrated_sigma_gives_nominal_coverage_and_reference_ence():
    rng = np.random.default_rng(0)
    n = 20000
    s = rng.uniform(0.05, 0.3, n)
    p = rng.normal(0, 0.3, n)
    y = p + s * rng.standard_normal(n)
    cov = v2.coverage_curve(y, p, s)
    assert abs(cov["0.68"] - 0.68) < 0.01 and abs(cov["0.95"] - 0.95) < 0.006
    z = v2.z_stats(y, p, s)
    assert abs(z["z_var"] - 1) < 0.03 and abs(z["z_mean"]) < 0.02
    ref = v2.sim_reference(s, 200, np.random.default_rng(1))
    assert v2.ence(y, p, s) <= ref["ENCE_ref_95"] * 1.2
    # σ that is twice too large is clearly miscalibrated
    assert v2.ence(y, p, 2 * s) > 0.4


def test_rho_ceiling_matches_calibrated_simulation():
    rng = np.random.default_rng(2)
    s = rng.uniform(0.05, 0.3, 5000)
    e = s * rng.standard_normal(5000)
    ref = v2.sim_reference(s, 300, np.random.default_rng(3))
    rho = stats.spearmanr(s, np.abs(e))[0]
    assert ref["rho_ceiling_lo"] - 0.02 <= rho <= ref["rho_ceiling_hi"] + 0.02


def test_p_better_identical_and_dominant():
    rng = np.random.default_rng(4)
    assert v2.p_better(np.zeros(10), True, 500, rng)[0] == 0.5
    p, lo, hi = v2.p_better(np.full(10, 0.1), True, 500, rng)
    assert p == lo == hi == 1.0
    assert v2.p_better(np.full(10, 0.1), False, 500, rng)[0] == 0.0  # lower is better: B worse


def test_tost_verdicts():
    assert v2.tost((-0.01, 0.015)) == "equivalent"
    assert v2.tost((0.03, 0.08)) == "different"
    assert v2.tost((-0.01, 0.05)) == "inconclusive"


def test_aurc_orders():
    rng = np.random.default_rng(5)
    loss = rng.exponential(size=1000)
    assert v2.aurc(loss, loss) < v2.aurc(loss, rng.random(1000)) < v2.aurc(loss, -loss)
    assert v2.aurc(np.array([1.0, 3.0]), np.array([0, 1])) == pytest.approx((1 + 2) / 2)


def test_fold_r2_matches_definition():
    rng = np.random.default_rng(6)
    y, p, f = rng.normal(size=300), rng.normal(size=300), np.repeat(np.arange(3), 100)
    r2 = v2.fold_r2(y, p, f)
    for k in range(3):
        m = f == k
        assert r2[k] == pytest.approx(1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def test_helpers_agree_with_hetero_extra_metrics():
    hx = pytest.importorskip("hetero_extra_metrics")
    rng = np.random.default_rng(7)
    p = rng.random(7)
    assert np.allclose(v2.holm(p), hx.holm(p))
    x, y, z = rng.normal(size=(3, 200))
    assert v2.partial_spearman(x, y, z) == pytest.approx(hx.partial_spearman(x, y, z))


def test_grouped_bootstrap_keeps_artists_whole():
    artists = np.array(["a", "a", "b", "c", "c", "c"])
    for idx in v2.boot_indices(artists, 50, np.random.default_rng(8)):
        counts = np.bincount(idx, minlength=6)
        assert counts[0] == counts[1] and counts[3] == counts[4] == counts[5]


def test_const_sigma_uses_validation_fold_residuals_only():
    rng = np.random.default_rng(3)
    k, n = 10, 200
    fold = np.repeat(np.arange(k), n)
    scale = np.repeat(np.linspace(0.1, 0.3, k), n)  # residual SD differs per fold
    mu = rng.normal(0, 0.3, k * n)
    g = pd.DataFrame({"fold_id": fold, "mu_V": mu, "y_V": mu + scale * rng.standard_normal(k * n)})
    nll = v2.const_sigma_nll(g, "V")
    e = (g.y_V - g.mu_V).to_numpy()
    for f in range(k):
        s2 = np.mean(e[fold == (f + 1) % k] ** 2)
        ef = e[fold == f]
        assert np.isclose(nll[f], np.mean(0.5 * np.log(2 * np.pi * s2) + 0.5 * ef**2 / s2))
    # changing the test fold's own residuals must not change its σ: only the squared-error term moves
    g2 = g.copy()
    g2.loc[g2.fold_id == 4, "y_V"] += 1.0
    nll2 = v2.const_sigma_nll(g2, "V")
    assert np.allclose(nll2.drop([3, 4]), nll.drop([3, 4]))


def test_const_sigma_with_own_validation_predictions():
    rng = np.random.default_rng(4)
    k, n = 10, 50
    g = pd.DataFrame({"song_id": np.arange(k * n), "fold_id": np.repeat(np.arange(k), n),
                      "mu_V": rng.normal(size=k * n), "y_V": rng.normal(size=k * n)})
    val = pd.concat([g.loc[g.fold_id == (f + 1) % k, ["song_id", "y_V"]].assign(fold_id=f) for f in range(k)])
    val["mu_V"] = val["y_V"] + 0.1 * (1 + val["fold_id"]) * rng.choice([-1, 1], len(val))  # residual RMS = 0.1 (f + 1)
    nll = v2.const_sigma_nll(g, "V", val.set_index(["fold_id", "song_id"])[["mu_V"]])
    for f in range(k):
        s2, e = (0.1 * (f + 1)) ** 2, (g.y_V - g.mu_V)[g.fold_id == f]
        assert np.isclose(nll[f], np.mean(0.5 * np.log(2 * np.pi * s2) + 0.5 * e**2 / s2))


def _assert_tables_render(text: str) -> None:
    """Every row of a markdown table has as many cells as its header (a stray "|" breaks it on GitHub)."""
    width = None
    for ln in text.splitlines():
        width = (width or ln.count("|")) if ln.startswith("|") else None
        assert width is None or ln.count("|") == width, ln


def test_decomposition_targets_the_learned_variance():
    rng = np.random.default_rng(5)
    n = 2000
    ens, s2 = rng.uniform(0, 0.02, n), rng.uniform(0.5, 1.5, n)
    learned = 0.02 + 0.03 * s2
    g = pd.DataFrame({"fold_id": np.arange(n) % 10, "s_V": np.sqrt(s2), "s_A": np.sqrt(s2), "n_raters": 10,
                      "mu_V": rng.normal(size=n), "ens_var_V": ens, "sigma_V": np.sqrt(learned + ens),
                      "ens_var_A": ens, "sigma_A": np.sqrt(learned + ens)})
    out = v2.sigma_decomposition(g, "V")
    assert out["unique R2[s2/n]"] > 0.95 and abs(out["unique R2[ensemble var]"]) < 0.01
    assert np.isclose(out["ensemble share of sigma^2"], ens.mean() / (learned + ens).mean())
    assert v2.learns_sigma(g)
    const = (0.1 + 0.01 * g["fold_id"]) ** 2
    assert not v2.learns_sigma(g.assign(sigma_V=np.sqrt(const + ens), sigma_A=np.sqrt(const + ens)))


def _fake_project(tmp: Path, rng) -> tuple[Path, Path, list[Path]]:
    n = 400
    ids = np.arange(2, 2 + n)
    artist = np.array([f"art{i // 2}" for i in range(n)])
    fold = pd.factorize(artist)[0] % 10
    mu_v, mu_a = rng.uniform(-0.8, 0.8, (2, n))
    s = rng.uniform(0.1, 0.4, (2, n))
    labels = pd.DataFrame({"song_id": ids, "mu_V": mu_v, "mu_A": mu_a, "s_V": s[0], "s_A": s[1],
                           "s_V_adj": s[0], "s_A_adj": s[1], "n_raters": 10, "va_swap_fixed": False})
    folds = pd.DataFrame({"song_id": ids, "artist_norm": artist, "quadrant": 1, "fold": fold})
    lab_p, fold_p = tmp / "labels.csv", tmp / "folds.csv"
    labels.to_csv(lab_p, index=False)
    folds.to_csv(fold_p, index=False)
    preds = []
    for model, noise, sig in [("base_ridge", 0.3, False), ("good_ridge", 0.15, False), ("het", 0.15, True)]:
        for seed in ([0, 1, 2] if sig else [0]):
            e = noise * rng.standard_normal((2, n))
            d = pd.DataFrame({"fold_id": fold, "split_type": "artist", "seed": seed, "model": model,
                              "song_id": ids, "mu_V": mu_v + e[0], "mu_A": mu_a + e[1],
                              "sigma_V": noise if sig else np.nan, "sigma_A": noise if sig else np.nan})
            path = tmp / f"{model}__artist__seed{seed}.csv"
            d.to_csv(path, index=False)
            preds.append(path)
    return lab_p, fold_p, preds


def test_end_to_end_is_deterministic(tmp_path):
    lab, folds, preds = _fake_project(tmp_path, np.random.default_rng(9))
    outs = []
    for i in range(2):
        out, crit = tmp_path / f"m{i}.md", tmp_path / f"c{i}.md"
        cmd = [sys.executable, str(ROOT / "eval/evaluate_v2.py"), *map(str, preds), "--labels", str(lab),
               "--folds", str(folds), "--compare", "base_ridge", "good_ridge", "--out", str(out),
               "--criteria", str(crit), "--n-boot", "200", "--n-sim", "50"]
        subprocess.run(cmd, check=True, capture_output=True)
        outs.append((out.read_text(encoding="utf-8"), crit.read_text(encoding="utf-8")))
    assert outs[0] == outs[1]
    for text in outs[0]:
        _assert_tables_render(text)
    text = outs[0][0]
    assert "het_ens3 (artist)" in text and "σ decomposition" in text
    t = [ln for ln in text.splitlines() if ln.startswith("| base_ridge") and "| R2 " in ln]
    assert t and all("1.000" in ln for ln in t)  # good_ridge better in every fold


def test_criteria_c4_and_c5_run_with_default_names(tmp_path):
    rng = np.random.default_rng(11)
    lab, folds, preds = _fake_project(tmp_path, rng)
    base = pd.read_csv(preds[0])
    y = pd.read_csv(lab).set_index("song_id").loc[base.song_id]
    for model, sig in [("opensmile_deterministic_mlp", False), ("opensmile_hetero_b0.5", True)]:
        for seed in range(5):
            e = 0.15 * rng.standard_normal((2, len(base)))
            d = base.assign(model=model, seed=seed, mu_V=y.mu_V.to_numpy() + e[0], mu_A=y.mu_A.to_numpy() + e[1],
                            sigma_V=0.15 if sig else np.nan, sigma_A=0.15 if sig else np.nan)
            path = tmp_path / f"{model}__artist__seed{seed}.csv"
            d.to_csv(path, index=False)
            preds.append(path)
    crit = tmp_path / "c.md"
    cmd = [sys.executable, str(ROOT / "eval/evaluate_v2.py"), *map(str, preds), "--labels", str(lab),
           "--folds", str(folds), "--out", str(tmp_path / "m.md"), "--criteria", str(crit),
           "--n-boot", "100", "--n-sim", "20", "--no-spread"]
    subprocess.run(cmd, check=True, capture_output=True)
    _assert_tables_render(crit.read_text(encoding="utf-8"))
    lines = crit.read_text(encoding="utf-8").splitlines()
    c4 = [ln for ln in lines if ln.startswith("| C4 ")]
    c5 = [ln for ln in lines if ln.startswith("| C5 ") and "opensmile_hetero_b0.5_ens5" in ln]
    assert len(c4) == 1 and "not run" not in c4[0] and "ΔR²" in c4[0]
    assert len(c5) == 1 and "constant σ on the same μ̂" in c5[0] and "(proxy reference)" in c5[0]

    # with the fold models' own validation predictions of all 5 seeds the reference is exact
    (tmp_path / "val").mkdir()
    for path in preds[-5:]:
        d = pd.read_csv(path)
        d.assign(fold_id=(d["fold_id"] - 1) % 10).to_csv(tmp_path / "val" / path.name, index=False)
    subprocess.run(cmd, check=True, capture_output=True)
    c5 = [ln for ln in crit.read_text(encoding="utf-8").splitlines() if ln.startswith("| C5 ") and "b0.5_ens5" in ln]
    assert "own residuals" in c5[0] and "(proxy reference)" not in c5[0]
