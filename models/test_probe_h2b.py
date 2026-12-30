"""Tests for models/probe_h2b.py (synthetic data only).

    python -m pytest models/test_probe_h2b.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_h2b as p  # noqa: E402

RNG = np.random.default_rng(0)
N = 600
FOLD = np.arange(N) % 10
MU = RNG.uniform(-0.8, 0.8, (N, 2))
X = RNG.normal(size=(N, 2, 20))          # 2 layers, 20 features


def test_infinite_penalty_reduces_to_reference():
    B = p.reference_terms(MU)
    y = B @ np.arange(1, 7) + RNG.normal(size=N)
    tr = FOLD < 8
    path = p.RidgePath(X[:, 0], B, tr)
    ref = B @ np.linalg.lstsq(B[tr], y[tr], rcond=None)[0]
    np.testing.assert_allclose(path.predict(y, [1e14])[0], ref, atol=1e-6)


def test_path_matches_joint_ridge_with_unpenalised_reference():
    B = p.reference_terms(MU)
    y = X[:, 0, 0] + MU[:, 0] ** 2 + RNG.normal(size=N)
    tr = FOLD < 8
    Z = (X[:, 0] - X[tr, 0].mean(0)) / X[tr, 0].std(0)
    D = np.hstack([B, Z])
    P = np.diag([0.0] * B.shape[1] + [30.0] * Z.shape[1])
    want = D @ np.linalg.solve(D[tr].T @ D[tr] + P, D[tr].T @ y[tr])
    np.testing.assert_allclose(p.RidgePath(X[:, 0], B, tr).predict(y, [30.0])[0], want, atol=1e-8)


def test_test_fold_labels_do_not_change_predictions():
    B = p.reference_terms(MU)
    y = X[:, 1, 3] + RNG.normal(size=N)
    a = p.probe(X, B, np.tile(y, (10, 1)), FOLD)
    Y = np.tile(y, (10, 1))
    for k in range(10):
        Y[k, FOLD == k] = 99.0 + np.arange((FOLD == k).sum())
    np.testing.assert_allclose(a["pred"], p.probe(X, B, Y, FOLD)["pred"])


def test_probe_finds_planted_layer_and_signal():
    B = p.reference_terms(MU)
    y = 0.8 * X[:, 1, 3] + MU[:, 0] ** 2 + RNG.normal(size=N)
    r = p.probe(X, B, np.tile(y, (10, 1)), FOLD)
    assert (r["layer"] == 1).all()
    assert (r["dr2"] > 0.2).all()


def test_probe_reports_no_gain_when_signal_is_only_mu():
    B = p.reference_terms(MU)
    y = MU[:, 0] ** 2 + 0.1 * RNG.normal(size=N)
    assert abs(p.probe(X, B, np.tile(y, (10, 1)), FOLD)["dr2"].mean()) < 0.01


def test_p_better_counts_ties_as_half():
    assert p.p_better(np.array([1.0, 0.0, -1.0, 2.0])) == pytest.approx(0.625)


def test_holm_two_tests():
    np.testing.assert_allclose(p.holm([0.03, 0.02]), [0.04, 0.04])


@pytest.mark.parametrize("p_ref,p_rand,p_adj,want", [
    (0.8, 0.8, 0.01, True), (0.7, 0.8, 0.01, False), (0.8, 0.7, 0.01, False), (0.8, 0.8, 0.06, False)])
def test_c6b_needs_all_three_conditions(p_ref, p_rand, p_adj, want):
    assert p.c6b(p_ref, p_rand, p_adj) is want


def test_window_std_gate():
    B = p.reference_terms(MU)
    dyn = RNG.uniform(size=N)
    tr = FOLD < 8
    s = 1 + 0.5 * dyn + 0.3 * RNG.normal(size=N)
    assert p.std_gate(dyn, s, s, B, tr)["passed"]
    assert not p.std_gate(dyn, -s, -s, B, tr)["passed"]
    assert not p.std_gate(dyn, s, -s, B, tr)["passed"]          # normalised s disagrees


def test_grouped_bootstrap_brackets_pooled_gain():
    y = RNG.normal(size=N)
    for k in range(10):                 # the gain is measured around fold means
        y[FOLD == k] -= y[FOLD == k].mean()
    est, lo, hi = p.pooled_gain(y, np.zeros(N), 0.5 * y, FOLD, np.arange(N) // 3, 500)
    assert lo < est < hi and est == pytest.approx(0.75, abs=1e-9)


def test_mlp_probe_finds_planted_signal():
    B = p.reference_terms(MU)
    y = X[:, 1, 3] + 0.3 * RNG.normal(size=N)
    Y = np.repeat(np.column_stack([y, RNG.normal(size=N)])[None], 10, 0)
    d = p.mlp_probe(X, B, Y, FOLD, np.ones((10, 2)), seeds=1, epochs=15)
    assert d[:, 0].mean() > 0.4
    assert d[:, 1].mean() < 0.05


def test_detection_check_separates_strong_signal_from_none():
    B = p.reference_terms(MU)
    Y = np.repeat(RNG.normal(size=(1, N, 2)), 10, 0)
    d = p.detection_check(X[:, 0], B, Y, FOLD, X, shares=(0.0, 0.5), n_sim=10).set_index(["dim", "planted share"])
    assert d.loc[("V", 0.5), "rule fires"] == 1.0
    assert d.loc[("V", 0.5), "mean found dR2"] == pytest.approx(0.45, abs=0.1)
    assert d.loc[("V", 0.0), "rule fires"] < 0.6


def test_clip_bounds_the_effect_of_a_nearly_constant_feature():
    B = p.reference_terms(MU)
    y = RNG.normal(size=N)
    x = X[:, 0].copy()
    x[:, 0] = 0.0
    x[0, 0], x[9, 0] = 1e-3, 100.0       # clip 0 trains, clip 9 (fold 9) is tested
    tr = FOLD < 8
    raw = p.RidgePath(x, B, tr).predict(y, [0.1])[0]
    cut = p.RidgePath(x, B, tr, clip=5.0).predict(y, [0.1])[0]
    ref = p.RidgePath(x, B, tr).reference(y)
    assert abs(raw[9] - ref[9]) > 100
    assert abs(cut[9] - ref[9]) < 5
