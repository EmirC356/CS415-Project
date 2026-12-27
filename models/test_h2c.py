"""Tests for models/train_h2c.py and models/analyse_h2c.py (synthetic data only).

    python -m pytest models/test_h2c.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models")]
import analyse_h2c as a  # noqa: E402
import train_h2c as t  # noqa: E402
from src.models import gaussian_nll_loss  # noqa: E402

RNG = np.random.default_rng(0)
N = 1000
FOLD = np.arange(N) % 10


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_clip_loss_equals_mean_loss_over_single_ratings(beta):
    r = torch.tensor(RNG.normal(size=(6, 10, 2)))
    mu, sig = torch.tensor(RNG.normal(size=(6, 2))), torch.tensor(RNG.uniform(0.2, 1, (6, 2)))
    want = gaussian_nll_loss(mu[:, None], sig[:, None], r, beta=beta)
    got = t.clip_nll(mu, sig, r.mean(1), r.var(1, unbiased=False), beta)
    assert got.item() == pytest.approx(want.item(), rel=1e-9)


def test_clip_loss_with_zero_variance_is_cems_loss():
    mu, sig, m = (torch.tensor(RNG.uniform(0.2, 1, (5, 2))) for _ in range(3))
    assert t.clip_nll(mu, sig, m, torch.zeros(5, 2), 0.5).item() == pytest.approx(
        gaussian_nll_loss(mu, sig, m, beta=0.5).item(), rel=1e-9)


def test_clip_stats_match_the_ratings_and_the_scale():
    rr = pd.DataFrame({"song_id": [1, 1, 2, 2], "worker": list("abab"), "V": [1, 9, 5, 5], "A": [5, 7, 3, 3]})
    m, v, w = t.clip_stats(rr, np.array([2, 1]))
    np.testing.assert_allclose(m, [[0, -0.5], [0, 0.25]])
    np.testing.assert_allclose(v, [[0, 0], [1, 0.0625]])
    np.testing.assert_allclose(w, 2 * v)


def test_heads_learn_their_own_error_level():
    X = RNG.normal(size=(N, 8)).astype(np.float32)
    m = np.column_stack([0.3 * X[:, 0], 0.3 * X[:, 1]]) + 0.1 * RNG.normal(size=(N, 2))
    v = np.full((N, 2), 0.16)
    role = t.fold_roles(FOLD, 0)
    a_, b_ = (t.train_head(X, m, x, role, seed=0, beta=0.5) for x in (np.zeros_like(v), v))
    te = role == "test"
    assert np.median(a_["sigma"][te]) == pytest.approx(0.1, abs=0.04)
    assert np.median(b_["sigma"][te]) == pytest.approx(np.sqrt(0.17), abs=0.06)


def test_training_never_uses_test_targets():
    X = RNG.normal(size=(200, 5)).astype(np.float32)
    m, v = RNG.normal(size=(200, 2)), RNG.uniform(size=(200, 2))
    role = t.fold_roles(np.arange(200) % 10, 3)
    m2, v2 = m.copy(), v.copy()
    m2[role == "test"], v2[role == "test"] = 50, 50
    a_, b_ = t.train_head(X, m, v, role, 1, 0.5), t.train_head(X, m2, v2, role, 1, 0.5)
    np.testing.assert_array_equal(a_["mu"], b_["mu"])
    np.testing.assert_array_equal(a_["sigma"], b_["sigma"])


def test_ridge_picks_the_informative_layer_and_predicts_training_clips_out_of_sample():
    E = RNG.normal(size=(N, 3, 400))
    y = np.column_stack([E[:, 1, 0], E[:, 1, 1]]) + RNG.normal(size=(N, 2))
    layer, mu = t.layer_and_mu(E, y, FOLD, 0)
    assert layer == 1
    tr = t.fold_roles(FOLD, 0) == "train"
    in_, out = np.mean((mu - y)[tr] ** 2), np.mean((mu - y)[~tr] ** 2)
    assert in_ == pytest.approx(out, rel=0.25)      # an in-sample fit would be far lower
    y2 = y.copy()
    y2[FOLD == 0] = 99
    np.testing.assert_array_equal(mu, t.layer_and_mu(E, y2, FOLD, 0)[1])


def spread_data(knows, n=N):
    """Variance = f(mu-hat) x clip-specific part; `knows` = correlation of the heads with that part."""
    mu = RNG.uniform(-0.6, 0.6, (n, 2))
    z = RNG.normal(size=n)
    p = knows * z + np.sqrt(1 - knows**2) * RNG.normal(size=n)
    base = 0.12 * np.exp(0.5 * mu[:, 0] - mu[:, 1] ** 2)
    w = (RNG.normal(size=(n, 10)) * np.sqrt(base * np.exp(0.4 * z))[:, None]).var(1, ddof=1)
    return mu, base * np.exp(0.4 * knows * p), w


def test_reference_recovers_spread_that_depends_on_mu():
    mu, _, w = spread_data(0.0)
    r = a.fit_reference(a.quadratic(mu), w, FOLD < 8)
    true = 0.12 * np.exp(0.5 * mu[:, 0] - mu[:, 1] ** 2 + 0.08)
    assert np.corrcoef(np.log(r), np.log(true))[0, 1] > 0.8


def test_rule_finds_clip_information_and_ignores_mu_information():
    good, none = [], []
    for k in range(10):
        va, te = FOLD == (k + 1) % 10, FOLD == k
        for knows, out in ((1.0, good), (0.0, none)):
            if k == 0:
                out.append(spread_data(knows))
            mu, d, w = out[0]
            r = a.fit_reference(a.quadratic(mu), w, ~va & ~te)
            out.append(a.fold_gain(d, r, w, va, te)["gain"])
    assert a.p_better(np.array(good[1:])) >= 0.75
    assert np.mean(none[1:]) < 0.002


def test_fold_gain_is_zero_when_heads_equal_the_reference():
    _, d, w = spread_data(0.5)
    g = a.fold_gain(d, d.copy(), w, FOLD == 1, FOLD == 0)
    assert g["gain"] == 0.0


def test_floor_handles_negative_differences():
    _, d, w = spread_data(0.5)
    d[:300] = -0.1
    g = a.fold_gain(d, np.full(N, 0.12), w, FOLD == 1, FOLD == 0)
    assert np.isfinite(g["gain"]) and g["floored"] == pytest.approx(0.3, abs=0.02)


def test_coverage_of_single_ratings():
    y, k = RNG.normal(size=20000), np.repeat(np.arange(10), 2000)
    np.testing.assert_allclose(a.coverage(y, np.zeros(20000), np.ones(20000), k), [0.68, 0.95], atol=0.01)


def test_ensemble_separates_member_variance_from_seed_variance():
    mu, sig = np.array([[0.0], [2.0]]), np.array([[1.0], [3.0]])
    m, member, total = a.ensemble(mu, sig)
    assert (m[0], member[0], total[0]) == (1.0, 5.0, 6.0)


def test_wilcoxon_and_ties():
    assert a.wilcoxon_greater(np.zeros(10)) == 1.0
    assert a.p_better(np.zeros(10)) == 0.5
    np.testing.assert_allclose(a.holm([0.03, 0.02]), [0.04, 0.04])


def test_ceiling_interval_covers_known_reliability():
    n, k = 1500, 10
    same = RNG.normal(size=(n, k))                                   # every clip has the same spread
    differ = same * np.exp(0.5 * RNG.normal(size=n))[:, None]
    lo = a.sd_ceiling(same, splits=20, boots=100)
    hi = a.sd_ceiling(differ, splits=20, boots=100)
    assert lo[1] == 0.0 and lo[2] < 0.4
    true = np.corrcoef(differ.std(1, ddof=1), (RNG.normal(size=(n, k)) * (differ / same)).std(1, ddof=1))[0, 1] ** 0.5
    assert hi[1] - 0.02 <= true <= hi[2] + 0.02
