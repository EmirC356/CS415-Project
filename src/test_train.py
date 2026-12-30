"""Synthetic test for src/train.py outputs (no data needed): pytest src/test_train.py"""

import numpy as np
import pandas as pd
import pytest

from src import train


@pytest.mark.parametrize("model", ["heteroscedastic_mlp", "deterministic_mlp", "ridge"])
def test_split_name_and_validation_predictions(tmp_path, monkeypatch, model):
    n = 200
    rng = np.random.default_rng(0)
    folds = pd.DataFrame({"song_id": np.arange(n), "fold": np.arange(n) % 10})
    X = rng.normal(size=(n, 5)).astype(np.float32)
    data = {"X": X, "y_mean": 0.3 * X[:, :2], "song_ids": folds["song_id"].to_numpy(), "splits": folds}
    monkeypatch.setattr(train, "load_dataset", lambda **kw: data)
    monkeypatch.chdir(tmp_path)
    kw = dict(model_type=model, epochs_warmup=1, epochs_nll=2, hidden_dim=8, device_name="cpu")
    train.run_cross_validation(splits_path="splits/folds_random.csv", **kw)
    train.run_cross_validation(**kw)

    pred = tmp_path / "results" / "predictions"
    for split in ("artist", "random"):
        test, = [pd.read_csv(p) for p in pred.glob(f"*__{split}__seed0.csv")]
        val, = [pd.read_csv(p) for p in (pred / "val").glob(f"*__{split}__seed0.csv")]
        assert set(test["split_type"]) == set(val["split_type"]) == {split}
        assert list(test.columns) == list(val.columns) and not val.isna().any().any()
        assert sorted(val["song_id"]) == list(range(n))
        assert (val["song_id"] % 10 == (val["fold_id"] + 1) % 10).all()

    with pytest.raises(ValueError, match="folds_artist.csv"):
        train.run_cross_validation(splits_path="other.csv", **kw)


def test_scale_features_clips_only_panns():
    from src.train import scale_features

    rng = np.random.default_rng(0)
    train = rng.normal(size=(200, 3)).astype(np.float32)
    outlier = np.full((1, 3), 1e4, dtype=np.float32)
    tr, te = scale_features("panns", train, outlier)
    assert np.allclose(tr.mean(0), 0, atol=1e-5) and np.allclose(te, 5.0)
    assert (scale_features("opensmile", train, outlier)[1] > 1000).all()
