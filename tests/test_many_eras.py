"""
v2.10: many eras (era-windowed histograms), no NaN bin without missing values, feature-major
upload, era-parallel split kernel, new hyperparameters (empty_bin_rule, leaf_l2_reg) and the
deterministic=False default.
"""
import pickle
import threading

import numpy as np
import pytest
import torch

import warpgbm.binning as binning
from warpgbm import WarpGBM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _data(n=12000, f=24, eras=200, seed=0, sort=True, nan=0.0, bins=7):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, bins, size=(n, f)).astype(np.int8)
    if nan:
        X[rng.random(X.shape) < nan] = -1
    era = rng.integers(0, eras, size=n).astype(np.int32)
    if sort:
        era = np.sort(era)
    y = (0.4 * X[:, 0] - 0.3 * X[:, 5] + 0.2 * (X[:, 2] > 3) + rng.standard_t(4, size=n)).astype(np.float32)
    return X, y, era


def _model(**kw):
    p = dict(num_bins=7, max_depth=4, n_estimators=12, min_child_weight=5, colsample_bytree=0.8,
             random_state=0, prebinned=True, verbose=False, deterministic=True)
    p.update(kw)
    return WarpGBM(**p)


@pytest.fixture
def fixed_tile_rows(monkeypatch):
    # Same tile size (hence the same fixed-point scales) with and without era windows
    monkeypatch.setattr(WarpGBM, "_tile_rows", staticmethod(lambda w, b: 1024))


def test_defaults_and_old_pickles():
    m = WarpGBM()
    assert m.deterministic is False
    assert m.empty_bin_rule == "era" and m.leaf_l2_reg is None
    # Instances pickled before these attributes existed keep the old behaviour
    state = dict(m.__dict__)
    for name in ("deterministic", "empty_bin_rule", "leaf_l2_reg"):
        state.pop(name)
    old = WarpGBM.__new__(WarpGBM)
    old.__setstate__(state)
    assert old.deterministic is True and old.empty_bin_rule == "era" and old.leaf_l2_reg is None


def test_new_hyperparameters_are_validated():
    with pytest.raises(ValueError):
        WarpGBM(empty_bin_rule="feature")
    with pytest.raises(ValueError):
        WarpGBM(leaf_l2_reg=-1.0)
    with pytest.raises(TypeError):
        WarpGBM(leaf_l2_reg="0")


def test_save_load_keeps_new_hyperparameters(tmp_path):
    X, y, era = _data(n=3000, eras=5)
    m = _model(empty_bin_rule="node", leaf_l2_reg=0.0, deterministic=False).fit(X, y, era_id=era)
    path = str(tmp_path / "m.pkl")
    m.save_model(path)
    loaded = WarpGBM().load_model(path)
    assert (loaded.empty_bin_rule, loaded.leaf_l2_reg, loaded.deterministic) == ("node", 0.0, False)
    np.testing.assert_array_equal(loaded.predict(X), m.predict(X))


@pytest.mark.parametrize("eras", [200, 700, 1000])
def test_era_windows_give_the_same_forest(eras, fixed_tile_rows, monkeypatch):
    X, y, era = _data(eras=eras)
    windowed = _model().fit(X, y, era_id=era)
    stats = windowed.fit_stats_
    assert stats["era_blocks"] > 1 and stats["hist_features_per_block"] == 8
    assert stats["era_window"] * stats["era_blocks"] >= eras
    monkeypatch.setattr(WarpGBM, "_era_window_min_eras", 10**9)
    plain = _model().fit(X, y, era_id=era)
    assert plain.fit_stats_["era_blocks"] == 1
    assert plain.forest == windowed.forest
    np.testing.assert_array_equal(
        plain.get_per_era_feature_importance(normalize=False),
        windowed.get_per_era_feature_importance(normalize=False),
    )


def test_unsorted_eras_and_row_order(fixed_tile_rows):
    X, y, era = _data(eras=300, sort=False)
    a = _model().fit(X, y, era_id=era)
    perm = np.random.default_rng(3).permutation(len(y))
    b = _model().fit(X[perm], y[perm], era_id=era[perm])
    # Histograms are order independent, but the base score (float mean of y) is not exactly:
    # the fits agree up to float effects, and train_predictions_ follow the input row order
    assert np.corrcoef(b.train_predictions_.ravel(), a.train_predictions_[perm].ravel())[0, 1] > 0.999
    np.testing.assert_allclose(b.predict(X), a.predict(X), atol=0.05)


@pytest.mark.parametrize("eras", [1, 3, 100, 700])
def test_deterministic_repeats_graphs_and_threads(eras, monkeypatch):
    X, y, era = _data(eras=eras, nan=0.02)
    ref = _model().fit(X, y, era_id=era)
    again = _model().fit(X, y, era_id=era)
    assert again.forest == ref.forest
    np.testing.assert_array_equal(again.predict(X), ref.predict(X))
    results = [None, None]

    def run(i):
        results[i] = _model().fit(X, y, era_id=era)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r.forest == ref.forest for r in results)
    monkeypatch.setattr(WarpGBM, "_use_cuda_graphs", False)
    eager = _model().fit(X, y, era_id=era)
    assert eager.forest == ref.forest


def test_fast_mode_many_eras_close_to_deterministic():
    X, y, era = _data(eras=581)
    det = _model().fit(X, y, era_id=era)
    fast = _model(deterministic=False).fit(X, y, era_id=era)
    assert np.corrcoef(det.predict(X), fast.predict(X))[0, 1] > 0.98


def test_no_nan_bin_without_missing_values():
    X, y, era = _data(eras=20)
    m = _model().fit(X, y, era_id=era)
    assert m.has_missing_ is False and m.fit_stats_["hist_bins"] == 7
    assert all(not n["nan_left"] for t in m.forest for n in _splits(t))
    # A NaN at predict time goes right (same as an unseen category)
    Xn = X.copy()
    Xn[:, :] = -1
    assert np.all(np.isfinite(m.predict(Xn)))

    Xm, ym, em = _data(eras=20, nan=0.05)
    mm = _model().fit(Xm, ym, era_id=em)
    assert mm.has_missing_ is True and mm.fit_stats_["hist_bins"] == 8
    # Warm start: a fit with missing values continues a model trained without them
    m.warm_start = True
    m.n_estimators = 20
    m.fit(Xm, ym, era_id=em)
    assert m.has_missing_ is True and len(m.forest) == 20


def _splits(node):
    if "leaf_value" in node:
        return []
    return [node] + _splits(node["left"]) + _splits(node["right"])


def test_more_bins_than_used_never_split_on_empty_bins():
    # 7-bin data with num_bins = 15 (bins 7 … 14 empty): the same splits are possible
    X, y, era = _data(eras=30)
    m7 = _model().fit(X, y, era_id=era)
    m15 = _model(num_bins=15).fit(X, y, era_id=era)
    assert max(n["bin"] for t in m15.forest for n in _splits(t)) <= 5
    assert np.corrcoef(m7.predict(X), m15.predict(X))[0, 1] > 0.999


def test_empty_bin_rule_node_is_close_to_era_rule():
    X, y, era = _data(eras=150)
    a = _model(empty_bin_rule="era").fit(X, y, era_id=era)
    b = _model(empty_bin_rule="node").fit(X, y, era_id=era)
    assert np.corrcoef(a.predict(X), b.predict(X))[0, 1] > 0.95


def test_leaf_l2_reg_zero_gives_unshrunk_leaves():
    X, y, era = _data(n=4000, eras=1)
    kw = dict(max_depth=1, n_estimators=1, learning_rate=1.0, L2_reg=1e4, colsample_bytree=1.0)
    shrunk = _model(**kw).fit(X, y)
    plain = _model(leaf_l2_reg=0.0, **kw).fit(X, y)
    tree = plain.forest[0]
    assert tree["feature"] == shrunk.forest[0]["feature"]  # split gain still uses L2_reg
    left = X[:, tree["feature"]] <= tree["bin"]
    base = y.mean()
    expected = np.where(left, y[left].mean(), y[~left].mean())
    np.testing.assert_allclose(plain.predict(X), expected, rtol=1e-4, atol=1e-4)
    # L2_reg = 1e4 shrinks the leaves of a few thousand rows a lot
    assert np.abs(shrunk.predict(X) - base).max() < 0.5 * np.abs(expected - base).max()


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint8])
def test_feature_major_upload_matches(order, dtype, monkeypatch):
    rng = np.random.default_rng(1)
    low = 0 if dtype == np.uint8 else -1
    X = rng.integers(low, 9, size=(5003, 33)).astype(dtype)
    X = np.asfortranarray(X) if order == "F" else X
    monkeypatch.setattr(binning, "_UPLOAD_BLOCK_BYTES", 33 * 700 + 3)  # several blocks
    fm = binning._prebinned_to_gpu_fm(X, 9, "cuda")
    assert torch.equal(fm, binning._prebinned_to_gpu(X, 9, "cuda").T)
    bad = X.copy()
    bad[4000, 7] = 9
    with pytest.raises(ValueError, match="column 7"):
        binning._prebinned_to_gpu_fm(bad, 9, "cuda")


def test_raw_and_prebinned_training_paths_agree():
    rng = np.random.default_rng(2)
    Xf = rng.normal(size=(4000, 8)).astype(np.float32)
    Xf[rng.random(Xf.shape) < 0.03] = np.nan
    y = (np.nan_to_num(Xf[:, 0]) + rng.normal(size=4000)).astype(np.float32)
    raw = WarpGBM(num_bins=16, max_depth=3, n_estimators=10, random_state=0, verbose=False,
                  deterministic=True).fit(Xf, y)
    bins = binning.apply_bins(Xf, raw.bin_edges)  # numpy in, numpy out
    pre = WarpGBM(num_bins=16, max_depth=3, n_estimators=10, random_state=0, verbose=False,
                  deterministic=True, prebinned=True).fit(bins, y)
    assert pre.forest == raw.forest


def test_staged_predict_matches_predict_many_eras():
    X, y, era = _data(eras=581)
    m = _model(deterministic=False, n_estimators=20).fit(X, y, era_id=era)
    staged = list(m.staged_predict(X, rounds=[5, 10, 20]))
    for r, p in zip([5, 10, 20], staged):
        np.testing.assert_allclose(p, m.predict(X, num_trees=r), rtol=1e-6, atol=1e-6)


def test_pickle_round_trip_many_eras():
    X, y, era = _data(eras=300)
    m = _model().fit(X, y, era_id=era)
    clone = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(clone.predict(X), m.predict(X))
    assert clone.fit_stats_["era_blocks"] == m.fit_stats_["era_blocks"]


@pytest.mark.parametrize("eras, colsample", [(1, 0.5), (200, 0.8), (3, 1.0)])
def test_row_major_bins_give_the_same_forest(eras, colsample, monkeypatch):
    X, y, era = _data(eras=eras, f=37)  # 37 features: padded to a multiple of 8
    kw = dict(max_depth=6, colsample_bytree=colsample)
    with_rm = _model(**kw).fit(X, y, era_id=era)
    assert with_rm.fit_stats_["row_major_bins"]
    monkeypatch.setattr(WarpGBM, "_row_major_from_level", None)
    without = _model(**kw).fit(X, y, era_id=era)
    assert not without.fit_stats_["row_major_bins"]
    assert with_rm.forest == without.forest
