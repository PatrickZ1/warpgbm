"""
Benchmark of training on large, pre-binned data with many eras (the DataCrunch workload):
by default 1.2M rows x 1150 int8 features with 7 bins, K = 1 regression, rows sorted by era.

    python benchmarks/bench_many_eras.py                         # eras 1 / 23 / 146 / 581, depth 6
    python benchmarks/bench_many_eras.py --eras 581 --depth 4 6 8 10 --colsample 0.2 0.5
    python benchmarks/bench_many_eras.py --rows 300000 --features 400   # smaller GPUs
    python benchmarks/bench_many_eras.py --bins 7 15 31 --cont-features 50   # more bins (see FORK_CHANGES)
    python benchmarks/bench_many_eras.py --det                   # deterministic=True as well
    python benchmarks/bench_many_eras.py --save a.npz / --compare a.npz b.npz

The data imitate the real workload: features are round(u * 6) of correlated uniforms (so bins 0
and 6 are half-width, many near-duplicate features), the target is weak and heavy-tailed, eras
are consecutive blocks of rows. --cont-features K replaces K features by quantile bins of
continuous values with --bins bins (the other features keep 7 bins, i.e. empty bins above 6).

Prints one JSON line per configuration: ms per tree (fit of n trees minus a fit of 8 trees),
setup seconds, peak GPU memory, the histogram plan (era window, features per block, levels that
did not fit into the memory budget). Run with PYTHONPATH=<repo> to benchmark the working tree
rather than the installed package.
"""
import argparse
import inspect
import json
import time

import numpy as np
import torch

from warpgbm import WarpGBM

_HAS = set(inspect.signature(WarpGBM.__init__).parameters)


def make_data(rows, features, eras, seed=0, cont_features=0, cont_bins=7):
    rng = np.random.default_rng(seed)
    n_factors = max(1, features // 10)
    # Correlated uniform features: blocks of features share a latent factor
    factors = rng.standard_normal((rows, n_factors)).astype(np.float32)
    X = np.empty((rows, features), dtype=np.int8)
    for j in range(features):
        z = 0.8 * factors[:, j % n_factors] + 0.6 * rng.standard_normal(rows).astype(np.float32)
        X[:, j] = np.round(_norm_cdf(z) * 6).astype(np.int8)
    if cont_features:
        for j in range(cont_features):
            z = factors[:, j % n_factors] + rng.standard_normal(rows).astype(np.float32)
            edges = np.quantile(z, np.linspace(0, 1, cont_bins + 1)[1:-1])
            X[:, j] = np.searchsorted(edges, z, side="right").astype(np.int8)
    signal = 0.04 * factors[:, 0] - 0.03 * factors[:, 1 % n_factors] + 0.02 * np.tanh(factors[:, 2 % n_factors])
    y = (signal + 0.3 * rng.standard_t(4, size=rows)).astype(np.float32)
    era = (np.arange(rows) * eras // rows).astype(np.int32)  # sorted, equal-size eras
    return X, y, era


def _norm_cdf(z):
    return 0.5 * torch.special.erfc(torch.from_numpy(-z) / np.sqrt(2.0)).numpy()


def fit(X, y, era, n, depth, colsample, bins, det):
    kw = dict(objective="regression", n_estimators=n, num_bins=bins, learning_rate=0.1, max_depth=depth,
              colsample_bytree=colsample, random_state=42, min_child_weight=20, verbose=False)
    if "prebinned" in _HAS:
        kw["prebinned"] = True
    if "deterministic" in _HAS:
        kw["deterministic"] = det
    m = WarpGBM(**kw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.fit(X, y, era_id=era if era is not None else None)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=1_200_000)
    ap.add_argument("--features", type=int, default=1150)
    ap.add_argument("--eras", type=int, nargs="+", default=[1, 23, 146, 581])
    ap.add_argument("--depth", type=int, nargs="+", default=[6])
    ap.add_argument("--colsample", type=float, nargs="+", default=[0.2])
    ap.add_argument("--bins", type=int, nargs="+", default=[7])
    ap.add_argument("--cont-features", type=int, default=0)
    ap.add_argument("--trees", type=int, default=32)
    ap.add_argument("--det", action="store_true", help="also deterministic=True")
    ap.add_argument("--save", help="save predictions of the last configuration (npz)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two --save files and exit")
    args = ap.parse_args()

    if args.compare:
        a, b = np.load(args.compare[0]), np.load(args.compare[1])
        pa, pb = a["pred"], b["pred"]
        print(json.dumps(dict(corr=float(np.corrcoef(pa, pb)[0, 1]), max_abs_diff=float(np.abs(pa - pb).max()),
                              bitwise_equal=bool(np.array_equal(pa, pb)))))
        return

    print(f"# warpgbm from {__import__('warpgbm').__file__}, {torch.cuda.get_device_name()}")
    preds = None
    for bins in args.bins:
        cont = args.cont_features if bins != 7 or args.cont_features else 0
        X, y, _ = make_data(args.rows, args.features, max(args.eras), cont_features=cont, cont_bins=bins)
        for eras in args.eras:
            era = None if eras == 1 else (np.arange(args.rows) * eras // args.rows).astype(np.int32)
            for depth in args.depth:
                for cs in args.colsample:
                    for det in ([False, True] if args.det else [False]):
                        fit(X, y, era, 2, depth, cs, bins, det)  # warm-up (kernels, allocator)
                        t_small, _ = fit(X, y, era, 8, depth, cs, bins, det)
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        t, m = fit(X, y, era, args.trees, depth, cs, bins, det)
                        per_tree = (t - t_small) / (args.trees - 8)
                        rec = dict(eras=eras, depth=depth, colsample=cs, bins=bins, det=det,
                                   ms_per_tree=round(1000 * per_tree, 1),
                                   setup_s=round(t_small - 8 * per_tree, 2),
                                   peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
                        stats = getattr(m, "fit_stats_", None)
                        if stats:
                            rec.update(era_window=stats["era_window"], era_blocks=stats["era_blocks"],
                                       features_per_block=stats["hist_features_per_block"],
                                       chunked_levels=[d for d, v in sorted(stats["level_modes"].items()) if v != "whole"])
                        print(json.dumps(rec), flush=True)
                        if args.save:
                            preds = np.asarray(m.predict(X[:200_000])).ravel()
                        del m
                        torch.cuda.empty_cache()
    if args.save and preds is not None:
        np.savez(args.save, pred=preds)


if __name__ == "__main__":
    main()
