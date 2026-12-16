"""Measurements quoted in docs/writeup.md for tree_wasserstein, the PyTorch CPU kernels,
point_cloud_sinkhorn and unbalanced_sinkhorn, on synthetic data with fixed seeds.

    python bench/new_geometries.py            # all experiments (CPU, about 15 minutes)
    python bench/new_geometries.py --only kernels unbalanced

Every experiment runs on the CPU, so that the numbers do not depend on a GPU. Writes
``bench/results/new_geometries.csv`` (experiment, setting, metric, value) and prints it.
Needs PyTorch and POT.
"""
import argparse
import csv
import os
import time
import warnings
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
ROWS = []


def record(exp, setting, metric, value):
    ROWS.append((exp, setting, metric, value))
    print(f"{exp:12s} {setting:42s} {metric:24s} {value}", flush=True)


def kl(p, q):
    """Generalised KL divergence between nonnegative vectors."""
    p = np.maximum(p, 1e-300)
    return float((p * np.log(p / q) - p + q).sum())


def random_tree(rng, n_nodes):
    return np.array([-1] + [int(rng.integers(0, i)) for i in range(1, n_nodes)]), \
        rng.uniform(0.1, 1.0, size=n_nodes)


# ---------------------------------------------------------------------- CPU kernels
def kernels():
    """Fit times with and without the PyTorch kernels: Euclidean and tree-W1, same data."""
    from geolloyd import GeoLloyd, geometries
    from geolloyd.geometries import TreeEmbedding, tree_wasserstein
    rng = np.random.default_rng(0)
    emb = TreeEmbedding(*random_tree(rng, 40))
    centers = rng.dirichlet(np.full(emb.n_bins, 0.3), size=(16, 8))           # 16 groups, 8 slices
    g = rng.integers(0, 16, 100_000)
    H = rng.dirichlet(np.full(emb.n_bins, 0.3), size=(100_000, 8)) * 0.4 + centers[g] * 0.6
    Y = emb(H)                                                                  # (100000, 8, 39)
    tw = tree_wasserstein(emb)
    runs = {
        "euclidean serial": (geometries.euclidean(), dict(backend="serial", batch_size=8192)),
        "tree_w1 serial": (tw, dict(backend="serial", batch_size=8192)),
        "tree_w1 threads16": (tw, dict(backend="threads", n_jobs=16, batch_size=2048)),
    }
    labels = {}
    for flag, path in (("1", "scipy/numpy"), ("", "torch")):
        os.environ["GEOLLOYD_DISABLE_TORCH"] = flag
        for name, (geo, kw) in runs.items():
            t0 = time.time()
            m = GeoLloyd(16, **geo, n_init=1, max_iter=300, random_state=0, **kw).fit(Y)
            dt = time.time() - t0
            labels[(path, name)] = m.labels_
            setting = f"{name}, {path}, n=100000 dims=8x39 k=16"
            record("kernels", setting, "fit_s", round(dt, 2))
            record("kernels", setting, "s_per_iter", round(dt / m.n_iter_, 4))
    os.environ.pop("GEOLLOYD_DISABLE_TORCH")
    for name in runs:
        record("kernels", name, "same_labels_both_paths",
               bool((labels[("torch", name)] == labels[("scipy/numpy", name)]).all()))


# ---------------------------------------------------------------------- point clouds
def point_clouds():
    import torch
    from geolloyd import GeoLloyd
    from geolloyd.geometries import point_cloud_sinkhorn
    from geolloyd.geometries.point_cloud_sinkhorn import _plans, _sq_cost
    rng = np.random.default_rng(1)
    # (a) epsilon-scaling: transport-cost error after few iterations, against a converged solve
    X = torch.tensor(3 * rng.normal(size=(2000, 10, 8)))
    Y = torch.tensor(3 * rng.normal(size=(2000, 10, 8)))
    C = _sq_cost(X, Y)
    ref = (_plans(C, 1.0, 20000, 1e-12, None)[0] * C).sum((1, 2))
    record("pointcloud", "2000 pairs m=10 d=8 N(0,9), reg=1", "cost_max", round(float(C.max()), 1))
    for es in (None, (0.5, 10)):
        for it in (20, 100):
            P, _ = _plans(C, 1.0, it, 0.0, es)
            err = ((P * C).sum((1, 2)) - ref).abs() / ref
            record("pointcloud", f"eps_scaling={es} iters={it}", "max_rel_cost_err", f"{float(err.max()):.2e}")
    # (b) barycenter steps per call
    M = 3 * rng.normal(size=(4000, 10, 8))
    for bi in (5, 20):
        geo = point_cloud_sinkhorn(reg=1.0, bary_iter=bi, bary_tol=0.0, device="cpu", dtype="float64")
        t0 = time.time()
        geo["mean"](M, init=M[0])
        record("pointcloud", f"barycenter 4000 members, bary_iter={bi}", "s", round(time.time() - t0, 2))
    # (c) float32 against float64 for time series (alpha t, x_t) as alpha grows
    T, d = 10, 4
    vals = rng.normal(size=(200, T, d))
    for alpha in (1, 10, 100, 1000):
        t = np.broadcast_to(alpha * np.arange(T, dtype=float)[None, :, None], (200, T, 1))
        Xa = np.concatenate([t, vals], -1)
        D = {dt: point_cloud_sinkhorn(reg=0.5, device="cpu", dtype=dt)["distance"](Xa, Xa[:20])
             for dt in ("float32", "float64")}
        err = np.abs(D["float32"] - D["float64"]).max() / np.abs(D["float64"]).max()
        record("pointcloud", f"float32 vs float64, alpha={alpha} (alpha*T)^2={(alpha * T) ** 2:.0e}",
               "max_rel_err", f"{err:.2e}")
    # (d) a fit
    F = rng.normal(size=(5000, 10, 4)) + rng.integers(0, 8, 5000)[:, None, None]
    t0 = time.time()
    m = GeoLloyd(8, **point_cloud_sinkhorn(reg=0.5, device="cpu"), random_state=0, max_iter=100,
                 backend="serial", batch_size=1024).fit(F)
    record("pointcloud", "fit n=5000 m=10 d=4 k=8 float32", "fit_s", round(time.time() - t0, 1))
    record("pointcloud", "fit n=5000 m=10 d=4 k=8 float32", "n_iter", int(m.n_iter_))


# ---------------------------------------------------------------------- unbalanced
def step_measures(rng, n, S, T):
    """Masses per bin: a level near 0 or near 1 that can switch once, plus noise."""
    lo, hi = rng.uniform(0, 0.05, (n, S, 1)), rng.uniform(0.6, 1.0, (n, S, 1))
    kind = rng.integers(0, 4, (n, S, 1))                 # 0 empty, 1 full, 2 up, 3 down
    b = rng.integers(1, T, (n, S, 1))
    t = np.arange(T)[None, None]
    up = np.where(t >= b, hi, lo)
    X = np.choose(kind, [np.broadcast_to(lo, up.shape), np.broadcast_to(hi, up.shape), up,
                         np.where(t >= b, lo, hi)])
    return X + rng.uniform(0, 0.03, X.shape)


def unbalanced():
    import torch
    from ot.unbalanced import lbfgsb_unbalanced, uot_1d
    from geolloyd import GeoLloyd
    from geolloyd.geometries import unbalanced_sinkhorn
    from geolloyd.geometries.cost import grid_cost_matrix
    rng = np.random.default_rng(2)
    T, S = 10, 20
    C = grid_cost_matrix((T,), metric="euclidean", normalize=False)
    X = step_measures(rng, 1040, S, T)
    geo = unbalanced_sinkhorn(C, reg=0.1, reg_m=1.0, device="cpu", dtype="float64")
    t0 = time.time()
    geo["distance"](X[:1024], X[1024:])
    record("unbalanced", f"distance 1024x16, {S} measures of {T} bins, reg=0.1", "s", round(time.time() - t0, 2))
    F = step_measures(rng, 2000, 10, T)
    for reg_m in (0.5, 4.0):
        t0 = time.time()
        m = GeoLloyd(8, **unbalanced_sinkhorn(C, reg=0.1, reg_m=reg_m, device="cpu"), random_state=0,
                     max_iter=100, backend="serial", batch_size=1024).fit(F)
        setting = f"fit n=2000, 10 measures of {T} bins, k=8, reg_m={reg_m}"
        record("unbalanced", setting, "fit_s", round(time.time() - t0, 1))
        record("unbalanced", setting, "n_iter", int(m.n_iter_))
    # POT's exact 1-D solver (Frank-Wolfe) on the same kind of measures
    x = np.arange(T, dtype=float)
    pairs = step_measures(rng, 2, 45, T)
    a, b = pairs[0], pairs[1]
    ref = []
    for ai, bi in zip(a, b):
        G = lbfgsb_unbalanced(ai, bi, C, reg=0, reg_m=0.5, reg_div="kl", regm_div="kl", numItermax=10000)
        ref.append((G * C).sum() + 0.5 * (kl(G.sum(1), ai) + kl(G.sum(0), bi)))
    ref = np.array(ref)
    V = torch.tensor(np.repeat(x[:, None], len(a), 1))
    for it in (100, 500):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            *_, l = uot_1d(V, V, 0.5, torch.tensor(a.T), torch.tensor(b.T), p=1, numItermax=it, returnCost="total")
        err = np.abs(l.numpy() - ref)
        record("unbalanced", f"ot.unbalanced.uot_1d, 45 pairs, reg_m=0.5, FW iters={it}", "max_abs_err", round(float(err.max()), 3))
        record("unbalanced", f"ot.unbalanced.uot_1d, 45 pairs, reg_m=0.5, FW iters={it}", "median_exact_cost", round(float(np.median(ref)), 3))


EXPERIMENTS = {"kernels": kernels, "pointcloud": point_clouds, "unbalanced": unbalanced}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    args = ap.parse_args()
    for name in args.only or EXPERIMENTS:
        EXPERIMENTS[name]()
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "new_geometries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "setting", "metric", "value"])
        w.writerows(ROWS)
