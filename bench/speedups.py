"""Measure ``reuse`` and ``bounds`` against brute force, across geometries and data.

    python bench/speedups.py            # the full matrix (a few minutes)
    python bench/speedups.py --smoke    # toy sizes

For every (pair, dataset, k) it fits once per mode from the same k-means++ start and
records distance and mean solves relative to brute force (``reuse=False``), wall time,
iterations, whether labels match brute force exactly, and the inertia ratio. Euclidean
rows also time scikit-learn ``KMeans`` (lloyd and elkan) from the same initial centers.
Writes ``bench/results/<tag>_speedups.csv`` and prints a summary.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

from geolloyd import GeoLloyd, geometries  # noqa: E402
from geolloyd._init import initial_centers  # noqa: E402
from geolloyd._parallel import Executor  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
MODES = {
    "brute": {"reuse": False, "bounds": None},
    "reuse": {"reuse": True, "bounds": None},
    "bounds": {"reuse": True, "bounds": "sqrt-metric"},
}


# --------------------------------------------------------------------------- pairs

class L1:
    def __call__(self, X, centers):
        return np.abs(X[:, None, :] - centers[None, :, :]).sum(axis=-1)


class Median:
    def __call__(self, X, weights=None, init=None):
        return np.median(X, axis=0)


class SquaredAngle:
    def __call__(self, X, centers):
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        Cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
        return np.arccos(np.clip(Xn @ Cn.T, -1.0, 1.0)) ** 2


class NormalizedMean:
    def __call__(self, X, weights=None, init=None):
        m = X.mean(axis=0)
        return m / np.linalg.norm(m)


VECTOR_PAIRS = {
    "euclidean": lambda: (geometries.euclidean(), True),
    "l1_median": lambda: ({"distance": L1(), "mean": Median(), "inertia_rtol": None}, True),
    "angle_nmean": lambda: ({"distance": SquaredAngle(), "mean": NormalizedMean(),
                             "inertia_rtol": None}, True),
}


# --------------------------------------------------------------------------- data

def vector_data(kind, n, dim, k, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "blobs":
        X, _ = data.vectors(n, dim=dim, k=k, seed=seed)
    elif kind == "embedding":
        # A k-component mixture in a 5-D latent space, projected up, plus noise.
        latent_centers = rng.normal(scale=2.0, size=(k, 5))
        z = latent_centers[rng.integers(0, k, n)] + rng.normal(size=(n, 5))
        X = z @ rng.normal(size=(5, dim)) + 0.3 * rng.normal(size=(n, dim))
    elif kind == "gaussian":
        X = rng.normal(size=(n, dim))
    elif kind == "digits":
        from sklearn.datasets import load_digits

        X = load_digits().data.astype(float)
        X = X[rng.permutation(len(X))[:n]]
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(X, dtype=float)


def problems(cfg):
    """Yield ``(pair, dataset, k, X, geometry, sqrt_metric)``."""
    for kind in cfg["vector_kinds"]:
        for dim in ([64] if kind == "digits" else cfg["dims"]):
            for k in cfg["ks"]:
                X = vector_data(kind, cfg["n"], dim, k)
                for pair, make in VECTOR_PAIRS.items():
                    geometry, metric = make()
                    X_pair = X - X.min() + 1.0 if pair == "angle_nmean" else X
                    yield pair, f"{kind}-d{dim}", k, X_pair, geometry, metric
    for k in cfg["ks_expensive"]:
        X = data.spd(cfg["n_spd"], d=cfg["spd_d"], k=k)[0]
        yield ("spd_affine_invariant", f"wishart-d{cfg['spd_d']}", k, X,
               geometries.spd_affine_invariant(), True)
        yield ("spd_log_euclidean", f"wishart-d{cfg['spd_d']}", k, X,
               geometries.spd_log_euclidean(), True)
        X = data.subspaces(cfg["n"], d=cfg["sub_d"], p=3, k=k)[0]
        yield "subspace_chordal", f"grass-d{cfg['sub_d']}", k, X, geometries.subspace_chordal(), True
        X = data.histograms(cfg["n"], grid=(20,), k=k)[0]
        yield "wasserstein1", "bumps-20", k, X, geometries.wasserstein1(20), True
        try:
            import ot  # noqa: F401
        except ImportError:
            continue
        from geolloyd.geometries.cost import grid_cost_matrix

        X = data.histograms(cfg["n_ot"], grid=(6, 7), k=k)[0]
        yield ("sinkhorn", "bumps-6x7", k, X, geometries.sinkhorn(cost=grid_cost_matrix((6, 7))),
               False)


# --------------------------------------------------------------------------- runs

def fit(X, k, geometry, mode, max_iter):
    model = GeoLloyd(k, **{**geometry, **MODES[mode]}, init="k-means++", random_state=0,
                     max_iter=max_iter, backend="serial")
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X)
    return model, time.perf_counter() - start


def sklearn_fit(X, k, geometry, algorithm, max_iter):
    from sklearn.cluster import KMeans

    with Executor("serial", None, {"distance": geometry["distance"]}) as ex:
        init = initial_centers("k-means++", X, k, 0, ex, [slice(0, len(X))])[0]
    start = time.perf_counter()
    model = KMeans(k, init=init, n_init=1, max_iter=max_iter, tol=0,
                   algorithm=algorithm).fit(X)
    return model, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args()
    if args.smoke:
        cfg = {"n": 200, "dims": [8], "ks": [4], "vector_kinds": ["blobs", "gaussian"],
               "ks_expensive": [4], "n_spd": 60, "spd_d": 4, "sub_d": 10, "n_ot": 40,
               "max_iter": 20, "repeats": 1}
        tag = "smoke"
    else:
        cfg = {"n": 3000, "dims": [8, 64], "ks": [4, 8, 16],
               "vector_kinds": ["blobs", "embedding", "gaussian", "digits"],
               "ks_expensive": [4, 8, 16], "n_spd": 600, "spd_d": 8, "sub_d": 30,
               "n_ot": 300, "max_iter": 50, "repeats": 3}
        tag = "full"
    repeats = args.repeats or cfg["repeats"]
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{tag}_speedups.csv"
    fields = ["pair", "dataset", "k", "n", "mode", "fit_seconds", "time_ratio", "n_iter",
              "dist_solves", "dist_ratio", "mean_solves", "mean_ratio", "labels_equal",
              "inertia_ratio", "converged"]
    rows = []
    for pair, dataset, k, X, geometry, metric in problems(cfg):
        expensive = pair in ("spd_affine_invariant", "sinkhorn")
        reps = 1 if expensive else repeats
        ref = None
        for mode in MODES:
            if mode.startswith("bounds") and not metric:
                continue
            times = []
            for _ in range(reps):
                model, seconds = fit(X, k, geometry, mode, cfg["max_iter"])
                times.append(seconds)
            seconds = float(np.median(times))
            if ref is None:
                ref = (model, seconds)
            rm, rs = ref
            rows.append({
                "pair": pair, "dataset": dataset, "k": k, "n": len(X), "mode": mode,
                "fit_seconds": round(seconds, 5), "time_ratio": round(seconds / rs, 4),
                "n_iter": model.n_iter_, "dist_solves": model.n_distance_solves_,
                "dist_ratio": round(model.n_distance_solves_ / rm.n_distance_solves_, 4),
                "mean_solves": model.n_mean_solves_,
                "mean_ratio": round(model.n_mean_solves_ / max(rm.n_mean_solves_, 1), 4),
                "labels_equal": bool(np.array_equal(model.labels_, rm.labels_)),
                "inertia_ratio": round(model.inertia_ / rm.inertia_, 10),
                "converged": model.converged_,
            })
        if pair == "euclidean":
            for algorithm in ("lloyd", "elkan"):
                times = []
                for _ in range(repeats):
                    model, seconds = sklearn_fit(X, k, geometry, algorithm, cfg["max_iter"])
                    times.append(seconds)
                seconds = float(np.median(times))
                rows.append({
                    "pair": pair, "dataset": dataset, "k": k, "n": len(X),
                    "mode": f"sklearn_{algorithm}", "fit_seconds": round(seconds, 5),
                    "time_ratio": round(seconds / ref[1], 4), "n_iter": model.n_iter_,
                    "labels_equal": bool(np.array_equal(model.labels_, ref[0].labels_)),
                    "inertia_ratio": round(model.inertia_ / ref[0].inertia_, 10),
                })
        last = [r for r in rows if (r["pair"], r["dataset"], r["k"]) == (pair, dataset, k)]
        summary = "  ".join(f"{r['mode']}: d{r.get('dist_ratio', '-')} t{r['time_ratio']}"
                            for r in last[1:])
        print(f"{pair:22s} {dataset:14s} k={k:<3d} iters={ref[0].n_iter_:<3d} {summary}",
              flush=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
