"""Run the geolloyd benchmarks and write CSVs to bench/results/.

    python bench/run_bench.py            # the full sweeps (slow; see RELEASE_PLAN_GENERAL §6)
    python bench/run_bench.py --smoke    # every code path at toy sizes, in well under a minute

Each experiment writes ``bench/results/<tag>_<experiment>.csv`` with one row per
(method, setting, repeat), and ``<tag>_meta.json`` records the machine, the pinned
thread settings and the library versions. ``plot_bench.py`` renders only from these.
"""
import os

# Pin BLAS threads before numpy is imported, so parallelism comes only from n_jobs.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import competitors  # noqa: E402
import data  # noqa: E402
from naive import naive_lloyd  # noqa: E402

from geolloyd import GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
FIELDS = ["experiment", "geometry", "method", "param", "value", "repeat", "n_samples",
          "n_clusters", "point_size", "fit_seconds", "init_seconds", "n_iter", "ari_vs_ref"]

FULL = {
    "repeats": 5,
    "n_samples": 2000, "n_clusters": 4, "n_jobs": os.cpu_count(),
    "bins": 42, "spd_d": 16, "sub_d": 50, "sub_p": 4,
    "n_jobs_grid": [1, 2, 4, 8, 16], "batch_grid": [8, 32, 128, 512],
    "subsample_grid": [None, 500, 200, 100, 50, 20, 10],
    "n_samples_grid": [500, 1000, 2000, 5000, 10000],
    "n_clusters_grid": [2, 4, 8, 16],
    "bins_grid": [16, 42, 100, 400], "spd_d_grid": [4, 8, 16, 32],
}
SMOKE = {
    "repeats": 1,
    "n_samples": 60, "n_clusters": 3, "n_jobs": 2,
    "bins": 10, "spd_d": 3, "sub_d": 8, "sub_p": 2,
    "n_jobs_grid": [1, 2], "batch_grid": [16],
    "subsample_grid": [None, 5],
    "n_samples_grid": [40],
    "n_clusters_grid": [2],
    "bins_grid": [8], "spd_d_grid": [3],
}


# --------------------------------------------------------------------------- geometries

def make_problem(geometry, n, k, size, seed):
    """Return ``(X, preset, point_size, extras)`` for one geometry at one size."""
    if geometry == "euclidean":
        X, _ = data.vectors(n, dim=size, k=k, seed=seed)
        return X, geometries.euclidean(), size, {}
    if geometry == "sinkhorn":
        grid = (6, 7) if size == 42 else (size,)
        X, _ = data.histograms(n, grid=grid, k=k, seed=seed)
        C = grid_cost_matrix(grid)
        return X, geometries.sinkhorn(cost=C, reg=0.1), int(np.prod(grid)), {"cost": C}
    if geometry == "wasserstein1":
        X, _ = data.histograms(n, grid=(size,), k=k, seed=seed)
        return X, geometries.wasserstein1(size), size, {}
    if geometry in ("spd_affine_invariant", "spd_log_euclidean"):
        X, _ = data.spd(n, d=size, k=k, seed=seed)
        return X, getattr(geometries, geometry)(), size, {}
    if geometry == "subspace_chordal":
        d, p = size
        X, _ = data.subspaces(n, d=d, p=p, k=k, seed=seed)
        return X, geometries.subspace_chordal(), d * p, {}
    raise ValueError(geometry)


def default_size(geometry, cfg):
    return {"euclidean": 2, "sinkhorn": cfg["bins"], "wasserstein1": cfg["bins"],
            "spd_affine_invariant": cfg["spd_d"],
            "spd_log_euclidean": cfg["spd_d"],
            "subspace_chordal": (cfg["sub_d"], cfg["sub_p"])}[geometry]


def init_rows(X, k, seed):
    return X[np.random.default_rng(seed).choice(len(X), k, replace=False)].copy()


# --------------------------------------------------------------------------- runners

def run_engine(X, preset, init, **kw):
    model = GeoLloyd(len(init), **preset, init=init, random_state=0, **kw)
    start = time.perf_counter()
    model.fit(X)
    return model.labels_, time.perf_counter() - start, model.init_time_seconds_, model.n_iter_


def run_callable(fn, X, init, **kw):
    start = time.perf_counter()
    labels, _, n_iter = fn(X, init, **kw)
    return labels, time.perf_counter() - start, 0.0, n_iter


def row(experiment, geometry, method, param, value, repeat, X, k, point_size, result, ref):
    labels, fit_s, init_s, n_iter = result
    return {
        "experiment": experiment, "geometry": geometry, "method": method, "param": param,
        "value": "" if value is None else value, "repeat": repeat, "n_samples": len(X),
        "n_clusters": k, "point_size": point_size, "fit_seconds": round(fit_s, 6),
        "init_seconds": round(init_s, 6), "n_iter": n_iter,
        "ari_vs_ref": "" if ref is None else round(adjusted_rand_score(ref, labels), 6),
    }


# --------------------------------------------------------------------------- experiments

def engine_vs_naive(cfg):
    """Primary: the engine against a serial loop over the identical callables."""
    rows = []
    for geometry in ("euclidean", "sinkhorn", "wasserstein1", "spd_affine_invariant",
                     "spd_log_euclidean", "subspace_chordal"):
        for r in range(cfg["repeats"]):
            X, preset, size, _ = make_problem(geometry, cfg["n_samples"], cfg["n_clusters"],
                                              default_size(geometry, cfg), seed=r)
            init = init_rows(X, cfg["n_clusters"], seed=r)
            stop = {k: preset[k] for k in ("center_shift", "center_tol") if k in preset}
            naive = run_callable(naive_lloyd, X, init, distance=preset["distance"],
                                 mean=preset["mean"], **stop)
            engine = run_engine(X, preset, init, n_jobs=cfg["n_jobs"])
            for method, res in (("naive", naive), ("geolloyd", engine)):
                rows.append(row("engine_vs_naive", geometry, method, "n_jobs",
                                cfg["n_jobs"] if method == "geolloyd" else 1, r, X,
                                cfg["n_clusters"], size, res, naive[0]))
    return rows


def knobs(cfg):
    """n_jobs, batch_size and mean_subsample curves for the expensive means."""
    rows = []
    for geometry in ("sinkhorn", "spd_affine_invariant"):
        for r in range(cfg["repeats"]):
            X, preset, size, _ = make_problem(geometry, cfg["n_samples"], cfg["n_clusters"],
                                              default_size(geometry, cfg), seed=r)
            init = init_rows(X, cfg["n_clusters"], seed=r)
            ref = run_engine(X, preset, init, n_jobs=cfg["n_jobs"])
            for param, grid in (("n_jobs", cfg["n_jobs_grid"]), ("batch_size", cfg["batch_grid"]),
                                ("mean_subsample", cfg["subsample_grid"])):
                for value in grid:
                    kw = {"n_jobs": cfg["n_jobs"], param: value}
                    res = run_engine(X, preset, init, **kw)
                    rows.append(row("knobs", geometry, "geolloyd", param, value, r, X,
                                    cfg["n_clusters"], size, res, ref[0]))
    return rows


def scaling(cfg):
    """Wall-clock against n_samples, n_clusters and point size."""
    rows = []
    sweeps = [
        ("sinkhorn", "n_samples", cfg["n_samples_grid"]),
        ("sinkhorn", "n_clusters", cfg["n_clusters_grid"]),
        ("sinkhorn", "point_size", cfg["bins_grid"]),
        ("spd_affine_invariant", "n_samples", cfg["n_samples_grid"]),
        ("spd_affine_invariant", "point_size", cfg["spd_d_grid"]),
    ]
    for geometry, param, grid in sweeps:
        for value in grid:
            for r in range(cfg["repeats"]):
                n = value if param == "n_samples" else cfg["n_samples"]
                k = value if param == "n_clusters" else cfg["n_clusters"]
                size = value if param == "point_size" else default_size(geometry, cfg)
                X, preset, psize, _ = make_problem(geometry, n, k, size, seed=r)
                res = run_engine(X, preset, init_rows(X, k, seed=r), n_jobs=cfg["n_jobs"])
                rows.append(row("scaling", geometry, "geolloyd", param, value, r, X, k, psize,
                                res, None))
    return rows


def external(cfg):
    """Matched-geometry reference points: sklearn, pyRiemann, naive POT, OTT-JAX (CPU)."""
    rows = []
    for r in range(cfg["repeats"]):
        k = cfg["n_clusters"]
        X, preset, size, _ = make_problem("euclidean", cfg["n_samples"], k, 2, seed=r)
        init = init_rows(X, k, seed=r)
        ref = run_engine(X, preset, init, n_jobs=cfg["n_jobs"])
        rows.append(row("external", "euclidean", "geolloyd", "", None, r, X, k, size, ref, ref[0]))
        res = run_callable(competitors.sklearn_kmeans, X, init)
        rows.append(row("external", "euclidean", "sklearn", "", None, r, X, k, size, res, ref[0]))

        X, preset, size, _ = make_problem("spd_affine_invariant", cfg["n_samples"], k,
                                          cfg["spd_d"], seed=r)
        init = init_rows(X, k, seed=r)
        ref = run_engine(X, preset, init, n_jobs=cfg["n_jobs"])
        rows.append(row("external", "spd_affine_invariant", "geolloyd", "", None, r, X, k,
                        size, ref, ref[0]))
        res = run_callable(competitors.pyriemann_kmeans, X, init, n_jobs=1)
        rows.append(row("external", "spd_affine_invariant", "pyriemann", "", None, r, X, k,
                        size, res, ref[0]))

        X, preset, size, extras = make_problem("sinkhorn", cfg["n_samples"], k, cfg["bins"],
                                               seed=r)
        init = init_rows(X, k, seed=r)
        ref = run_engine(X, preset, init, n_jobs=cfg["n_jobs"])
        rows.append(row("external", "sinkhorn", "geolloyd", "", None, r, X, k, size, ref, ref[0]))
        res = run_callable(naive_lloyd, X, init, distance=preset["distance"],
                           mean=preset["mean"], center_shift=preset["center_shift"],
                           center_tol=preset["center_tol"])
        rows.append(row("external", "sinkhorn", "naive_pot", "", None, r, X, k, size, res, ref[0]))
        res = run_callable(competitors.ott_lloyd, X, init, cost=extras["cost"])
        rows.append(row("external", "sinkhorn", "ott_jax_cpu", "", None, r, X, k, size, res,
                        ref[0]))
    return rows


EXPERIMENTS = {"engine_vs_naive": engine_vs_naive, "knobs": knobs, "scaling": scaling,
               "external": external}


# --------------------------------------------------------------------------- main

def metadata(cfg, tag):
    import scipy
    import sklearn

    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    for name in ("ot", "pyriemann", "jax", "ott"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(line.split(":", 1)[1].strip() for line in fh if "model name" in line)
    except (OSError, StopIteration):
        pass
    return {
        "tag": tag, "cpu": cpu, "cpu_count": os.cpu_count(), "platform": platform.platform(),
        "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                   "OPENBLAS_NUM_THREADS")},
        "versions": versions, "config": cfg,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="toy sizes, one repeat")
    parser.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS),
                        help="run a subset of the experiments")
    args = parser.parse_args(argv)
    cfg, tag = (SMOKE, "smoke") if args.smoke else (FULL, "full")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}_meta.json").write_text(json.dumps(metadata(cfg, tag), indent=2))
    for name in args.only or EXPERIMENTS:
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence/empty-cluster notes, not results
            rows = EXPERIMENTS[name](cfg)
        path = RESULTS / f"{tag}_{name}.csv"
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows in {time.perf_counter() - start:.1f}s -> {path}")


if __name__ == "__main__":
    main()
