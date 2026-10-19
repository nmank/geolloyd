"""Time the batched Sinkhorn distance against the per-row reference, and check the fits agree.

    python bench/sinkhorn_batched.py                 # 20k synthetic 6x7 histograms (minutes)
    python bench/sinkhorn_batched.py --smoke         # toy sizes
    python bench/sinkhorn_batched.py --data H.npy    # your own (n, 42) histograms
    python bench/sinkhorn_batched.py --threads 8     # BLAS threads (default 8)
    python bench/sinkhorn_batched.py --torch         # + sinkhorn_torch fits (needs PyTorch)

Three measurements, on one cost (the normalised 6x7 grid) and reg:
1. one ``distance`` call on B rows x k centers, reference vs batched;
2. a full fit, reference (processes, 8 workers, batch_size=32) vs batched (serial,
   batch_size 2048 and None, and 2048 with the barycenter also on plain Sinkhorn),
   from the same initial centers, with the agreement of each batched fit with the
   reference (labels, centers, iterations, inertia, caps);
3. where the batched fit's time goes: distance, barycenter, center shift, the rest.

Writes ``bench/results/<tag>_sinkhorn_batched.csv`` and prints a summary.
"""
import os
import sys

# BLAS threads must be fixed before numpy is imported.
_threads = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "8"
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = _threads

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import ot  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
GRID = (6, 7)


class Timed:
    """Wraps a geometry callable and accumulates its wall time (serial backend only)."""

    def __init__(self, fn):
        self.fn = fn
        self.seconds = 0.0

    def __call__(self, *args, **kwargs):
        t = time.perf_counter()
        try:
            return self.fn(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - t


def _quiet(fn, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        t = time.perf_counter()
        out = fn(*args)
        return out, time.perf_counter() - t


def bench_distance(X, k, reg, sizes, rng):
    ref = geometries.sinkhorn(cost=grid_cost_matrix(GRID, metric="euclidean"), reg=reg)
    bat = geometries.sinkhorn(cost=grid_cost_matrix(GRID, metric="euclidean"), reg=reg,
                              batched=True)
    centers = X[rng.choice(len(X), k, replace=False)]
    rows = []
    for B in sizes:
        x = X[:B]
        d_ref, t_ref = _quiet(ref["distance"], x, centers)
        d_bat, t_bat = _quiet(bat["distance"], x, centers)
        rows.append({"kind": "distance", "config": "reference", "n": B, "k": k,
                     "seconds": t_ref})
        rows.append({"kind": "distance", "config": "batched", "n": B, "k": k,
                     "seconds": t_bat, "speedup": t_ref / t_bat,
                     "max_abs_diff": float(np.abs(d_ref - d_bat).max())})
        print(f"distance B={B:6d} k={k}: reference {t_ref:9.3f}s  batched {t_bat:8.4f}s  "
              f"x{t_ref / t_bat:7.1f}  max|diff| {rows[-1]['max_abs_diff']:.1e}")
    return rows


def _fit(X, k, reg, init, max_iter, batched, method="sinkhorn_log", timed=False,
         torch_cfg=None, **engine):
    cost = grid_cost_matrix(GRID, metric="euclidean")
    if torch_cfg is None:
        geo = geometries.sinkhorn(cost=cost, reg=reg, batched=batched, method=method)
    else:
        geo = geometries.sinkhorn_torch(cost, reg=reg, **torch_cfg)
    if timed:
        for key in ("distance", "mean", "center_shift"):
            geo[key] = Timed(geo[key])
    model = GeoLloyd(k, **geo, init=init, max_iter=max_iter, random_state=0, **engine)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        t = time.perf_counter()
        model.fit(X)
        seconds = time.perf_counter() - t
    return model, seconds, geo


def _agreement(ref, model, X, reg):
    cost = grid_cost_matrix(GRID, metric="euclidean")
    shifts = [float(ot.emd2(r / r.sum(), b / b.sum(), cost))
              for r, b in zip(ref.cluster_centers_, model.cluster_centers_)]
    out = {
        "ari": adjusted_rand_score(ref.labels_, model.labels_),
        "n_label_diffs": int((ref.labels_ != model.labels_).sum()),
        "max_center_emd2": max(shifts),
        "n_iter": model.n_iter_,
        "converged": model.converged_,
        "inertia_rel_diff": abs(model.inertia_ - ref.inertia_) / ref.inertia_,
        "n_unconverged": model.n_unconverged_,
        "near_tie_gap": "",
    }
    flipped = np.flatnonzero(ref.labels_ != model.labels_)
    if flipped.size:
        # How close each flipped row was to a tie, under the reference distance at the
        # reference centers: a gap near round-off means the flip is a near-tie.
        d, _ = _quiet(geometries.sinkhorn(cost=cost, reg=reg)["distance"],
                      X[flipped], ref.cluster_centers_)
        rows = np.arange(flipped.size)
        gap = np.abs(d[rows, ref.labels_[flipped]] - d[rows, model.labels_[flipped]])
        out["near_tie_gap"] = float(gap.max())
    return out


def bench_fit(X, k, reg, max_iter, workers, rng, torch_rows=False):
    init = X[rng.choice(len(X), k, replace=False)]
    rows = []
    ref, t_ref, _ = _fit(X, k, reg, init, max_iter, batched=False,
                         backend="processes", n_jobs=workers, batch_size=32)
    rows.append({"kind": "fit", "config": f"reference processes x{workers} batch_size=32",
                 "n": len(X), "k": k, "seconds": t_ref, "n_iter": ref.n_iter_,
                 "converged": ref.converged_, "n_unconverged": ref.n_unconverged_})
    print(f"fit n={len(X)} k={k}: reference {t_ref:9.2f}s  ({ref.n_iter_} iterations)")
    # The last configuration also runs the barycenter as plain Sinkhorn, which is what
    # remains once the distance is batched.
    configs = [(2048, "sinkhorn_log", None), (None, "sinkhorn_log", None),
               (2048, "sinkhorn", None)]
    if torch_rows:
        # sinkhorn_torch: the batched distance and the sinkhorn_log barycenter, in torch.
        import torch

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        configs += [(2048, None, {"device": d, "dtype": dt}) for d in devices
                    for dt in ("float64", "float32") if (d, dt) != ("cpu", "float32")]
    for batch_size, method, torch_cfg in configs:
        model, t, geo = _fit(X, k, reg, init, max_iter, batched=True, method=method,
                             timed=True, torch_cfg=torch_cfg, backend="serial",
                             batch_size=batch_size)
        parts = {f"t_{key}": geo[key].seconds for key in ("distance", "mean", "center_shift")}
        parts["t_other"] = t - sum(parts.values())
        if torch_cfg is None:
            config = f"batched serial batch_size={batch_size} method={method}"
        else:
            config = (f"torch {torch_cfg['device']} {torch_cfg['dtype']} serial "
                      f"batch_size={batch_size}")
        row = {"kind": "fit", "config": config,
               "n": len(X), "k": k, "seconds": t, "speedup": t_ref / t,
               **_agreement(ref, model, X, reg), **parts}
        rows.append(row)
        print(f"fit n={len(X)} k={k}: {config}: {t:8.2f}s  "
              f"x{t_ref / t:6.1f}  ARI {row['ari']:.4f}  label diffs {row['n_label_diffs']}  "
              f"max center emd2 {row['max_center_emd2']:.1e}  "
              f"inertia rel diff {row['inertia_rel_diff']:.1e}")
        print("    time: " + "  ".join(f"{key[2:]} {v:.2f}s" for key, v in parts.items()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path, help="(n, 42) histograms on the 6x7 grid, .npy")
    parser.add_argument("--threads", default="8", help="BLAS threads (set before import)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--torch", action="store_true",
                        help="add sinkhorn_torch fits (cpu float64; cuda float64 and float32)")
    args = parser.parse_args()

    if args.smoke:
        tag, n, sizes, max_iter, k = "smoke", 600, (64, 256), 5, min(args.k, 4)
    else:
        tag, n, sizes, max_iter, k = "full", 20000, (256, 4096, 20000), 30, args.k
    if args.data is not None:
        X = np.load(args.data)
        if X.ndim != 2 or X.shape[1] != np.prod(GRID):
            raise SystemExit(f"--data must have shape (n, {np.prod(GRID)}), got {X.shape}")
        X = X[np.random.default_rng(0).permutation(len(X))[:n]]
        tag += "_data"
    else:
        X, _ = data.histograms(n, grid=GRID, k=k, seed=0)
    sizes = tuple(s for s in sizes if s <= len(X))
    print(f"{len(X)} histograms, k={k}, reg={args.reg}, BLAS threads={_threads}")

    rng = np.random.default_rng(0)
    rows = bench_distance(X, k, args.reg, sizes, rng)
    rows += bench_fit(X, k, args.reg, max_iter, args.workers, rng, torch_rows=args.torch)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{tag}_sinkhorn_batched.csv"
    rows = [{**row, "threads": _threads} for row in rows]
    fields = []
    for row in rows:
        fields += [f for f in row if f not in fields]
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
