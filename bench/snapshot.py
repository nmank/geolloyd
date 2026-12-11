"""Regression snapshots: fit a fixed matrix of configurations, save every output, compare.

    python bench/snapshot.py save OUT.npz
    python bench/snapshot.py compare BASE.npz NEW.npz [--roundoff-tag log_barycenter]
    python bench/snapshot.py compare-csv BASE.csv NEW.csv --key kind,config,n,k
    python bench/snapshot.py torch-check OUT.npz     # needs PyTorch

``save`` fits each configuration below and stores every fitted attribute, plus direct
``SinkhornBarycenter`` outputs and their ConvergenceWarning counts, and which barycenter
path ran (``mean.vectorized``; "pot" before that attribute existed).

``compare`` checks NEW against BASE config by config. Configurations carrying a tag given
with ``--roundoff-tag`` must agree to round-off (integers, labels and flags exactly,
floats to rtol 1e-9, the paper-fixture standard), must have taken the vectorized path in
NEW, and the tag as a whole must show a nonzero difference, so a silent fallback to the
old path cannot pass. Every other configuration must be bitwise identical.

``torch-check`` fits the PyTorch geometries next to their numpy counterparts and requires
the round-off profile in float64 (CPU, and CUDA when available); in float32 on CUDA it
requires ARI 1 on well-separated blobs and reports the rest.

``compare-csv`` matches benchmark rows by key, ignores timing columns, and requires the
rest to match exactly, except float agreement columns, which may differ by round-off.

Exits non-zero on any failure.
"""
import os

# Fix BLAS threads before numpy is imported, so runs are bitwise reproducible.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sinkhorn_reference.npz"
FIT_FIELDS = ("labels_", "cluster_centers_", "inertia_", "inertia_history_",
              "center_shift_history_", "n_iter_", "converged_", "n_reseeds_",
              "n_retired_clusters_", "cluster_sizes_", "n_distance_solves_", "n_mean_solves_",
              "n_unconverged_")
RTOL = 1e-9
ATOL = {"center_shift_history_": 1e-13}


# --------------------------------------------------------------------------- data

def _toy_histograms(n_per=30, seed=0):
    """Three well-separated blobs on the 6x7 grid (as in tests/test_sinkhorn.py)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
    rows = []
    for r0, c0 in [(0, 0), (5, 6), (0, 6)]:
        base = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 1.5).ravel()
        for _ in range(n_per):
            h = base * rng.uniform(0.8, 1.2, size=42) + 1e-6
            rows.append(h / h.sum())
    return np.asarray(rows)


def _dead_spike():
    dead = np.full(42, 1e-9)
    dead[5 * 7 + 0] = 1.0
    return dead / dead.sum()


def _sparse(X):
    X = X.copy()
    X[X < np.quantile(X, 0.5)] = 0.0
    return X / X.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- configs

def _sinkhorn_configs():
    from geolloyd.geometries.cost import grid_cost_matrix

    C = grid_cost_matrix((6, 7))
    H300 = data.histograms(300, grid=(6, 7), k=4, seed=0)[0]
    H2000 = data.histograms(2000, grid=(6, 7), k=4, seed=0)[0]
    H60 = data.histograms(60, grid=(6, 7), k=4, seed=0)[0]
    toy = _toy_histograms()
    toy30 = _toy_histograms(n_per=10)
    proc = {"backend": "processes", "n_jobs": 2, "batch_size": 32}
    tag = "log_barycenter"
    fits = [
        ("sk_default_brute", tag, H300, 4, {"cost": C}, {**proc, "reuse": False}),
        ("sk_default_reuse", tag, H300, 4, {"cost": C}, {**proc, "reuse": True}),
        ("sk_subsample", tag, H300, 4, {"cost": C}, {**proc, "mean_subsample": 10}),
        ("sk_reseed", tag, toy, 3, {"cost": C},
         {**proc, "init": np.stack([toy[0], toy[30], _dead_spike()]), "max_iter": 10}),
        ("sk_capped", tag, toy30, 3, {"cost": C, "num_iter": 2},
         {**proc, "init": toy30[[0, 10, 20]], "max_iter": 2, "reseed_empty": False,
          "reuse": False}),
        ("sk_threads", tag, H300, 4, {"cost": C}, {"backend": "threads", "n_jobs": 2}),
        ("sk_batched_log", tag, H2000, 4, {"cost": C, "batched": True},
         {"backend": "serial", "batch_size": None}),
        ("sk_batched_plain", None, H2000, 4, {"cost": C, "batched": True, "method": "sinkhorn"},
         {"backend": "serial", "batch_size": None}),
        ("sk_above_guard", None, H60, 4, {"cost": C, "reg": float(C.max()) / 600, "num_iter": 300},
         {**proc, "max_iter": 3}),
    ]
    with np.load(FIXTURE) as f:
        X20, C20 = f["X"], f["C"]
    w5 = np.random.default_rng(0).random(5)
    direct = [
        ("bary_1", tag, C, 0.1, H300[:1], None),
        ("bary_5", tag, C, 0.1, H300[:5], None),
        ("bary_90", tag, C, 0.1, H300[:90], None),
        ("bary_weights", tag, C, 0.1, H300[:5], w5),
        ("bary_fixture_cost", tag, C20, 0.1, X20[:50], None),
        ("bary_reg002", tag, C, 0.02, H300[:5], None),
        ("bary_zero_bins", tag, C, 0.1, _sparse(H300[:10]), None),
        ("bary_above_guard", None, C, float(C.max()) / 600, H300[:12], None),
    ]
    return fits, direct


def _other_configs():
    modes = {"brute": {"reuse": False}, "reuse": {"reuse": True},
             "bounds": {"reuse": True, "bounds": "sqrt-metric"}}
    problems = [
        ("euclidean", data.vectors(600, dim=8, k=4, seed=0)[0], geometries.euclidean),
        ("spd_ai", data.spd(120, d=4, k=4)[0], geometries.spd_affine_invariant),
        ("spd_le", data.spd(120, d=4, k=4)[0], geometries.spd_log_euclidean),
        ("subspace", data.subspaces(150, d=10, p=2, k=4)[0], geometries.subspace_chordal),
    ]
    return [(f"{name}_{mode}", X, make, kw)
            for name, X, make in problems for mode, kw in modes.items()]


# --------------------------------------------------------------------------- save

def _path(mean):
    return "vectorized" if getattr(mean, "vectorized", False) else "pot"


def _fit_record(model):
    return {field: np.asarray(getattr(model, field)) for field in FIT_FIELDS}


def save(out):
    from geolloyd.geometries.sinkhorn import SinkhornBarycenter

    record, meta = {}, {}
    fits, direct = _sinkhorn_configs()
    for name, tag, X, k, preset_kw, fit_kw in fits:
        t = time.perf_counter()
        geo = geometries.sinkhorn(**preset_kw)
        model = GeoLloyd(k, **geo, random_state=0, **fit_kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)
        for field, value in _fit_record(model).items():
            record[f"{name}/{field}"] = value
        meta[name] = {"tag": tag, "path": _path(geo["mean"]), "kind": "fit"}
        print(f"{name:22s} {meta[name]['path']:10s} n_iter={model.n_iter_:<3d} "
              f"{time.perf_counter() - t:7.2f}s", flush=True)
    for name, tag, C, reg, members, weights in direct:
        t = time.perf_counter()
        mean = SinkhornBarycenter(C, reg, "sinkhorn_log", 3000 if tag else 300, 1e-7)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bary = mean(members, weights=weights)
        n_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        record[f"{name}/bary"] = np.asarray(bary)
        record[f"{name}/n_convergence_warnings"] = np.asarray(n_warn)
        meta[name] = {"tag": tag, "path": _path(mean), "kind": "barycenter"}
        print(f"{name:22s} {meta[name]['path']:10s} warnings={n_warn} "
              f"{time.perf_counter() - t:7.2f}s", flush=True)
    for name, X, make, fit_kw in _other_configs():
        t = time.perf_counter()
        model = GeoLloyd(4, **{**make(), **fit_kw}, random_state=0, backend="serial")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)
        for field, value in _fit_record(model).items():
            record[f"{name}/{field}"] = value
        meta[name] = {"tag": None, "path": "n/a", "kind": "fit"}
        print(f"{name:22s} {'n/a':10s} n_iter={model.n_iter_:<3d} "
              f"{time.perf_counter() - t:7.2f}s", flush=True)
    record["__meta__"] = np.asarray(json.dumps(meta))
    np.savez(out, **record)
    print(f"wrote {out}")


# --------------------------------------------------------------------------- compare

def _load(path):
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    meta = json.loads(str(arrays.pop("__meta__")))
    return meta, arrays


def _diff(a, b):
    """Max absolute and relative difference of two same-shaped float arrays."""
    if a.size == 0:
        return 0.0, 0.0
    d = np.abs(a.astype(float) - b.astype(float))
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, d)
    scale = np.abs(a.astype(float))
    rel = np.divide(d, scale, out=np.where(d > 0, np.inf, 0.0), where=scale > 0)
    return float(d.max()), float(rel.max())


def compare(base_path, new_path, roundoff_tags):
    base_meta, base = _load(base_path)
    new_meta, new = _load(new_path)
    failures, nonzero = [], {tag: False for tag in roundoff_tags}
    for name, info in base_meta.items():
        if name not in new_meta:
            failures.append(f"{name}: missing from NEW")
            continue
        roundoff = info["tag"] in roundoff_tags
        new_path_ = new_meta[name]["path"]
        if roundoff and new_path_ != "vectorized":
            failures.append(f"{name}: expected the vectorized barycenter, NEW ran {new_path_!r}")
        elif not roundoff and new_path_ != info["path"]:
            failures.append(f"{name}: barycenter path changed {info['path']!r} -> {new_path_!r}")
        keys = sorted(k for k in base if k.startswith(f"{name}/"))
        for key in keys:
            field = key.split("/", 1)[1]
            a, b = base[key], new.get(key)
            if b is None:
                failures.append(f"{key}: missing from NEW")
                continue
            if a.shape != b.shape:
                failures.append(f"{key}: shape {a.shape} -> {b.shape}")
                continue
            if np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                continue
            if roundoff and a.dtype.kind == "f":
                abs_d, rel_d = _diff(a, b)
                ok = np.allclose(b, a, rtol=RTOL, atol=ATOL.get(field, 0.0), equal_nan=True)
                nonzero[info["tag"]] = True
                status = "ok (round-off)" if ok else "FAIL"
                print(f"  {key:45s} max|d|={abs_d:.2e} max rel={rel_d:.2e}  {status}")
                if not ok:
                    failures.append(f"{key}: beyond round-off (max|d|={abs_d:.2e}, rel={rel_d:.2e})")
            else:
                profile = "round-off" if roundoff else "exact"
                if a.dtype.kind == "f":
                    abs_d, rel_d = _diff(a, b)
                    detail = f"max|d|={abs_d:.2e} rel={rel_d:.2e}"
                else:
                    detail = f"{np.count_nonzero(a != b)} of {a.size} entries differ"
                failures.append(f"{key}: differs under the {profile} profile ({detail})")
    for name in new_meta:
        if name not in base_meta:
            print(f"  note: {name} is new in NEW (not compared)")
    for tag, seen in nonzero.items():
        if not seen:
            failures.append(f"tag {tag!r}: no configuration differs at all; the new path "
                            "may not have run")
    n_exact = sum(1 for i in base_meta.values() if i["tag"] not in roundoff_tags)
    print(f"compared {len(base_meta)} configs ({n_exact} exact, "
          f"{len(base_meta) - n_exact} round-off)")
    return failures


# --------------------------------------------------------------------------- torch-check

def _torch_sq_euclidean(X, C):
    Xf, Cf = X.reshape(len(X), -1), C.reshape(len(C), -1)
    return ((Xf * Xf).sum(1)[:, None] - 2.0 * Xf @ Cf.T + (Cf * Cf).sum(1)[None, :]).clamp_min(0)


def _torch_mean(X, weights=None, init=None):
    return X.mean(dim=0) if weights is None else (weights[:, None] * X).sum(0) / weights.sum()


def _agree(ref, new, atol=None):
    """Round-off profile between two fit records; returns a list of failures."""
    atol = {**ATOL, **(atol or {})}
    failures = []
    for field, a in ref.items():
        b = new[field]
        if a.shape != b.shape:
            failures.append(f"{field}: shape {a.shape} vs {b.shape}")
        elif a.dtype.kind == "f":
            if not np.allclose(b, a, rtol=RTOL, atol=atol.get(field, 0.0), equal_nan=True):
                abs_d, rel_d = _diff(a, b)
                failures.append(f"{field}: max|d|={abs_d:.2e} rel={rel_d:.2e}")
        elif not np.array_equal(a, b):
            failures.append(f"{field}: {np.count_nonzero(a != b)} of {a.size} entries differ")
    return failures


def torch_check(out):
    """PyTorch geometries against their numpy counterparts, fit for fit."""
    import torch
    from sklearn.metrics import adjusted_rand_score

    import ot
    from geolloyd import torch_geometry
    from geolloyd.geometries.cost import grid_cost_matrix

    def fit(geo, X, k, **kw):
        model = GeoLloyd(k, **geo, random_state=0, backend="serial", **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)
        return model

    failures, record = [], {}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    X = data.vectors(600, dim=8, k=4, seed=0)[0]
    ref = fit(geometries.euclidean(), X, 4)
    # A settled center's shift is d(c, c) = |c|^2 - 2 c.c + |c|^2, which cancels to round-off
    # of |c|^2 (exactly 0 in numpy, a couple of ulps in torch, whose sum and matmul round
    # differently). ATOL's 1e-13 is set for unit-mass histograms; here |c|^2 is in the
    # hundreds, so the floor scales with it: 8 ulps of the largest |c|^2.
    shift_atol = 8 * np.finfo(float).eps * float((ref.cluster_centers_ ** 2).sum(axis=1).max())
    for device in devices:
        new = fit(torch_geometry(_torch_sq_euclidean, _torch_mean, device=device), X, 4)
        bad = _agree(_fit_record(ref), _fit_record(new),
                     atol={"center_shift_history_": max(ATOL["center_shift_history_"], shift_atol)})
        failures += [f"euclidean {device}: {b}" for b in bad]
        print(f"torch_geometry euclidean {device:4s} float64: "
              f"{'agrees to round-off' if not bad else 'FAIL'}")

    C = grid_cost_matrix((6, 7))
    H = data.histograms(2000, grid=(6, 7), k=4, seed=0)[0]
    kw = {"batch_size": None}
    t = time.perf_counter()
    ref = fit(geometries.sinkhorn(cost=C, batched=True), H, 4, **kw)
    print(f"numpy batched sinkhorn: {time.perf_counter() - t:.2f}s, n_iter={ref.n_iter_}")
    for device in devices:
        t = time.perf_counter()
        new = fit(geometries.sinkhorn_torch(C, device=device), H, 4, **kw)
        seconds = time.perf_counter() - t
        bad = _agree(_fit_record(ref), _fit_record(new))
        failures += [f"sinkhorn_torch {device} float64: {b}" for b in bad]
        for field, value in _fit_record(new).items():
            record[f"sinkhorn_torch_{device}_float64/{field}"] = value
        print(f"sinkhorn_torch {device:4s} float64: {seconds:.2f}s, "
              f"{'agrees to round-off' if not bad else 'FAIL: ' + '; '.join(bad)}")
    if "cuda" in devices:
        toy = _toy_histograms()
        y = np.repeat(np.arange(3), 30)
        model = fit(geometries.sinkhorn_torch(C, device="cuda", dtype="float32"), toy, 3, **kw)
        ari_toy = adjusted_rand_score(y, model.labels_)
        if ari_toy != 1.0:
            failures.append(f"sinkhorn_torch cuda float32: ARI {ari_toy} on the toy blobs")
        t = time.perf_counter()
        new = fit(geometries.sinkhorn_torch(C, device="cuda", dtype="float32"), H, 4, **kw)
        seconds = time.perf_counter() - t
        emd = max(float(ot.emd2(a / a.sum(), b / b.sum(), C))
                  for a, b in zip(ref.cluster_centers_, new.cluster_centers_))
        print(f"sinkhorn_torch cuda float32: {seconds:.2f}s; toy-blob ARI {ari_toy:.4f} (gated); "
              f"vs numpy float64 on 2000 rows: ARI {adjusted_rand_score(ref.labels_, new.labels_):.4f}, "
              f"label diffs {int((ref.labels_ != new.labels_).sum())}, max center emd2 {emd:.1e}, "
              f"inertia rel diff {abs(new.inertia_ - ref.inertia_) / ref.inertia_:.1e}, "
              f"n_iter {new.n_iter_} (float64 {ref.n_iter_})")
    np.savez(out, **record)
    return failures


# --------------------------------------------------------------------------- compare-csv

AGREEMENT = {"max_center_emd2", "inertia_rel_diff", "max_abs_diff", "near_tie_gap"}


def _timing(column):
    return ("seconds" in column or column in ("time_ratio", "speedup", "threads")
            or column.startswith("t_"))


def _read_csv(path, key):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for row in rows:
        k = tuple(row[c] for c in key)
        if k in out:
            raise SystemExit(f"{path}: duplicate key {k}; pass a longer --key")
        out[k] = row
    return out


def compare_csv(base_path, new_path, key):
    base, new = _read_csv(base_path, key), _read_csv(new_path, key)
    failures = []
    for k, row in base.items():
        if k not in new:
            failures.append(f"row {k}: missing from NEW")
            continue
        for column, a in row.items():
            if column in key or _timing(column):
                continue
            b = new[k].get(column)
            if a == b:
                continue
            if column in AGREEMENT and a and b:
                fa, fb = float(a), float(b)
                if np.isclose(fb, fa, rtol=1e-9, atol=1e-12):
                    print(f"  row {k} {column}: {a} -> {b} (round-off)")
                    continue
            failures.append(f"row {k} {column}: {a!r} -> {b!r}")
    for k in new:
        if k not in base:
            print(f"  note: row {k} is new in NEW (not compared)")
    print(f"compared {len(base)} rows")
    return failures


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("save")
    p.add_argument("out", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--roundoff-tag", action="append", default=[])
    p = sub.add_parser("torch-check")
    p.add_argument("out", type=Path)
    p = sub.add_parser("compare-csv")
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--key", required=True, help="comma-separated key columns")
    args = parser.parse_args()

    if args.cmd == "save":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out)
        return
    if args.cmd == "compare":
        failures = compare(args.base, args.new, set(args.roundoff_tag))
    elif args.cmd == "torch-check":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        failures = torch_check(args.out)
    else:
        failures = compare_csv(args.base, args.new, args.key.split(","))
    if failures:
        print(f"\nFAILED ({len(failures)}):")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
