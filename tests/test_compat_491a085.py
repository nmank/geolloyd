"""Numerical compatibility with geolloyd 491a085, the commit published results were fitted with.

``tests/fixtures/compat_491a085.npz`` holds reference fits of the three entropic-OT presets
(``sinkhorn`` on the CPU through POT, ``sinkhorn_torch`` and ``unbalanced_sinkhorn`` in
PyTorch on the CPU), made by geolloyd at 491a085, plus that commit's defaults, signatures
and the private helpers other code imports. Every later version must reproduce them:
labels and counts exactly, floats to 1e-12.

Regenerate only from 491a085 itself, never from a newer checkout::

    git archive 491a085 | tar -x -C /tmp/geolloyd-491a085
    PYTHONPATH=/tmp/geolloyd-491a085/src python tests/test_compat_491a085.py

The script refuses to write unless the geolloyd it imports has exactly the sources of
491a085 (``SOURCE_SHA256_491A085``).
"""
import os

if __name__ == "__main__":
    # Fix the thread counts before numpy and torch load, so the reference is reproducible.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "compat_491a085.npz"
RTOL = ATOL = 1e-12
FIT_FIELDS = ("labels_", "cluster_centers_", "inertia_", "n_iter_", "inertia_history_",
              "center_shift_history_", "converged_", "n_reseeds_", "n_retired_clusters_",
              "n_distance_solves_", "n_mean_solves_", "n_unconverged_")
EXACT_FIELDS = ("labels_", "n_iter_", "converged_", "n_reseeds_", "n_retired_clusters_",
                "n_distance_solves_", "n_mean_solves_", "n_unconverged_")
# sha256 of every src/geolloyd/**/*.py at 491a085, concatenated in byte order of path.
SOURCE_SHA256_491A085 = "574215fd68428dcad8b4a1f8bc160b315fd5cda2b18716fe9eb29727f07def25"

HAVE_OT = importlib.util.find_spec("ot") is not None
HAVE_TORCH = importlib.util.find_spec("torch") is not None


# --------------------------------------------------------------------------- data

def _blobs(n_per=30, seed=0):
    """Three well-separated unit-mass blobs on the 6x7 grid."""
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
    rows = []
    for r0, c0 in [(0, 0), (5, 6), (0, 6)]:
        base = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 1.5).ravel()
        for _ in range(n_per):
            h = base * rng.uniform(0.8, 1.2, size=42) + 1e-6
            rows.append(h / h.sum())
    return np.asarray(rows)


def _measures(seed=1):
    """The blobs at total masses in [0.3, 1]: cloud-fraction-like, not unit mass."""
    X = _blobs(seed=seed)
    return X * np.random.default_rng(seed).uniform(0.3, 1.0, size=(len(X), 1))


def _dead_spike():
    dead = np.full(42, 1e-9)
    dead[5 * 7 + 0] = 1.0
    return dead / dead.sum()


def _data():
    C = grid_cost_matrix((6, 7))
    X = _blobs()
    M = _measures()
    # Starting centers like a k-means initialisation: perturbed members of each blob.
    init = X[[3, 41, 77]] * np.random.default_rng(2).uniform(0.9, 1.1, size=(3, 42))
    init /= init.sum(axis=1, keepdims=True)
    init_m = M[[3, 41, 77]]
    return C, X, M, init, init_m


# --------------------------------------------------------------------------- configs

def _configs():
    """(name, needs, preset, preset kwargs, data key, init key, engine kwargs)."""
    proc = {"backend": "processes", "n_jobs": 2, "batch_size": 16}
    serial = {"backend": "serial"}
    torch_cpu = {"device": "cpu", "dtype": "float64"}
    return [
        ("sk_serial", "ot", "sinkhorn", {}, "X", "init", serial),
        ("sk_processes", "ot", "sinkhorn", {}, "X", "init", proc),
        ("sk_batched", "ot", "sinkhorn", {"batched": True}, "X", "init",
         {"backend": "serial", "batch_size": None}),
        ("sk_batched_plain", "ot", "sinkhorn", {"batched": True, "method": "sinkhorn"}, "X",
         "init", {"backend": "serial", "batch_size": None}),
        ("sk_random_init", "ot", "sinkhorn", {}, "X", "random",
         {**serial, "random_state": 7}),
        ("sk_subsample", "ot", "sinkhorn", {}, "X", "init",
         {**proc, "mean_subsample": 10, "random_state": 0}),
        ("sk_reseed", "ot", "sinkhorn", {}, "X", "dead", {**proc, "max_iter": 10}),
        ("sk_capped", "ot", "sinkhorn", {"num_iter": 3}, "X", "init",
         {**serial, "max_iter": 3, "reuse": False}),
        ("skt_default", "torch+ot", "sinkhorn_torch", torch_cpu, "X", "init",
         {"backend": "serial", "batch_size": None}),
        ("skt_capped", "torch+ot", "sinkhorn_torch", {**torch_cpu, "num_iter": 5}, "X", "init",
         {"backend": "serial", "batch_size": None, "max_iter": 3}),
        ("ub_default", "torch", "unbalanced_sinkhorn", torch_cpu, "M", "init_m",
         {"backend": "serial", "batch_size": None}),
        ("ub_reg_m", "torch", "unbalanced_sinkhorn", {**torch_cpu, "reg": 0.1, "reg_m": 0.5},
         "M", "init_m", {"backend": "serial", "batch_size": None}),
        ("ub_chunk", "torch", "unbalanced_sinkhorn", {**torch_cpu, "chunk": 64}, "M", "init_m",
         {"backend": "serial", "batch_size": 32}),
        ("ub_processes", "torch", "unbalanced_sinkhorn", torch_cpu, "M", "init_m", proc),
    ]


def _have(needs):
    return {"ot": HAVE_OT, "torch": HAVE_TORCH, "torch+ot": HAVE_TORCH and HAVE_OT}[needs]


def _fit(name, preset, preset_kw, data_key, init_key, engine_kw):
    C, X, M, init, init_m = _data()
    data = {"X": X, "M": M}[data_key]
    start = {"init": init, "init_m": init_m, "random": "random",
             "dead": np.stack([X[0], X[30], _dead_spike()])}[init_key]
    geometry = getattr(geometries, preset)(C, **preset_kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = GeoLloyd(3, **geometry, init=start, **engine_kw).fit(data)
    return {f"{name}__{field}": np.asarray(getattr(model, field)) for field in FIT_FIELDS}


def _direct():
    """distance() on fixed rows and centers, outside the engine."""
    C, X, M, init, init_m = _data()
    out = {}
    if HAVE_OT:
        out["direct__sinkhorn"] = geometries.sinkhorn(C)["distance"](X[:12], init)
        out["direct__sinkhorn_batched"] = geometries.sinkhorn(C, batched=True)["distance"](
            X[:12], init)
    if HAVE_TORCH and HAVE_OT:
        out["direct__sinkhorn_torch"] = geometries.sinkhorn_torch(
            C, device="cpu", dtype="float64")["distance"](X[:12], init)
    if HAVE_TORCH:
        out["direct__unbalanced_sinkhorn"] = geometries.unbalanced_sinkhorn(
            C, device="cpu", dtype="float64")["distance"](M[:12], init_m)
    return out


def _private():
    """The private unbalanced helpers that other code imports by name."""
    import torch

    from geolloyd.geometries.unbalanced_sinkhorn import _FLOOR, _kl, _uot_plans

    rng = np.random.default_rng(3)
    p = torch.from_numpy(rng.uniform(0.0, 1.0, size=(4, 9)))
    q = torch.from_numpy(rng.uniform(0.1, 1.0, size=(4, 9)))
    cost = grid_cost_matrix((3, 3))
    logK = torch.from_numpy(-cost / 0.1)
    la, lb = torch.log(p + _FLOOR), torch.log(q + _FLOOR)
    fi = 1.0 / (1.0 + 0.1)
    plans, n_open = _uot_plans(la, lb, logK, fi, 200, 1e-9)
    return {"private__FLOOR": np.asarray(_FLOOR), "private__kl": _kl(p, q).numpy(),
            "private__uot_plans": plans.numpy(), "private__uot_n_open": np.asarray(n_open)}


# --------------------------------------------------------------------------- API surface

def _json(obj):
    return json.dumps(obj, sort_keys=True, default=repr)


def _api():
    """Defaults, signatures and preset contents, as JSON strings."""
    C = grid_cost_matrix((6, 7))
    params = GeoLloyd(3, None, None).get_params()
    for key in ("distance", "mean"):
        params.pop(key)
    api = {"geolloyd_defaults": params}
    names = ("sinkhorn", "sinkhorn_torch", "unbalanced_sinkhorn")
    api["signatures"] = {n: str(inspect.signature(getattr(geometries, n))) for n in names}
    api["signatures"]["GeoLloyd"] = str(inspect.signature(GeoLloyd))
    presets = {}
    if HAVE_OT:
        presets["sinkhorn"] = geometries.sinkhorn(C)
        presets["sinkhorn_batched"] = geometries.sinkhorn(C, batched=True)
    if HAVE_TORCH and HAVE_OT:
        presets["sinkhorn_torch"] = geometries.sinkhorn_torch(C, device="cpu")
    if HAVE_TORCH:
        presets["unbalanced_sinkhorn"] = geometries.unbalanced_sinkhorn(C, device="cpu")
    api["presets"] = {name: {k: _describe(v) for k, v in p.items()}
                      for name, p in presets.items()}
    return api


def _describe(value):
    """``repr`` plus the public attributes: the solver settings a ``repr`` may leave out.

    Arrays enter by hash only for the input ``cost`` (exact arithmetic, so the same bytes on
    every platform); derived arrays such as Gibbs kernels by shape, since ``exp`` may differ
    in the last bit between builds.
    """
    if not hasattr(value, "__dict__"):
        return repr(value)
    attrs = {}
    for k, v in sorted(vars(value).items()):
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray):
            attrs[k] = (hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                        if k == "cost" else f"ndarray{v.shape}")
        else:
            attrs[k] = repr(v)
    head = (repr(value) if type(value).__repr__ is not object.__repr__
            else f"{type(value).__module__}.{type(value).__qualname__}")
    return f"{head} {_json(attrs)}"


# --------------------------------------------------------------------------- tests

@pytest.fixture(scope="module")
def reference():
    with np.load(FIXTURE) as f:
        return {k: f[k] for k in f.files}


def _compare(ref, new, key, exact):
    if exact or ref.dtype.kind in "biu":
        np.testing.assert_array_equal(new, ref, err_msg=key)
    else:
        assert new.shape == ref.shape, key
        np.testing.assert_allclose(new, ref, rtol=RTOL, atol=ATOL, err_msg=key)


@pytest.mark.parametrize("config", _configs(), ids=lambda c: c[0])
def test_fit_matches_491a085(reference, config):
    name, needs, *spec = config
    if not _have(needs):
        pytest.skip(f"needs {needs}")
    new = _fit(name, *spec)
    for key, value in new.items():
        _compare(reference[key], value, key, key.split("__")[1] in EXACT_FIELDS)


def test_distance_matches_491a085(reference):
    new = _direct()
    if not new:
        pytest.skip("needs POT or PyTorch")
    for key, value in new.items():
        _compare(reference[key], np.asarray(value), key, exact=False)


def test_private_unbalanced_helpers_match_491a085(reference):
    pytest.importorskip("torch")
    for key, value in _private().items():
        _compare(reference[key], value, key, exact=key.endswith(("n_open", "FLOOR")))


# The only API differences from 491a085 that are allowed, each a stricter input check that
# leaves the numerics of accepted input unchanged: (preset, key) -> how the 491a085
# description must be transformed to give the current one.
def _with_unit_mass(described):
    """A 491a085 ``ValidateHistograms`` description, plus ``unit_mass=True`` (added after v0.1.0)."""
    head, sep, attrs = described.partition(" {")
    assert head.startswith("ValidateHistograms(") and head.endswith(")"), described
    attrs = json.loads("{" + attrs)
    attrs["unit_mass"] = repr(True)
    return f"{head[:-1]}, unit_mass=True) {_json(attrs)}"


ALLOWED_API_CHANGES = {
    ("sinkhorn", "validate"): _with_unit_mass,
    ("sinkhorn_batched", "validate"): _with_unit_mass,
    ("sinkhorn_torch", "validate"): _with_unit_mass,
}


def test_defaults_and_signatures_match_491a085(reference):
    ref = json.loads(str(reference["api"]))
    new = json.loads(_json(_api()))
    assert new["geolloyd_defaults"] == ref["geolloyd_defaults"]
    assert new["signatures"] == ref["signatures"]
    for name, preset in new["presets"].items():
        expected = {k: ALLOWED_API_CHANGES.get((name, k), lambda v: v)(v)
                    for k, v in ref["presets"][name].items()}
        assert preset == expected, name


def test_public_names():
    import geolloyd
    from geolloyd.geometries import sinkhorn, sinkhorn_torch, unbalanced_sinkhorn  # noqa: F401

    assert {"GeoLloyd", "ConvergenceWarning", "geometries"} <= set(dir(geolloyd))
    fitted = GeoLloyd(2, **geometries.euclidean(), init="random", random_state=0).fit(
        np.random.default_rng(0).normal(size=(20, 2)))
    for attr in ("labels_", "cluster_centers_", "inertia_", "n_iter_", "inertia_history_",
                 "center_shift_history_"):
        assert hasattr(fitted, attr), attr


# --------------------------------------------------------------------------- writer

def _source_sha256():
    import geolloyd

    root = Path(geolloyd.__file__).parent
    files = sorted(root.rglob("*.py"), key=lambda f: "./" + f.relative_to(root).as_posix())
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def _write():
    import geolloyd

    if not (HAVE_OT and HAVE_TORCH):
        sys.exit("the reference needs POT and PyTorch")
    digest = _source_sha256()
    if digest != SOURCE_SHA256_491A085:
        sys.exit(f"refusing to write: {geolloyd.__file__} is not geolloyd 491a085 "
                 f"(source sha256 {digest})")
    import ot
    import scipy
    import sklearn
    import torch

    torch.set_num_threads(1)
    out = {}
    for name, needs, *spec in _configs():
        out.update(_fit(name, *spec))
    out.update(_direct())
    out.update(_private())
    out["api"] = np.asarray(_json(_api()))
    out["meta"] = np.asarray(_json({
        "geolloyd_commit": "491a085", "source_sha256": digest,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pot": ot.__version__,
        "torch": torch.__version__, "machine": platform.machine(),
    }))
    np.savez_compressed(FIXTURE, **out)
    print(f"wrote {len(out)} arrays to {FIXTURE}")


if __name__ == "__main__":
    _write()
