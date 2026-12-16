"""sinkhorn_torch: the batched Sinkhorn preset in PyTorch, checked against the numpy one."""
import pickle
import sys
import warnings

import numpy as np
import pytest

ot = pytest.importorskip("ot")
torch = pytest.importorskip("torch")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402
from geolloyd.geometries.sinkhorn import (  # noqa: E402
    BATCHED_MAX_RATIO,
    BatchedSinkhornDistance,
    _log_barycenter,
)
from geolloyd.geometries.sinkhorn_torch import (  # noqa: E402
    FLOAT32_MAX_RATIO,
    FLOAT32_MIN_STOP_THR_BARYCENTER,
    FLOAT32_MIN_STOP_THR_DISTANCE,
    TorchSinkhornBarycenter,
    TorchSinkhornDistance,
    _log_barycenter as _torch_log_barycenter,
    _sinkhorn_cost,
    sinkhorn_torch,
)

TOY_COST = grid_cost_matrix((6, 7), metric="euclidean")
CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _toy_histograms(n_per=30, seed=0):
    """Three well-separated unit-mass blobs on the 6x7 grid (as in test_sinkhorn.py)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
    data, labels = [], []
    for k, (r0, c0) in enumerate([(0, 0), (5, 6), (0, 6)]):
        base = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 1.5).ravel()
        for _ in range(n_per):
            h = base * rng.uniform(0.8, 1.2, size=42) + 1e-6
            data.append(h / h.sum())
            labels.append(k)
    return np.asarray(data), np.asarray(labels)


def _sparse_histograms():
    x, _ = _toy_histograms(n_per=10)
    x[x < np.quantile(x, 0.5)] = 0.0
    x = np.vstack([x, np.eye(42)[[0, 13, 41]]])
    return x / x.sum(axis=1, keepdims=True)


def _centers(x, k=8, seed=1):
    return x[np.random.default_rng(seed).choice(len(x), k, replace=False)]


def _n_warned(fn, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args)
    return out, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def _pair(num_iter=3000, reg=0.1, stop_thr=1e-7, **kw):
    ref = BatchedSinkhornDistance(TOY_COST, reg, "sinkhorn_log", num_iter, stop_thr)
    return ref, TorchSinkhornDistance(TOY_COST, reg, num_iter, stop_thr, device="cpu", **kw)


# --------------------------------------------------------------------------- distance

def test_distance_matches_numpy_batched():
    x, _ = _toy_histograms(n_per=40)
    ref, tor = _pair()
    np.testing.assert_allclose(tor(x, _centers(x)), ref(x, _centers(x)), rtol=1e-12, atol=0)


def test_distance_counts_each_capped_problem_like_numpy():
    x, _ = _toy_histograms(n_per=10)
    ref, tor = _pair(num_iter=15, reg=0.02)
    c = _centers(x, k=4)
    out_ref, n_ref = _n_warned(ref, x, c)
    out_tor, n_tor = _n_warned(tor, x, c)
    assert 0 < n_tor == n_ref < x.shape[0] * c.shape[0]
    np.testing.assert_allclose(out_tor, out_ref, rtol=1e-12, atol=0)


def test_distance_is_independent_of_batch():
    x, _ = _toy_histograms(n_per=20)
    c = _centers(x)
    _, tor = _pair()
    whole = tor(x, c)
    for size in (1, 7, 32):
        parts = np.vstack([tor(x[s:s + size], c) for s in range(0, len(x), size)])
        np.testing.assert_allclose(parts, whole, rtol=1e-12, atol=0)


def test_distance_accepts_zero_bins():
    x = _sparse_histograms()
    c = x[[0, 12, 31, 32]]
    ref, tor = _pair(num_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        out_ref, out_tor = ref(x, c), tor(x, c)
    assert np.isfinite(out_tor).all()
    np.testing.assert_allclose(out_tor, out_ref, rtol=1e-12, atol=0)


def test_underflow_raises_rather_than_corrupting():
    x, _ = _toy_histograms(n_per=5)
    reg = TOY_COST.max() / 1000
    X = torch.as_tensor(x)
    K = torch.exp(-torch.as_tensor(TOY_COST) / reg)
    with pytest.raises(FloatingPointError):
        _sinkhorn_cost(X, X[:3], K, K * torch.as_tensor(TOY_COST), 100, 1e-7)


# --------------------------------------------------------------------------- barycenter

def _bary_cases():
    x, _ = _toy_histograms()
    w = np.random.default_rng(0).random(5)
    return {
        "1 member": (x[:1], 0.1, None),
        "5 members": (x[[0, 30, 60, 1, 31]], 0.1, None),
        "90 members": (x, 0.1, None),
        "weights": (x[[0, 30, 60, 1, 31]], 0.1, w / w.sum()),
        "reg 0.02": (x[[0, 30, 60, 1, 31]], 0.02, None),
        "zero bins": (_sparse_histograms()[:10], 0.1, None),
    }


@pytest.mark.parametrize("case", list(_bary_cases()))
def test_barycenter_matches_numpy(case):
    x, reg, w = _bary_cases()[case]
    K = np.exp(-TOY_COST / reg)
    ref, ref_iter, ref_conv = _log_barycenter(x.T, K, w, 3000, 1e-7)
    out, n_iter, conv = _torch_log_barycenter(
        torch.as_tensor(x.T), torch.as_tensor(K), None if w is None else torch.as_tensor(w),
        3000, 1e-7)
    assert (n_iter, conv) == (ref_iter, ref_conv)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-12, atol=0)


def test_barycenter_object_warns_once_when_capped():
    x, _ = _toy_histograms(n_per=5)
    bary = TorchSinkhornBarycenter(TOY_COST, 0.1, 5, 1e-7, device="cpu")
    out, n = _n_warned(bary, x)
    assert n == 1 and out.shape == (42,)


# --------------------------------------------------------------------------- guards

def test_guards():
    reg_ok = TOY_COST.max() / BATCHED_MAX_RATIO
    sinkhorn_torch(TOY_COST, reg=reg_ok, device="cpu")
    with pytest.raises(ValueError, match="exceeds"):
        sinkhorn_torch(TOY_COST, reg=reg_ok / 2, device="cpu")
    reg32 = TOY_COST.max() / FLOAT32_MAX_RATIO
    sinkhorn_torch(TOY_COST, reg=reg32, device="cpu", dtype="float32")
    with pytest.raises(ValueError, match="exceeds"):
        sinkhorn_torch(TOY_COST, reg=reg32 / 2, device="cpu", dtype="float32")
    floor = max(FLOAT32_MIN_STOP_THR_DISTANCE, FLOAT32_MIN_STOP_THR_BARYCENTER)
    with pytest.raises(ValueError, match="stop_thr"):
        sinkhorn_torch(TOY_COST, stop_thr=floor / 10, device="cpu", dtype="float32")
    with pytest.raises(ValueError, match="dtype"):
        sinkhorn_torch(TOY_COST, dtype="float16")


def test_float32_guards_apply_in_tensor_mode():
    """A float64 preset called with float32 tensors computes in float32, so it checks the
    float32 limits on the call."""
    x, _ = _toy_histograms(n_per=2)
    X = torch.as_tensor(x, dtype=torch.float32)
    too_small = TorchSinkhornDistance(TOY_COST, TOY_COST.max() / (2 * FLOAT32_MAX_RATIO),
                                      100, 1e-3, device="cpu")
    with pytest.raises(ValueError, match="exceeds"):
        too_small(X, X[:2])
    tight = TorchSinkhornDistance(TOY_COST, 0.1, 100, FLOAT32_MIN_STOP_THR_DISTANCE / 10)
    with pytest.raises(ValueError, match="stop_thr"):
        tight(X, X[:2])


# --------------------------------------------------------------------------- fits

def test_fit_matches_numpy_batched_preset():
    x, _ = _toy_histograms()
    kw = {"max_iter": 20, "init": x[[0, 1, 2]], "reuse": False, "random_state": 0,
          "backend": "serial", "batch_size": None}  # a deliberately poor start
    ref = GeoLloyd(3, **geometries.sinkhorn(cost=TOY_COST, batched=True), **kw).fit(x)
    fit = GeoLloyd(3, **sinkhorn_torch(TOY_COST, device="cpu"), **kw).fit(x)
    assert fit.labels_.tolist() == ref.labels_.tolist()
    assert ((fit.n_iter_, fit.converged_, fit.n_unconverged_, fit.n_distance_solves_,
             fit.n_mean_solves_, fit.n_reseeds_)
            == (ref.n_iter_, ref.converged_, ref.n_unconverged_, ref.n_distance_solves_,
                ref.n_mean_solves_, ref.n_reseeds_))
    np.testing.assert_allclose(fit.cluster_centers_, ref.cluster_centers_, rtol=1e-9)
    np.testing.assert_allclose(fit.center_shift_history_, ref.center_shift_history_,
                               rtol=1e-9, atol=1e-13)


def test_preset_pickles_and_runs_in_worker_processes():
    geo = sinkhorn_torch(TOY_COST)  # device=None stays unresolved until a call
    restored = pickle.loads(pickle.dumps(geo))
    assert restored["distance"].device is None and restored["center_tol"] == 9e-5
    x, y = _toy_histograms(n_per=10)
    geo = sinkhorn_torch(TOY_COST, device="cpu")
    model = GeoLloyd(3, **geo, max_iter=10, random_state=0, backend="processes",
                     n_jobs=2).fit(x)
    assert adjusted_rand_score(y, model.labels_) == 1.0


def test_without_torch_raises_a_clear_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"geolloyd\[torch\]"):
        sinkhorn_torch(TOY_COST)


# --------------------------------------------------------------------------- gradients

def _grad_problem():
    C = grid_cost_matrix((6,), metric="euclidean")
    rng = np.random.default_rng(0)
    H = rng.random((4, 6)) + 0.1
    H = torch.tensor(H / H.sum(axis=1, keepdims=True), requires_grad=True)
    return C, H


def test_distance_gradients_are_exact():
    """A fixed iteration count (stop_thr=0) keeps the function smooth for finite
    differences; autograd then has to match them."""
    C, H = _grad_problem()
    dist = TorchSinkhornDistance(C, 0.1, 50, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        assert torch.autograd.gradcheck(lambda a, b: dist(a, b), (H[:2], H[2:]))


def test_barycenter_gradients_are_exact():
    C, H = _grad_problem()
    bary = TorchSinkhornBarycenter(C, 0.1, 50, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        assert torch.autograd.gradcheck(lambda a: bary(a), (H,))


# --------------------------------------------------------------------------- CUDA

@cuda
def test_cuda_float64_matches_cpu():
    x, _ = _toy_histograms(n_per=20)
    c = _centers(x)
    cpu = TorchSinkhornDistance(TOY_COST, 0.1, 3000, 1e-7, device="cpu")
    gpu = TorchSinkhornDistance(TOY_COST, 0.1, 3000, 1e-7, device="cuda")
    np.testing.assert_allclose(gpu(x, c), cpu(x, c), rtol=1e-12, atol=0)
    bcpu = TorchSinkhornBarycenter(TOY_COST, 0.1, 3000, 1e-7, device="cpu")
    bgpu = TorchSinkhornBarycenter(TOY_COST, 0.1, 3000, 1e-7, device="cuda")
    np.testing.assert_allclose(bgpu(x), bcpu(x), rtol=1e-12, atol=0)


@cuda
def test_cuda_float32_fit_recovers_the_clusters():
    x, y = _toy_histograms()
    geo = sinkhorn_torch(TOY_COST, device="cuda", dtype="float32")
    model = GeoLloyd(3, **geo, max_iter=20, random_state=0, backend="serial",
                     batch_size=None).fit(x)
    assert np.isfinite(model.cluster_centers_).all()
    assert adjusted_rand_score(y, model.labels_) == 1.0


@cuda
def test_cuda_float32_refuses_tf32():
    x, _ = _toy_histograms(n_per=2)
    dist = sinkhorn_torch(TOY_COST, device="cuda", dtype="float32")["distance"]
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.raises(ValueError, match="TF32"):
            dist(x, x[:2])
    finally:
        torch.set_float32_matmul_precision(before)


def test_validate_rejects_rows_that_do_not_sum_to_one():
    validate = geometries.sinkhorn_torch(grid_cost_matrix((6, 7), metric="euclidean"),
                                         device="cpu")["validate"]
    H = np.full((2, 42), 1 / 42)
    validate(H)
    with pytest.raises(ValueError, match="do not sum to 1"):
        validate(2 * H)
    with pytest.raises(ValueError, match="num_iter"):
        geometries.sinkhorn_torch(grid_cost_matrix((6, 7), metric="euclidean"), num_iter=0)
