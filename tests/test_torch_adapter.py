"""geolloyd.torch_geometry: PyTorch callables as a GeoLloyd distance and mean."""
import multiprocessing
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.datasets import make_blobs

torch = pytest.importorskip("torch")

from geolloyd import GeoLloyd, geometries, torch_geometry  # noqa: E402

# Module level, so the processes backend can import them.


def sq_euclidean(X, C):
    """The torch twin of geometries.euclidean.SquaredEuclidean."""
    Xf, Cf = X.reshape(len(X), -1), C.reshape(len(C), -1)
    D = (Xf * Xf).sum(1)[:, None] - 2.0 * Xf @ Cf.T + (Cf * Cf).sum(1)[None, :]
    return D.clamp_min(0.0)


def arithmetic_mean(X, weights=None, init=None):
    if weights is None:
        return X.mean(dim=0)
    return (weights[:, None] * X).sum(dim=0) / weights.sum()


def wrong_shape(X, C):
    return torch.zeros(len(X), len(C) + 1, dtype=X.dtype)


def _blobs(n=400):
    X, _ = make_blobs(n_samples=n, n_features=5, centers=4, cluster_std=2.5, random_state=0)
    return X


def _fit(geo, X, **kw):
    kw = {"init": X[[0, 100, 200, 300]], "max_iter": 50, "random_state": 0, **kw}
    return GeoLloyd(4, **geo, **kw).fit(X)


def test_fit_matches_the_numpy_euclidean_preset():
    X = _blobs()
    ref = _fit(geometries.euclidean(), X)
    fit = _fit(torch_geometry(sq_euclidean, arithmetic_mean, device="cpu"), X)
    assert np.array_equal(fit.labels_, ref.labels_)
    assert ((fit.n_iter_, fit.converged_, fit.n_distance_solves_, fit.n_mean_solves_)
            == (ref.n_iter_, ref.converged_, ref.n_distance_solves_, ref.n_mean_solves_))
    np.testing.assert_allclose(fit.cluster_centers_, ref.cluster_centers_, rtol=1e-9)
    np.testing.assert_allclose(fit.inertia_history_, ref.inertia_history_, rtol=1e-9)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_numpy_mode_returns_float64_numpy(dtype):
    geo = torch_geometry(sq_euclidean, arithmetic_mean, device="cpu", dtype=dtype)
    X = _blobs()[:10]
    D = geo["distance"](X, X[:3])
    ref = geometries.euclidean()["distance"](X, X[:3])
    assert isinstance(D, np.ndarray) and D.dtype == np.float64 and D.shape == (10, 3)
    atol = 1e-9 if dtype == "float64" else 1e-4 * ref.max()
    np.testing.assert_allclose(D, ref, rtol=1e-6, atol=atol)
    m = geo["mean"](X, weights=None, init=X[0])
    assert isinstance(m, np.ndarray) and m.dtype == np.float64 and m.shape == (5,)


def test_tensor_mode_returns_tensors_with_gradients():
    geo = torch_geometry(sq_euclidean, arithmetic_mean, device="cpu")
    X = torch.tensor(_blobs()[:6], requires_grad=True)
    D = geo["distance"](X, _blobs()[:2])  # numpy centers follow X's device and dtype
    assert isinstance(D, torch.Tensor) and D.dtype == torch.float64 and D.grad_fn is not None
    D.sum().backward()
    assert X.grad is not None and X.grad.shape == X.shape
    m = geo["mean"](X, weights=np.ones(6))
    assert isinstance(m, torch.Tensor) and m.grad_fn is not None
    X32 = torch.tensor(_blobs()[:6], dtype=torch.float32)
    assert geo["distance"](X32, _blobs()[:2]).dtype == torch.float32


def test_wrong_output_shape_is_reported_by_the_engine():
    X = _blobs(40)
    with pytest.raises(ValueError, match="must return shape"):
        GeoLloyd(2, **torch_geometry(wrong_shape, arithmetic_mean, device="cpu"),
                 init=X[:2]).fit(X)


def test_pickles_and_runs_in_worker_processes():
    geo = torch_geometry(sq_euclidean, arithmetic_mean, device="cpu")
    X = _blobs()
    clone = pickle.loads(pickle.dumps(geo))
    np.testing.assert_array_equal(clone["distance"](X, X[:3]), geo["distance"](X, X[:3]))
    serial = _fit(geo, X)
    procs = _fit(geo, X, backend="processes", n_jobs=2)
    assert np.array_equal(procs.labels_, serial.labels_)


def test_a_lambda_under_processes_gets_the_engine_message():
    geo = torch_geometry(lambda X, C: sq_euclidean(X, C), arithmetic_mean, device="cpu")
    with pytest.raises(TypeError, match="picklable"):
        GeoLloyd(2, **geo, backend="processes", n_jobs=2).fit(_blobs(20))


def test_cuda_is_refused_inside_a_worker(monkeypatch):
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    geo = torch_geometry(sq_euclidean, arithmetic_mean, device="cuda")
    with pytest.raises(RuntimeError, match="worker process"):
        geo["distance"](np.ones((2, 2)), np.ones((1, 2)))


def test_import_geolloyd_does_not_import_torch():
    code = "import sys, geolloyd, geolloyd.geometries; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"


def test_without_torch_raises_a_clear_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    with pytest.raises(ImportError, match=r"geolloyd\[torch\]"):
        torch_geometry(sq_euclidean, arithmetic_mean)
