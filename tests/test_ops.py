"""Distance and median kernels: the PyTorch path against scipy/numpy, the fallback when
PyTorch is missing or disabled, and the fits that use them."""
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from geolloyd import GeoLloyd, _ops, geometries


@pytest.fixture(params=["torch", "fallback"])
def path(request, monkeypatch):
    if request.param == "torch":
        pytest.importorskip("torch")
        monkeypatch.delenv("GEOLLOYD_DISABLE_TORCH", raising=False)
    else:
        monkeypatch.setenv("GEOLLOYD_DISABLE_TORCH", "1")
    return request.param


@pytest.mark.parametrize("n", [1, 2, 7, 64, 101])
def test_median_matches_numpy(path, n):
    rng = np.random.default_rng(n)
    F = rng.random((n, 9))
    F[:, 3] = 0.5                                     # ties
    np.testing.assert_array_equal(_ops.median(F), np.median(F, axis=0))
    np.testing.assert_array_equal(_ops.median(F[:, ::2]), np.median(F[:, ::2], axis=0))  # non-contiguous


def test_l1_matches_scipy(path):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(300, 17)), rng.normal(size=(5, 17))
    np.testing.assert_array_equal(_ops.cdist_l1(A, B), cdist(A, B, "cityblock"))


def test_sqeuclidean_matches_scipy(path):
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(300, 17)), rng.normal(size=(5, 17))
    D = _ops.cdist_sqeuclidean(A, B)
    np.testing.assert_allclose(D, cdist(A, B, "sqeuclidean"), rtol=1e-12, atol=1e-12)
    assert (D >= 0).all() and isinstance(D, np.ndarray) and D.dtype == np.float64
    assert np.allclose(np.diag(_ops.cdist_sqeuclidean(A, A)), 0.0)


def test_fits_agree_across_paths(monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    H = rng.random((400, 12)) ** 3
    H /= H.sum(axis=1, keepdims=True)
    fits = {}
    for flag in ("", "1"):
        monkeypatch.setenv("GEOLLOYD_DISABLE_TORCH", flag) if flag else monkeypatch.delenv(
            "GEOLLOYD_DISABLE_TORCH", raising=False)
        geo = geometries.wasserstein1(12)
        fits[flag] = GeoLloyd(4, **geo, random_state=0, max_iter=200).fit(H)
    np.testing.assert_array_equal(fits[""].labels_, fits["1"].labels_)
    np.testing.assert_array_equal(fits[""].cluster_centers_, fits["1"].cluster_centers_)


def test_fallback_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    monkeypatch.setattr(_ops, "_TORCH", None)
    monkeypatch.delenv("GEOLLOYD_DISABLE_TORCH", raising=False)
    F = np.random.default_rng(3).random((10, 4))
    np.testing.assert_array_equal(_ops.median(F), np.median(F, axis=0))
    assert _ops._TORCH is False
