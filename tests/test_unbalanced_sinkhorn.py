"""Unbalanced Sinkhorn geometry: distance and barycenter against POT, the balanced and
small-reg limits, empty measures, products, and a fit."""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

torch = pytest.importorskip("torch")
ot = pytest.importorskip("ot")

from geolloyd import GeoLloyd  # noqa: E402
from geolloyd.geometries import unbalanced_sinkhorn  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402

T = 10
C = grid_cost_matrix((T,), metric="euclidean", normalize=False)
CPU = dict(device="cpu", dtype="float64")


def _kl(p, q):
    p = np.maximum(p, 1e-300)
    return float((p * np.log(p / q) - p + q).sum())


def _measures(rng, n, scale=1.0):
    X = rng.random((n, T)) ** 3 * scale
    X[rng.random((n, T)) < 0.3] = 0.0
    return X


@pytest.mark.parametrize("reg,reg_m", [(0.1, 1.0), (0.5, 0.3), (0.05, 3.0)])
def test_distance_matches_pot(reg, reg_m):
    rng = np.random.default_rng(0)
    X, Y = _measures(rng, 5, 2.0) + 1e-3, _measures(rng, 3) + 1e-3
    D = unbalanced_sinkhorn(C, reg, reg_m, num_iter=20000, stop_thr=1e-12, **CPU)["distance"](X, Y)
    for i in range(5):
        for j in range(3):
            P = ot.unbalanced.sinkhorn_unbalanced(X[i], Y[j], C, reg, reg_m, reg_type="entropy",
                                                  numItermax=200000, stopThr=1e-14)
            ref = (P * C).sum() + reg_m * (_kl(P.sum(1), X[i]) + _kl(P.sum(0), Y[j]))
            assert D[i, j] == pytest.approx(ref, rel=1e-5, abs=1e-8)


def test_small_reg_approaches_exact_uot():
    rng = np.random.default_rng(1)
    X, Y = _measures(rng, 4, 2.0) + 1e-3, _measures(rng, 3) + 1e-3
    D = unbalanced_sinkhorn(C, 0.01, 1.0, num_iter=50000, stop_thr=1e-10, **CPU)["distance"](X, Y)
    for i in range(4):
        for j in range(3):
            G = ot.unbalanced.lbfgsb_unbalanced(X[i], Y[j], C, reg=0, reg_m=1.0, reg_div="kl",
                                                regm_div="kl", numItermax=20000)
            ref = (G * C).sum() + _kl(G.sum(1), X[i]) + _kl(G.sum(0), Y[j])
            assert D[i, j] == pytest.approx(ref, rel=3e-2, abs=3e-2)


def test_large_reg_m_is_balanced_w1():
    rng = np.random.default_rng(2)
    X = _measures(rng, 4) + 1e-3
    X /= X.sum(1, keepdims=True)
    D = unbalanced_sinkhorn(C, 0.01, 1e4, num_iter=50000, stop_thr=1e-10, **CPU)["distance"](X, X[:2])
    ref = np.array([[ot.emd2(a, b, C) for b in X[:2]] for a in X])
    np.testing.assert_allclose(D, ref, atol=5e-2)


def test_empty_and_identical_measures():
    geo = unbalanced_sinkhorn(C, 0.05, 1.0, **CPU)
    Z = np.zeros((2, T))
    x = np.zeros(T); x[3] = 1.0
    D = geo["distance"](np.stack([Z[0], x]), np.stack([Z[0], x]))
    assert np.isfinite(D).all()
    assert D[0, 0] < 1e-9                                   # nothing vs nothing
    assert D[0, 1] == pytest.approx(1.0, abs=1e-4)          # create mass 1: reg_m * KL(0 | 1) = 1
    assert D[1, 1] < 0.1                                    # entropic bias only
    shifted = np.zeros(T); shifted[4] = 1.0
    far = np.zeros(T); far[8] = 1.0
    d = geo["distance"](x[None], np.stack([shifted, far]))[0]
    assert d[0] < d[1]                                      # one step is closer than five


def test_barycenter_matches_pot():
    rng = np.random.default_rng(3)
    A = _measures(rng, 7, 2.0) + 1e-3
    w = rng.random(7)
    geo = unbalanced_sinkhorn(C, 0.1, 1.0, num_iter=20000, stop_thr=1e-12, **CPU)
    for wt in (None, w):
        q = geo["mean"](A, weights=wt)
        ref = ot.unbalanced.barycenter_unbalanced(A.T, C, 0.1, 1.0, weights=None if wt is None else wt / wt.sum(),
                                                  method="sinkhorn", numItermax=20000, stopThr=1e-12)
        np.testing.assert_allclose(q, ref, rtol=1e-6, atol=1e-9)


def test_product_sums_slices_and_vectorised_barycenter():
    rng = np.random.default_rng(4)
    X = (_measures(rng, 18) + 1e-3).reshape(6, 3, T)
    geo = unbalanced_sinkhorn(C, 0.1, 1.0, num_iter=20000, stop_thr=1e-12, **CPU)
    D = geo["distance"](X, X[:2])
    np.testing.assert_allclose(D, sum(geo["distance"](X[:, s], X[:2, s]) for s in range(3)), rtol=1e-8)
    q = geo["mean"](X)
    for s in range(3):
        np.testing.assert_allclose(q[s], geo["mean"](X[:, s]), rtol=1e-8, atol=1e-12)


def test_fit_separates_timing_of_a_loss():
    rng = np.random.default_rng(5)
    n = 60
    t = np.arange(T)
    early = rng.integers(1, 3, n // 2)
    late = rng.integers(6, 8, n // 2)
    X = np.zeros((n, T))
    for i, b in enumerate(np.r_[early, late]):
        X[i, b] = 0.8
    X += 0.02 * rng.random((n, T))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    m = GeoLloyd(2, **unbalanced_sinkhorn(C, 0.05, 2.0, **CPU), random_state=0, max_iter=50,
                 backend="serial", batch_size=n).fit(X)
    assert adjusted_rand_score(y, m.labels_) == 1.0
