"""Point-cloud Sinkhorn geometry: the distance against POT and the exact assignment, the
large-time-scale limit, products, the barycenter, the exact center shift, and a fit."""
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

torch = pytest.importorskip("torch")

from geolloyd import GeoLloyd  # noqa: E402
from geolloyd.geometries import point_cloud_sinkhorn  # noqa: E402
from geolloyd.geometries.point_cloud_sinkhorn import ExactW2Shift  # noqa: E402

F64 = dict(device="cpu", dtype="float64")


def _exact_w2(x, y):
    C = ((x[:, None] - y[None]) ** 2).sum(-1)
    r, c = linear_sum_assignment(C)
    return C[r, c].mean()


def test_matches_pot_transport_cost():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(6, 7, 3)), rng.normal(size=(4, 7, 3))
    reg = 1.0
    D = point_cloud_sinkhorn(reg=reg, stop_thr=1e-12, num_iter=20000, **F64)["distance"](X, Y)
    u = np.full(7, 1 / 7)
    for i in range(6):
        for j in range(4):
            C = ((X[i][:, None] - Y[j][None]) ** 2).sum(-1)
            P = ot.sinkhorn(u, u, C, reg, method="sinkhorn_log", stopThr=1e-13, numItermax=50000)
            assert D[i, j] == pytest.approx((P * C).sum(), rel=1e-6)


def test_small_reg_approaches_exact_w2():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(5, 9, 2)), rng.normal(size=(3, 9, 2))
    D = point_cloud_sinkhorn(reg=1e-3, num_iter=20000, stop_thr=1e-9, **F64)["distance"](X, Y)
    ref = np.array([[_exact_w2(x, y) for y in Y] for x in X])
    np.testing.assert_allclose(D, ref, atol=5e-3)


def test_large_time_scale_is_euclidean():
    rng = np.random.default_rng(2)
    T, d = 10, 3
    vals = rng.normal(size=(8, T, d))
    t = np.broadcast_to(1e3 * np.arange(T)[None, :, None], (8, T, 1))
    X = np.concatenate([t, vals], -1)
    D = point_cloud_sinkhorn(reg=0.01, num_iter=1000, stop_thr=1e-9, **F64)["distance"](X, X[:3])
    ref = ((vals[:, None] - vals[None, :3]) ** 2).sum((2, 3)) / T
    np.testing.assert_allclose(D, ref, rtol=1e-6, atol=1e-6)


def test_time_shift_is_cheap_for_spikes():
    T = 10
    t = np.arange(T, dtype=float)
    spike = lambda t0: np.stack([t, np.where(t == t0, 5.0, 0.0)], -1)        # noqa: E731
    X = np.stack([spike(3), spike(4), spike(7)])
    D = point_cloud_sinkhorn(reg=0.01, **F64)["distance"](X[:1], X)[0]
    assert D[1] < 0.2 * D[2]                                 # one step away << four steps
    assert D[1] < 25.0 * 2 / T                               # cheaper than Euclidean


def test_product_sums_clouds():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 3, 6, 2))
    geo = point_cloud_sinkhorn(reg=1.0, num_iter=20000, stop_thr=1e-10, **F64)
    D = geo["distance"](X, X[:2])
    per = sum(geo["distance"](X[:, s], X[:2, s]) for s in range(3))
    np.testing.assert_allclose(D, per, rtol=1e-6)  # batch-wide stopping: same tolerance, other step


def test_barycenter_of_copies_and_shift():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(9, 2)) * 3
    perm = np.stack([x[rng.permutation(9)] for _ in range(5)])  # the same cloud, reordered
    geo = point_cloud_sinkhorn(reg=1e-3, num_iter=5000, stop_thr=1e-9, bary_tol=1e-8, **F64)
    b = geo["mean"](perm, init=x + 0.05)
    assert _exact_w2(b, x) < 1e-4
    shift = ExactW2Shift()(np.stack([x, x]), np.stack([x[::-1], x + 1.0]))
    np.testing.assert_allclose(shift, [0.0, 2.0], atol=1e-12)


def test_fit_recovers_time_patterns():
    rng = np.random.default_rng(5)
    T, n = 10, 60
    t = np.arange(T, dtype=float)
    # group 0: a level change up at a random time; group 1: down
    def series(up):
        b = rng.integers(2, 7)
        v = np.where(t >= b, 1.0, 0.0) * 4.0
        return np.stack([t, (v if up else 4.0 - v) + rng.normal(scale=0.3, size=T)], -1)
    X = np.stack([series(i < n // 2) for i in range(n)])
    y = (np.arange(n) >= n // 2).astype(int)
    m = GeoLloyd(2, **point_cloud_sinkhorn(reg=0.05, **F64), random_state=0, max_iter=50,
                 backend="serial", batch_size=n).fit(X)
    assert adjusted_rand_score(y, m.labels_) == 1.0


def test_eps_scaling_keeps_the_fixed_point():
    rng = np.random.default_rng(6)
    X, Y = rng.normal(size=(4, 9, 5)), rng.normal(size=(3, 9, 5))
    kw = dict(reg=2.0, num_iter=50000, stop_thr=1e-11, **F64)
    a = point_cloud_sinkhorn(eps_scaling=None, **kw)["distance"](X, Y)
    b = point_cloud_sinkhorn(**kw)["distance"](X, Y)
    np.testing.assert_allclose(a, b, rtol=1e-8)


def test_barycenter_follows_a_translation():
    # The plans meet the row marginal only to stop_thr; the projection must divide by
    # each row's mass, or support points are scaled about the origin.
    rng = np.random.default_rng(1)
    clouds = rng.normal(size=(4, 50, 2))
    shift = np.array([1000.0, 0.0])
    mean = point_cloud_sinkhorn(**F64)["mean"]
    moved = mean(clouds + shift) - shift
    np.testing.assert_allclose(moved, mean(clouds), atol=1e-6)
