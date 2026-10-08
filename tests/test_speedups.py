"""reuse and bounds: same fit as brute force, fewer solves.

Every speedup is checked against ``reuse=False, bounds=None`` from the same initial
centers, for several (distance, mean) pairs, including two that are not built in.
"""
import numpy as np
import pytest
from sklearn.datasets import make_blobs

from geolloyd import GeoLloyd, geometries
from geolloyd.geometries.euclidean import ArithmeticMean, SquaredEuclidean

# --------------------------------------------------------------------------- extra pairs
# Module level, so the processes backend can import them.


class L1:
    """``Σ|x − c|``: a metric, so its square root is one too."""

    def __call__(self, X, centers):
        return np.abs(X[:, None, :] - centers[None, :, :]).sum(axis=-1)


class Median:
    def __call__(self, X, weights=None, init=None):
        return np.median(X, axis=0)


class SquaredAngle:
    """Squared angle between directions; its square root (the angle) is a metric."""

    def __call__(self, X, centers):
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        Cn = centers / np.linalg.norm(centers, axis=1, keepdims=True)
        return np.arccos(np.clip(Xn @ Cn.T, -1.0, 1.0)) ** 2


class NormalizedMean:
    def __call__(self, X, weights=None, init=None):
        m = X.mean(axis=0)
        return m / np.linalg.norm(m)


class FourthPower:
    """``‖x − c‖⁴``: its square root is the squared distance, which is not a metric."""

    def __call__(self, X, centers):
        return SquaredEuclidean()(X, centers) ** 2


def _vectors(n=300, k=4, dim=5, seed=0):
    X, _ = make_blobs(n_samples=n, n_features=dim, centers=k, cluster_std=2.5,
                      random_state=seed)
    return X


def _problem(name):
    """``(X, geometry kwargs, is_sqrt_metric)``."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import data

    if name == "euclidean":
        return _vectors(), geometries.euclidean(), True
    if name == "l1_median":
        return _vectors(), {"distance": L1(), "mean": Median(), "inertia_rtol": None}, True
    if name == "angle":
        X = _vectors() + 3.0
        return X, {"distance": SquaredAngle(), "mean": NormalizedMean(),
                   "inertia_rtol": None}, True
    if name == "spd_affine_invariant":
        return data.spd(120, d=4, k=4)[0], geometries.spd_affine_invariant(), True
    if name == "spd_log_euclidean":
        return data.spd(120, d=4, k=4)[0], geometries.spd_log_euclidean(), True
    if name == "subspace_chordal":
        return data.subspaces(150, d=10, p=2, k=4)[0], geometries.subspace_chordal(), True
    if name == "sinkhorn":
        pytest.importorskip("ot")
        from geolloyd.geometries.cost import grid_cost_matrix

        X = data.histograms(60, grid=(12,), k=4)[0]
        return X, geometries.sinkhorn(cost=grid_cost_matrix((12,))), False
    raise ValueError(name)


PAIRS = ["euclidean", "l1_median", "angle", "spd_affine_invariant", "spd_log_euclidean",
         "subspace_chordal", "sinkhorn"]
MODES = {"reuse": {"reuse": True, "bounds": None}, "bounds": {"reuse": True, "bounds": "sqrt-metric"},
         "bounds_only": {"reuse": False, "bounds": "sqrt-metric"}}


def _fit(X, geometry, k=4, **kw):
    kw = {"init": "k-means++", "random_state": 0, "max_iter": 30, "backend": "serial",
          **geometry, **kw}
    return GeoLloyd(k, **kw).fit(X)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("name", PAIRS)
def test_speedups_reproduce_brute_force(name, mode):
    X, geometry, metric = _problem(name)
    if mode != "reuse" and not metric:
        pytest.skip("sqrt(distance) is not a metric for this pair")
    ref = _fit(X, geometry, reuse=False, bounds=None)
    fast = _fit(X, geometry, **MODES[mode])
    # The Karcher mean warm-starts from the previous center, so skipping its refit is
    # exact only to the mean's own tolerance.
    rtol = 1e-6 if name == "spd_affine_invariant" else 1e-9
    assert np.array_equal(fast.labels_, ref.labels_)
    np.testing.assert_allclose(fast.cluster_centers_, ref.cluster_centers_, rtol=rtol,
                               atol=1e-12)
    assert (fast.n_iter_, fast.converged_) == (ref.n_iter_, ref.converged_)
    np.testing.assert_allclose(fast.inertia_history_, ref.inertia_history_, rtol=1e-9)
    np.testing.assert_allclose(fast.inertia_, ref.inertia_, rtol=1e-9)
    assert fast.n_mean_solves_ <= ref.n_mean_solves_
    if mode != "bounds_only":
        assert fast.n_distance_solves_ < ref.n_distance_solves_


@pytest.mark.parametrize("mode", [{"reuse": False}, *MODES.values()])
@pytest.mark.parametrize("max_iter", [1, 2, 50])
def test_returned_centers_and_labels_are_consistent(mode, max_iter):
    """On every exit path, labels_ is the argmin against the returned centers, and once
    the fit has converged the centers are the means of those labels."""
    X = _vectors()
    model = _fit(X, geometries.euclidean(), max_iter=max_iter, **mode)
    assert np.array_equal(model.labels_, model.predict(X))
    np.testing.assert_allclose(model.inertia_, model.transform(X).min(axis=1).sum(),
                               rtol=1e-9)
    if model.converged_:
        for j in range(4):
            np.testing.assert_allclose(model.cluster_centers_[j],
                                       X[model.labels_ == j].mean(axis=0), rtol=1e-12)


def test_reuse_skips_the_settled_passes():
    """Once labels stop changing, the patience passes and the final relabel are free."""
    X = _vectors()
    ref = _fit(X, geometries.euclidean(), reuse=False, center_patience=3)
    fast = _fit(X, geometries.euclidean(), center_patience=3)
    n, k = X.shape[0], 4
    # Brute force pays n*k per pass, plus k-means++'s n*(k-1). Reuse pays nothing for the
    # first pass beyond k-means++'s last column, nor for the quiet passes.
    assert ref.n_distance_solves_ == n * (k - 1) + n * k * (ref.n_iter_ + 1)
    quiet = sum(1 for s in fast.center_shift_history_ if s == 0.0)
    assert quiet >= 2
    assert fast.n_distance_solves_ <= ref.n_distance_solves_ - n * k * quiet
    assert fast.n_mean_solves_ <= ref.n_mean_solves_ - k * quiet


def test_reuse_with_reseeds_matches_brute_force():
    X, _ = make_blobs(n_samples=240, centers=3, cluster_std=0.6, random_state=0)
    init = np.stack([X[0], X[1], X.max(axis=0) + 100.0])
    for mode in MODES.values():
        ref = _fit(X, geometries.euclidean(), k=3, init=init, reuse=False)
        fast = _fit(X, geometries.euclidean(), k=3, init=init, **mode)
        assert ref.n_reseeds_ >= 1 and fast.n_reseeds_ == ref.n_reseeds_
        assert np.array_equal(fast.labels_, ref.labels_)
        np.testing.assert_allclose(fast.cluster_centers_, ref.cluster_centers_, rtol=1e-12)


def test_subsampled_means_are_not_skipped():
    X = _vectors()
    kw = dict(mean_subsample=20, max_iter=5, center_patience=10)
    ref = _fit(X, geometries.euclidean(), reuse=False, **kw)
    fast = _fit(X, geometries.euclidean(), **kw)
    assert np.array_equal(fast.cluster_centers_, ref.cluster_centers_)
    assert fast.n_mean_solves_ == ref.n_mean_solves_


@pytest.mark.parametrize("mode", list(MODES.values()))
def test_backends_give_identical_results(mode):
    X = _vectors()
    kw = dict(**geometries.euclidean(), random_state=0, batch_size=16, n_init=2, **mode)
    fits = {
        "serial": GeoLloyd(4, backend="serial", **kw).fit(X),
        "threads": GeoLloyd(4, backend="threads", n_jobs=2, **kw).fit(X),
        "processes": GeoLloyd(4, backend="processes", n_jobs=2, **kw).fit(X),
    }
    ref = fits["serial"]
    for name, model in fits.items():
        assert np.array_equal(model.labels_, ref.labels_), name
        assert np.array_equal(model.cluster_centers_, ref.cluster_centers_), name
        assert (model.n_iter_, model.n_solves_) == (ref.n_iter_, ref.n_solves_), name


@pytest.mark.parametrize("name", ["sinkhorn", "fourth_power"])
def test_bounds_reject_a_non_metric(name):
    if name == "sinkhorn":
        X, geometry, _ = _problem("sinkhorn")
    else:
        X, geometry = _vectors(), {"distance": FourthPower(), "mean": ArithmeticMean()}
    with pytest.raises(ValueError, match="sqrt\\(distance\\) to be a metric"):
        GeoLloyd(4, **geometry, bounds="sqrt-metric").fit(X)


def test_rejects_bad_speedup_params():
    X = _vectors()
    for kw in ({"reuse": "yes"}, {"bounds": "elkan"}):
        with pytest.raises(ValueError):
            GeoLloyd(4, **geometries.euclidean(), **kw).fit(X)
