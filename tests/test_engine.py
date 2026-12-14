"""Engine tests, mostly with the Euclidean preset."""
import pickle
import warnings

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.utils.estimator_checks import parametrize_with_checks

import geolloyd
from geolloyd import ConvergenceWarning, GeoLloyd, geometries, pairwise
from geolloyd import _estimator
from geolloyd._estimator import _pick_reseed_rows
from geolloyd.geometries.euclidean import ArithmeticMean, SquaredEuclidean


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=240, centers=3, cluster_std=0.6, random_state=0)
    return X, y


def _far_init(X):
    """Two rows of X and one center far from every point, so it wins nothing at first."""
    return np.stack([X[0], X[1], X.max(axis=0) + 100.0])


# --------------------------------------------------------------------------- module-level
# callables for the tests below (the processes backend needs importable ones)

class MedianMean:
    """Coordinate-wise median: NOT the minimiser of the summed squared distance."""

    def __call__(self, X, weights=None, init=None):
        return np.median(X, axis=0)


class WarningMean(ArithmeticMean):
    """The arithmetic mean, reporting one unconverged solve per call."""

    def __call__(self, X, weights=None, init=None):
        warnings.warn("did not converge", ConvergenceWarning)
        return super().__call__(X, weights, init)


def _sq_dist(x, c):
    return float(((x - c) ** 2).sum())


# --------------------------------------------------------------------------- correctness

def test_matches_sklearn_kmeans_given_same_init(blobs):
    X, _ = blobs
    init = X[[0, 5, 9]]
    ref = KMeans(3, init=init, n_init=1, max_iter=300, tol=0, algorithm="lloyd").fit(X)
    ours = GeoLloyd(3, **geometries.euclidean(), init=init, max_iter=300, center_tol=1e-12,
                    center_patience=1).fit(X)
    assert np.array_equal(ours.labels_, ref.labels_)
    np.testing.assert_allclose(ours.cluster_centers_, ref.cluster_centers_, rtol=1e-10)
    np.testing.assert_allclose(ours.inertia_, ref.inertia_, rtol=1e-8)


def test_predict_on_training_data_matches_labels(blobs):
    X, _ = blobs
    model = GeoLloyd(3, **geometries.euclidean(), random_state=0).fit(X)
    assert np.array_equal(model.predict(X), model.labels_)
    assert model.transform(X).shape == (len(X), 3)
    np.testing.assert_allclose(model.transform(X).min(axis=1).sum(), model.inertia_)


def test_deterministic_under_random_state(blobs):
    X, _ = blobs
    kw = dict(**geometries.euclidean(), init="random", mean_subsample=20)
    a = GeoLloyd(3, random_state=7, **kw).fit(X)
    b = GeoLloyd(3, random_state=7, **kw).fit(X)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.cluster_centers_, b.cluster_centers_)
    # A Generator is reduced to one int seed per fit.
    c = GeoLloyd(3, random_state=np.random.default_rng(0), **kw).fit(X)
    assert c.cluster_centers_.shape == (3, 2)


def test_backends_give_identical_results(blobs):
    X, _ = blobs
    kw = dict(**geometries.euclidean(), random_state=0, mean_subsample=25, batch_size=8,
              n_init=2)
    fits = {
        "serial": GeoLloyd(3, backend="serial", **kw).fit(X),
        "threads": GeoLloyd(3, backend="threads", n_jobs=2, **kw).fit(X),
        "processes": GeoLloyd(3, backend="processes", n_jobs=2, **kw).fit(X),
    }
    ref = fits["serial"]
    for name, model in fits.items():
        assert np.array_equal(model.labels_, ref.labels_), name
        assert np.array_equal(model.cluster_centers_, ref.cluster_centers_), name
        assert model.inertia_history_ == ref.inertia_history_, name
        assert (model.n_iter_, model.n_solves_) == (ref.n_iter_, ref.n_solves_), name


def test_one_executor_per_fit(blobs, monkeypatch):
    X, _ = blobs
    opened = []
    real = _estimator.Executor

    class Counting(real):
        def __enter__(self):
            opened.append(1)
            return super().__enter__()

    monkeypatch.setattr(_estimator, "Executor", Counting)
    GeoLloyd(3, **geometries.euclidean(), n_init=3, random_state=0).fit(X)
    assert len(opened) == 1


def test_mean_subsample_is_reproducible_and_used(blobs):
    X, _ = blobs
    kw = dict(**geometries.euclidean(), init=X[[0, 5, 9]], max_iter=3, center_patience=10)
    a = GeoLloyd(3, mean_subsample=5, random_state=3, **kw).fit(X)
    b = GeoLloyd(3, mean_subsample=5, random_state=3, **kw).fit(X)
    full = GeoLloyd(3, random_state=3, **kw).fit(X)
    assert np.array_equal(a.cluster_centers_, b.cluster_centers_)
    assert not np.array_equal(a.cluster_centers_, full.cluster_centers_)


def test_n_init_keeps_the_lowest_inertia(blobs):
    X, _ = blobs
    one = GeoLloyd(3, **geometries.euclidean(), init="random", random_state=1).fit(X)
    many = GeoLloyd(3, **geometries.euclidean(), init="random", n_init=6, random_state=1).fit(X)
    assert many.inertia_ <= one.inertia_


@pytest.mark.parametrize("init", ["k-means++", "random", "callable"])
def test_init_options(blobs, init):
    X, _ = blobs
    seen = {}
    if init == "callable":
        def init(X, k, rng):
            seen["rng"] = rng
            return X[rng.choice(len(X), k, replace=False)]
    model = GeoLloyd(3, **geometries.euclidean(), init=init, random_state=0).fit(X)
    assert model.cluster_centers_.shape == (3, 2)
    if seen:
        assert isinstance(seen["rng"], np.random.Generator)


def test_pairwise_matches_the_vectorised_distance(blobs):
    X, _ = blobs
    d = pairwise(_sq_dist)
    np.testing.assert_allclose(d(X[:10], X[:3]), SquaredEuclidean()(X[:10], X[:3]), atol=1e-9)
    pickle.loads(pickle.dumps(d))
    model = GeoLloyd(3, d, ArithmeticMean(), random_state=0, n_jobs=2).fit(X)
    assert len(np.unique(model.labels_)) == 3


def test_nd_points():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(m, 0.1, size=(30, 2, 3)) for m in (0.0, 5.0)])
    model = GeoLloyd(2, **geometries.euclidean(), random_state=0).fit(X)
    assert model.cluster_centers_.shape == (2, 2, 3)
    assert np.array_equal(model.predict(X), model.labels_)
    with pytest.raises(ValueError, match="shape"):
        model.predict(X[:, :, :2])


# --------------------------------------------------------------------------- empty clusters

def test_reseeds_empty_cluster(blobs):
    X, _ = blobs
    model = GeoLloyd(3, **geometries.euclidean(), init=_far_init(X), random_state=0).fit(X)
    assert model.n_reseeds_ >= 1
    assert len(np.unique(model.labels_)) == 3


def test_empty_cluster_center_is_frozen_without_reseeding(blobs):
    X, _ = blobs
    init = _far_init(X)
    with pytest.warns(UserWarning, match="hold no samples"):
        model = GeoLloyd(3, **geometries.euclidean(), init=init, max_iter=3,
                         reseed_empty=False, reuse=False, random_state=0).fit(X)
    assert model.n_reseeds_ == 0
    assert np.array_equal(model.cluster_centers_[2], init[2])
    # An empty cluster short-circuits before mean(), so it is not a solve.
    assert model.n_mean_solves_ == 2 * model.n_iter_
    assert model.empty_clusters_ == [2]


def test_exhausted_reseed_budget_retires_the_cluster(blobs):
    X, _ = blobs
    with pytest.warns(UserWarning, match="retired"):
        model = GeoLloyd(3, **geometries.euclidean(), init=_far_init(X),
                         reseed_max_attempts=0, random_state=0).fit(X)
    assert model.n_reseeds_ == 0 and model.n_retired_clusters_ == 1
    assert model.converged_
    assert np.array_equal(model.cluster_sizes_, np.bincount(model.labels_, minlength=3))


def test_reseed_candidates_are_distinct():
    rng = np.random.default_rng(0)
    X = rng.random((15, 4))
    X = np.vstack([X, X[0], X[0]])  # rows 15 and 16 are bitwise equal
    candidates = np.array([15, 16, 1, 2])
    fresh = np.array([0.9, 0.89, 0.5, 0.4])  # the duplicate pair ranks worst

    assert _pick_reseed_rows(fresh, candidates, set(), 2, 1e-3, X) == [15, 1]
    # A row already used as a seed is never offered again.
    assert _pick_reseed_rows(fresh, candidates, {15, 16}, 2, 1e-3, X) == [1, 2]
    # Exhausted pool: return fewer rather than duplicating.
    assert _pick_reseed_rows(np.array([0.9, 0.89]), np.array([15, 16]), set(), 2, 1e-3, X) == [15]


# --------------------------------------------------------------------------- convergence

def test_iteration_cap_is_not_convergence(blobs):
    X, _ = blobs
    capped = GeoLloyd(3, **geometries.euclidean(), init="random", max_iter=1,
                      random_state=0).fit(X)
    assert capped.n_iter_ == 1 and capped.converged_ is False
    assert capped.center_shift_history_ == []
    assert len(capped.inertia_history_) == 1

    settled = GeoLloyd(3, **geometries.euclidean(), max_iter=50, random_state=0).fit(X)
    assert settled.converged_ is True and settled.n_iter_ < 50
    assert len(settled.center_shift_history_) == settled.n_iter_ - 1


def test_convergence_warnings_are_aggregated(blobs):
    X, _ = blobs
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GeoLloyd(3, SquaredEuclidean(), WarningMean(), random_state=0).fit(X)
    conv = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert len(conv) == 1, [str(w.message) for w in caught]
    assert model.n_unconverged_ == model.n_mean_solves_ > 0
    assert f"{model.n_unconverged_:,} of {model.n_solves_:,}" in str(conv[0].message)


def test_inertia_warning_flags_an_inconsistent_pair():
    # Skewed data, one cluster, started at the arithmetic mean: the median update must
    # raise the summed squared distance.
    X = np.random.default_rng(0).exponential(size=(200, 1))
    with pytest.warns(UserWarning, match="inertia rose"):
        GeoLloyd(1, SquaredEuclidean(), MedianMean(), init=X.mean(axis=0, keepdims=True),
                 max_iter=5).fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GeoLloyd(1, SquaredEuclidean(), MedianMean(), init=X.mean(axis=0, keepdims=True),
                 max_iter=5, inertia_rtol=None).fit(X)
        GeoLloyd(1, **geometries.euclidean(), init=X.mean(axis=0, keepdims=True),
                 max_iter=5).fit(X)


# --------------------------------------------------------------------------- validation

def test_lambda_with_processes_backend_raises(blobs):
    X, _ = blobs
    model = GeoLloyd(3, lambda X, C: SquaredEuclidean()(X, C), ArithmeticMean(),
                     n_jobs=2, backend="processes")
    with pytest.raises(TypeError, match="backend='threads'"):
        model.fit(X)
    # The same lambda is fine with threads.
    GeoLloyd(3, lambda X, C: SquaredEuclidean()(X, C), ArithmeticMean(), n_jobs=2,
             backend="threads", random_state=0).fit(X)


def test_validate_is_called_on_fit_predict_transform(blobs):
    X, _ = blobs
    calls = []
    model = GeoLloyd(3, **{**geometries.euclidean(), "validate": calls.append},
                     random_state=0, backend="serial").fit(X)
    model.predict(X)
    model.transform(X)
    assert len(calls) == 3


def test_rejects_bad_center_shape(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="initial centers must have shape"):
        GeoLloyd(3, **geometries.euclidean(), init=X[:2]).fit(X)
    with pytest.raises(ValueError, match="initial centers must have shape"):
        GeoLloyd(3, **geometries.euclidean(), init=np.zeros((3, 5))).fit(X)


def test_rejects_nonfinite_input(blobs):
    X, _ = blobs
    for bad in (np.nan, np.inf):
        corrupt = X.copy()
        corrupt[3, 1] = bad
        with pytest.raises(ValueError, match=f"NaN or infinity in 1 of {len(X)} rows"):
            GeoLloyd(3, **geometries.euclidean()).fit(corrupt)


def test_rejects_bad_params(blobs):
    X, _ = blobs
    for kw in ({"mean_subsample": 0}, {"n_init": 0}, {"backend": "gpu", "n_jobs": 2},
               {"n_jobs": 0}, {"init": "kmeans"}, {"center_tol": -1.0}):
        with pytest.raises(ValueError):
            GeoLloyd(3, **geometries.euclidean(), **kw).fit(X)
    with pytest.raises(ValueError, match="n_clusters"):
        GeoLloyd(500, **geometries.euclidean()).fit(X)


# --------------------------------------------------------------------------- scikit-learn

# Fixed seed: the checks compare repeated fits.
@parametrize_with_checks([GeoLloyd(3, **geometries.euclidean(), random_state=0)])
def test_sklearn_compatible(estimator, check):
    check(estimator)


def test_public_api():
    assert set(geolloyd.__all__) >= {"GeoLloyd", "ConvergenceWarning", "geometries", "pairwise"}


def _duplicate_start(scale):
    """Six centers at one point: five clusters are empty after the first pass."""
    X = np.random.default_rng(0).normal(size=(200, 2)) * scale
    return X, np.repeat(X[:1], 6, axis=0)


def test_auto_reseed_separation_is_scale_free():
    fits = []
    for scale in (1.0, 2.0**-14):  # a power of two: rescaling is exact
        X, init = _duplicate_start(scale)
        # center_tol is in loss units (squared distance), so it scales too.
        fits.append(GeoLloyd(6, **geometries.euclidean(), init=init,
                             center_tol=1e-3 * scale**2, reseed_min_separation="auto",
                             random_state=0).fit(X))
    np.testing.assert_array_equal(fits[0].labels_, fits[1].labels_)
    assert fits[0].n_reseeds_ == fits[1].n_reseeds_ == 5
    assert fits[1].n_retired_clusters_ == 0


def test_default_reseed_separation_is_unchanged():
    # The absolute 1e-3 default stays (491a085 compatibility): on small-scale data it
    # restarts one empty cluster per pass and retires the rest.
    X, init = _duplicate_start(2.0**-14)
    model = GeoLloyd(6, **geometries.euclidean(), init=init, random_state=0).fit(X)
    assert model.n_reseeds_ == 1 and model.n_retired_clusters_ == 4


@pytest.mark.parametrize("bad", ["Auto", "none", -1.0])
def test_reseed_min_separation_is_validated(bad):
    X, _ = _duplicate_start(1.0)
    with pytest.raises(ValueError, match="reseed_min_separation"):
        GeoLloyd(2, **geometries.euclidean(), reseed_min_separation=bad).fit(X)
