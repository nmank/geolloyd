"""Exact 1-D W1 geometry: the closed forms against POT's exact solvers, the barycenter's
edge cases, the preset's argument checks, and a fit.

Only the POT cross-checks need POT, so the rest runs in the core (POT-free) CI job.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from geolloyd import GeoLloyd, geometries
from geolloyd.geometries.cost import grid_cost_matrix

FIXTURE = Path(__file__).parent / "fixtures" / "sinkhorn_reference.npz"
IRREGULAR = np.array([0.0, 0.3, 1.1, 1.2, 2.0, 3.7, 4.0, 6.5])


def _histograms(rng, n, bins=8):
    H = rng.random((n, bins)) + 0.05
    return H / H.sum(axis=1, keepdims=True)


def _bumps(rng, locs=(4.0, 15.0, 26.0), per=40, bins=30):
    """Gaussian bumps with jittered location and width, one location per cluster."""
    y = np.repeat(np.arange(len(locs)), per)
    loc = np.asarray(locs)[y] + rng.uniform(-1.0, 1.0, size=len(y))
    width = 1.5 * rng.uniform(0.7, 1.3, size=len(y))
    X = np.exp(-0.5 * ((np.arange(bins)[None] - loc[:, None]) / width[:, None]) ** 2) + 1e-4
    return X / X.sum(axis=1, keepdims=True), y


def _objective(geo, X, b, w):
    return float(w @ geo["distance"](X, b[None])[:, 0])


# --------------------------------------------------------------------------- against POT

@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("spacing", [None, 2.5, IRREGULAR], ids=["unit", "width", "coords"])
def test_distance_is_exact_ot(spacing, normalize):
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(0)
    X, Y = _histograms(rng, 5), _histograms(rng, 4)
    geo = geometries.wasserstein1(8, spacing=spacing, normalize=normalize)
    C = grid_cost_matrix((8,), metric="euclidean", normalize=normalize, spacing=[spacing])
    ref = np.array([[ot.emd2(x, y, C) for y in Y] for x in X])
    np.testing.assert_allclose(geo["distance"](X, Y), ref, rtol=1e-12, atol=1e-14)


def test_distance_is_exact_ot_under_the_reference_cost():
    ot = pytest.importorskip("ot")
    with np.load(FIXTURE) as f:
        X, C = f["X"], f["C"]
    X = X / X.sum(axis=1, keepdims=True)
    geo = geometries.wasserstein1(X.shape[1])
    ref = np.array([[ot.emd2(x, y, C) for y in X[20:25]] for x in X[:20]])
    np.testing.assert_allclose(geo["distance"](X[:20], X[20:25]), ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("n_members, weighted", [(7, False), (6, False), (6, True)],
                         ids=["odd", "even", "weighted"])
def test_barycenter_attains_the_exact_lp_minimum(n_members, weighted):
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(n_members + 10 * weighted)
    X = _histograms(rng, n_members)
    weights = rng.random(n_members) + 0.1 if weighted else None
    w = np.full(n_members, 1.0 / n_members) if weights is None else weights / weights.sum()
    geo = geometries.wasserstein1(8)
    ours = _objective(geo, X, geo["mean"](X, weights=weights), w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy/POT deprecations, not results
        lp = ot.lp.barycenter(X.T, grid_cost_matrix((8,), metric="euclidean"), w)
    best = _objective(geo, X, lp, w)
    assert ours <= best + 1e-12
    np.testing.assert_allclose(ours, best, rtol=1e-9)


# --------------------------------------------------------------------------- barycenter

def test_barycenter_is_a_histogram_and_takes_zero_bins():
    rng = np.random.default_rng(1)
    X = _histograms(rng, 9)
    X[:, [0, 3]] = 0.0
    for weights in (None, rng.random(9)):
        b = geometries.wasserstein1(8)["mean"](X, weights=weights)
        assert b.shape == (8,) and (b >= 0).all()
        np.testing.assert_allclose(b.sum(), 1.0, atol=1e-12)


def test_even_split_takes_the_midpoint():
    X = np.zeros((2, 8))
    X[0, 0] = X[1, 7] = 1.0
    b = geometries.wasserstein1(8)["mean"](X)
    np.testing.assert_array_equal(b, [0.5, 0, 0, 0, 0, 0, 0, 0.5])


def test_unit_weights_give_np_median_exactly():
    mean = geometries.wasserstein1(8)["mean"]
    rng = np.random.default_rng(2)
    for n in (5, 6):
        X = _histograms(rng, n)
        np.testing.assert_array_equal(mean(X, weights=np.full(n, 3.0)), mean(X))


def test_zero_weight_drops_its_member():
    mean = geometries.wasserstein1(8)["mean"]
    X = _histograms(np.random.default_rng(3), 4)
    np.testing.assert_allclose(mean(X, weights=[1.0, 1.0, 1.0, 0.0]), mean(X[:3]),
                               rtol=0, atol=1e-15)


def test_barycenter_rejects_bad_weights():
    mean = geometries.wasserstein1(8)["mean"]
    X = _histograms(np.random.default_rng(4), 4)
    with pytest.raises(ValueError, match=r"weights must have shape \(4,\)"):
        mean(X, weights=np.ones(3))
    with pytest.raises(ValueError, match="nonnegative"):
        mean(X, weights=[1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="positive sum"):
        mean(X, weights=np.zeros(4))


# --------------------------------------------------------------------------- distance

def test_distance_ignores_row_mass():
    distance = geometries.wasserstein1(8)["distance"]
    rng = np.random.default_rng(5)
    X, Y = _histograms(rng, 4), _histograms(rng, 3)
    np.testing.assert_allclose(distance(7.0 * X, 0.25 * Y), distance(X, Y), rtol=1e-14)


def test_normalized_distance_is_the_unit_spacing_one_rescaled():
    rng = np.random.default_rng(6)
    X, Y = _histograms(rng, 4), _histograms(rng, 3)
    raw = geometries.wasserstein1(8, normalize=False)["distance"](X, Y)
    norm = geometries.wasserstein1(8)["distance"](X, Y)
    np.testing.assert_allclose(norm, raw / 7.0, rtol=1e-14)


# --------------------------------------------------------------------------- preset

def test_preset_rejects_bad_arguments():
    with pytest.raises(ValueError, match="at least 2"):
        geometries.wasserstein1(1)
    for spacing in (-1.0, 0.0, [0, 1, 1, 2], [0, 2, 1, 3], [0, 1, np.nan, 3]):
        with pytest.raises(ValueError, match="strictly increasing"):
            geometries.wasserstein1(4, spacing=spacing)
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        geometries.wasserstein1(4, spacing=[0.0, 1.0, 2.0])


def test_center_tol_follows_the_smallest_gap():
    assert geometries.wasserstein1(20)["center_tol"] == pytest.approx(1e-3 / 19 / np.sqrt(2))
    tol = geometries.wasserstein1(8, spacing=IRREGULAR)["center_tol"]
    assert tol == pytest.approx(1e-3 * 0.1 / 6.5 / np.sqrt(2))


def test_validate_takes_zero_bins_and_rejects_bad_rows():
    validate = geometries.wasserstein1(4)["validate"]
    validate(np.array([[0.0, 0.5, 0.5, 0.0]]))
    with pytest.raises(ValueError, match="nonnegative"):
        validate(np.array([[0.5, -0.1, 0.3, 0.3]]))
    with pytest.raises(ValueError, match="3 bins"):
        validate(np.ones((2, 3)) / 3)


# --------------------------------------------------------------------------- fit

def test_fit_recovers_bumps_and_inertia_never_rises():
    X, y = _bumps(np.random.default_rng(7))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no inertia-rise or convergence warning
        model = GeoLloyd(3, **geometries.wasserstein1(30), random_state=0).fit(X)
        elkan = GeoLloyd(3, **geometries.wasserstein1(30), bounds="sqrt-metric",
                         random_state=0).fit(X)
    assert model.converged_
    assert adjusted_rand_score(y, model.labels_) == 1.0
    rises = np.diff(model.inertia_history_)
    assert (rises <= 1e-12 * model.inertia_history_[0]).all(), model.inertia_history_
    np.testing.assert_array_equal(elkan.labels_, model.labels_)
    np.testing.assert_allclose(elkan.cluster_centers_, model.cluster_centers_, atol=1e-15)


def test_validate_still_takes_unnormalised_rows():
    # wasserstein1 divides each row by its mass itself.
    geometries.wasserstein1(4)["validate"](np.array([[0.0, 2.0, 3.0, 0.0]]))
