"""Sphere geometries: sphere_chordal (spherical k-means) and sphere_geodesic (Karcher)."""
import pickle
import warnings

import numpy as np
import pytest
import scipy
from sklearn.metrics import adjusted_rand_score

from geolloyd import ConvergenceWarning, GeoLloyd, geometries
from geolloyd.geometries.sphere import SphereKarcherMean

PRESETS = ["sphere_chordal", "sphere_geodesic"]


def _unit(A):
    A = np.asarray(A, dtype=float)
    return A / np.linalg.norm(A, axis=-1, keepdims=True)


def _cluster(rng, n, d=3, center=None, spread=0.3):
    """Unit vectors scattered around ``center`` (default: the last basis vector)."""
    if center is None:
        center = np.eye(d)[-1]
    return _unit(center + spread * rng.normal(size=(n, d)))


def _geodesic_loss(X, c, w=None):
    theta = np.arccos(np.clip(X @ c, -1.0, 1.0))
    return float(np.sum((np.ones(len(X)) if w is None else w) * theta**2))


def _chordal_loss(X, c, w=None):
    return float(np.sum((np.ones(len(X)) if w is None else w) * ((X - c) ** 2).sum(1)))


LOSS = {"sphere_chordal": _chordal_loss, "sphere_geodesic": _geodesic_loss}


def _vmf_or_skip():
    try:
        from scipy.stats import vonmises_fisher
    except ImportError:
        pytest.skip(f"scipy.stats.vonmises_fisher needs scipy >= 1.11 (have {scipy.__version__})")
    return vonmises_fisher


def _spread_directions(rng, k, d, min_angle_deg):
    """k unit vectors at least ``min_angle_deg`` apart, by rejection."""
    out = []
    while len(out) < k:
        v = _unit(rng.normal(size=d))
        if all(np.degrees(np.arccos(np.clip(v @ u, -1, 1))) >= min_angle_deg for u in out):
            out.append(v)
    return np.asarray(out)


# --------------------------------------------------------------------------- distances

@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("d", [3, 50])
def test_distance_shape_zero_and_symmetry(name, d):
    D = getattr(geometries, name)()["distance"]
    X = _unit(np.random.default_rng(d).normal(size=(7, d)))
    M = D(X, X)
    assert M.shape == (7, 7)
    assert (M >= 0).all()
    np.testing.assert_allclose(np.diag(M), 0.0, atol=1e-15)
    np.testing.assert_allclose(M, M.T, rtol=1e-12, atol=1e-15)
    assert D(X[:3], X).shape == (3, 7)


@pytest.mark.parametrize("d", [3, 50])
def test_distances_match_brute_force(d):
    rng = np.random.default_rng(d)
    X, C = _unit(rng.normal(size=(9, d))), _unit(rng.normal(size=(4, d)))
    chordal = np.array([[((x - c) ** 2).sum() for c in C] for x in X])
    geodesic = np.array([[np.arccos(np.clip(x @ c, -1, 1)) ** 2 for c in C] for x in X])
    np.testing.assert_allclose(geometries.sphere_chordal()["distance"](X, C), chordal,
                               rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(geometries.sphere_geodesic()["distance"](X, C), geodesic,
                               rtol=1e-9, atol=1e-14)


def test_geodesic_distance_is_accurate_at_small_and_large_angles():
    D = geometries.sphere_geodesic()["distance"]
    pole = np.array([[0.0, 0.0, 1.0]])
    for theta in (1e-9, 1e-5, 0.5, np.pi - 1e-5):
        x = np.array([[np.sin(theta), 0.0, np.cos(theta)]])
        np.testing.assert_allclose(D(x, pole)[0, 0], theta**2, rtol=1e-6)


def test_chordal_and_geodesic_agree_for_close_points():
    rng = np.random.default_rng(0)
    X = _cluster(rng, 20, spread=0.01)
    c = _unit(np.array([0.0, 0.0, 1.0]))[None]
    a = geometries.sphere_chordal()["distance"](X, c)
    b = geometries.sphere_geodesic()["distance"](X, c)
    np.testing.assert_allclose(a, b, rtol=1e-3)


# --------------------------------------------------------------------------- means

@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("weighted", [False, True])
def test_mean_beats_random_and_perturbed_candidates(name, weighted):
    geo = getattr(geometries, name)()
    loss = LOSS[name]
    rng = np.random.default_rng(1)
    for d in (3, 10):
        X = _cluster(rng, 30, d=d, spread=0.4)
        w = rng.uniform(0.2, 2.0, size=len(X)) if weighted else None
        m = geo["mean"](X, weights=w)
        assert np.isclose(np.linalg.norm(m), 1.0, atol=1e-12)
        base = loss(X, m, w)
        for c in _unit(rng.normal(size=(200, d))):
            assert loss(X, c, w) >= base
        for _ in range(50):
            c = _unit(m + 1e-3 * rng.normal(size=d))
            assert loss(X, c, w) >= base - 1e-12 * base


@pytest.mark.parametrize("name", PRESETS)
def test_mean_of_points_symmetric_about_a_pole_is_the_pole(name):
    alpha = 0.4
    az = 2 * np.pi * np.arange(5) / 5
    X = np.stack([np.sin(alpha) * np.cos(az), np.sin(alpha) * np.sin(az),
                  np.full(5, np.cos(alpha))], axis=1)
    m = getattr(geometries, name)()["mean"](X)
    np.testing.assert_allclose(m, [0.0, 0.0, 1.0], atol=1e-10)


def test_unit_weights_match_no_weights():
    X = _cluster(np.random.default_rng(3), 8)
    for name in PRESETS:
        mean = getattr(geometries, name)()["mean"]
        np.testing.assert_allclose(mean(X), mean(X, weights=np.ones(8)), atol=1e-10)


def test_karcher_mean_matches_a_brute_force_grid_on_s2():
    rng = np.random.default_rng(4)
    X = _cluster(rng, 25, spread=0.5)
    m = geometries.sphere_geodesic()["mean"](X)
    # Fibonacci lattice: about 0.2 degrees between neighbours.
    n = 1_000_000
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5**0.5) * i
    grid = np.stack([np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z], 1)
    grid = grid[grid @ m > np.cos(0.1)]
    losses = (np.arccos(np.clip(grid @ X.T, -1, 1)) ** 2).sum(1)
    best = grid[np.argmin(losses)]
    assert _geodesic_loss(X, m) <= losses.min() + 1e-12
    assert np.degrees(np.arccos(np.clip(best @ m, -1, 1))) < 0.5


def test_karcher_mean_matches_geomstats():
    try:
        from geomstats.geometry.hypersphere import Hypersphere
        from geomstats.learning.frechet_mean import FrechetMean
    except ImportError as exc:  # not installed, or not importable with this numpy
        pytest.skip(f"geomstats unavailable: {exc}")

    X = _cluster(np.random.default_rng(5), 20, spread=0.5)
    estimator = FrechetMean(Hypersphere(dim=2))
    estimator.set(max_iter=1000, epsilon=1e-12)  # its defaults stop well short of 1e-6
    reference = estimator.fit(X).estimate_
    m = geometries.sphere_geodesic()["mean"](X)
    np.testing.assert_allclose(m, reference, atol=1e-6)
    assert _geodesic_loss(X, m) <= _geodesic_loss(X, reference) + 1e-12


def test_karcher_mean_converges_from_a_far_start_in_the_hemisphere():
    X = _cluster(np.random.default_rng(6), 30, spread=0.3)
    mean = SphereKarcherMean()
    cold = mean(X)
    far = _unit(np.array([np.sin(1.3), 0.0, np.cos(1.3)]))  # about 75 degrees away
    np.testing.assert_allclose(mean(X, init=far), cold, atol=1e-8)


def test_warm_start_needs_fewer_iterations():
    X = _cluster(np.random.default_rng(7), 30, spread=0.3)
    cold = SphereKarcherMean()(X)
    short = SphereKarcherMean(max_iter=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        short(X, init=cold)
    far = _unit(np.array([np.sin(1.3), 0.0, np.cos(1.3)]))
    with pytest.warns(ConvergenceWarning, match="did not reach"):
        short(X, init=far)


def test_chordal_mean_of_cancelling_members_keeps_the_previous_center():
    X = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    mean = geometries.sphere_chordal()["mean"]
    prev = _unit([1.0, 1.0, 0.0])
    with pytest.warns(UserWarning, match="cancel"):
        np.testing.assert_allclose(mean(X, init=prev), prev, atol=1e-15)
    # 2·e3 − e3 − e3 = 0: cancels with unequal weights; the heaviest member is row 0.
    Y = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    with pytest.warns(UserWarning, match="heaviest member"):
        np.testing.assert_array_equal(mean(Y, weights=[2.0, 1.0, 1.0]), Y[0])


def test_geodesic_mean_stays_finite_on_antipodal_members():
    X = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = geometries.sphere_geodesic()["mean"](X)
    assert np.isfinite(m).all()
    assert np.isclose(np.linalg.norm(m), 1.0)


def test_single_member_mean_is_that_member():
    x = _unit(np.array([[0.3, -0.2, 0.9]]))
    for name in PRESETS:
        mean = getattr(geometries, name)()["mean"]
        np.testing.assert_allclose(mean(x), x[0], atol=1e-12)
        np.testing.assert_allclose(mean(x, init=_unit(np.array([1.0, 0.0, 0.0]))), x[0],
                                   atol=1e-12)


# --------------------------------------------------------------------------- fits

@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("k,d", [(3, 3), (10, 3), (3, 50), (10, 50)])
def test_recovers_von_mises_fisher_clusters(name, k, d):
    vonmises_fisher = _vmf_or_skip()
    rng = np.random.default_rng(10 * k + d)
    mus = _spread_directions(rng, k, d, min_angle_deg=40)
    kappa = 100.0 * d
    X = np.concatenate([vonmises_fisher(mu, kappa).rvs(80, random_state=rng) for mu in mus])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = GeoLloyd(k, **getattr(geometries, name)(), n_init=3, max_iter=50,
                         random_state=0).fit(X)
    angle = np.degrees(np.arccos(np.clip(model.cluster_centers_ @ mus.T, -1, 1)))
    assert angle.min(axis=0).max() < 3.0  # every true direction has a center within 3 deg
    hist = np.asarray(model.inertia_history_ + [model.inertia_])
    assert (np.diff(hist) <= 1e-9 * hist[:-1]).all()


def test_chordal_and_geodesic_give_the_same_labels_on_separated_clusters():
    rng = np.random.default_rng(11)
    mus = _spread_directions(rng, 4, 3, min_angle_deg=60)
    X = np.concatenate([_cluster(rng, 40, center=mu, spread=0.15) for mu in mus])
    a = GeoLloyd(4, **geometries.sphere_chordal(), random_state=0).fit(X)
    b = GeoLloyd(4, **geometries.sphere_geodesic(), random_state=0).fit(X)
    assert adjusted_rand_score(a.labels_, b.labels_) == 1.0


@pytest.mark.parametrize("name", PRESETS)
def test_presets_pickle_and_run_in_worker_processes(name):
    geo = getattr(geometries, name)()
    restored = pickle.loads(pickle.dumps(geo))
    assert repr(restored["mean"]) == repr(geo["mean"])
    rng = np.random.default_rng(12)
    mus = _spread_directions(rng, 3, 3, min_angle_deg=60)
    X = np.concatenate([_cluster(rng, 30, center=mu, spread=0.2) for mu in mus])
    serial = GeoLloyd(3, **geo, random_state=0, backend="serial").fit(X)
    procs = GeoLloyd(3, **restored, random_state=0, backend="processes", n_jobs=2).fit(X)
    np.testing.assert_array_equal(procs.labels_, serial.labels_)
    np.testing.assert_allclose(procs.cluster_centers_, serial.cluster_centers_, atol=1e-12)


# --------------------------------------------------------------------------- validation

def test_validator_accepts_unit_rows_and_rejects_the_rest():
    validate = geometries.sphere_chordal()["validate"]
    X = _unit(np.random.default_rng(13).normal(size=(5, 4)))
    validate(X)
    zero = X.copy()
    zero[2] = 0.0
    nan = X.copy()
    nan[1, 0] = np.nan
    cases = [
        (2.0 * X, r"unit-norm rows.*X = X / np.linalg.norm\(X, axis=1, keepdims=True\)"),
        (zero, "zero"),
        (X[0], r"shape \(n, d\)"),
        (X[:, :1] / np.abs(X[:, :1]), r"d >= 2"),
        (X[None], r"shape \(n, d\)"),
        (nan, "NaN"),
    ]
    for bad, message in cases:
        with pytest.raises(ValueError, match=message):
            validate(bad)


@pytest.mark.parametrize("name", PRESETS)
def test_fit_rejects_unnormalised_input(name):
    X = np.random.default_rng(14).normal(size=(20, 3))
    with pytest.raises(ValueError, match="unit-norm"):
        GeoLloyd(2, **getattr(geometries, name)()).fit(X)


@pytest.mark.parametrize("preset", PRESETS)
def test_float32_normalised_rows_fit_with_bounds(preset):
    # Rows normalised in float32 are ~1e-7 off unit norm: inside ValidateSphere's
    # tolerance, so they must be renormalised, not left with d(x, x) > 0.
    rng = np.random.default_rng(0)
    X = _unit(rng.normal(size=(300, 16))).astype(np.float32).astype(np.float64)
    X *= 1 - 5e-7  # still accepted by validate
    g = getattr(geometries, preset)()
    g["validate"](X)
    assert np.abs(np.diag(g["distance"](X[:20], X[:20]))).max() < 1e-12
    model = GeoLloyd(4, **g, random_state=0).fit(X)
    exact = GeoLloyd(4, **g, random_state=0).fit(_unit(X))
    np.testing.assert_array_equal(model.labels_, exact.labels_)
