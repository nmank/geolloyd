"""Per-geometry checks: distance properties, the mean as a local minimiser, validators."""
import pickle
import sys

import numpy as np
import pytest

from geolloyd import GeoLloyd, geometries
from geolloyd.geometries.cost import grid_cost_matrix
from geolloyd.geometries.spd import expm, logm, sqrtm


# --------------------------------------------------------------------------- data

def _vectors(rng, n):
    return rng.normal(size=(n, 3))


def _spd(rng, n, d=3):
    A = rng.normal(size=(n, d, d))
    return A @ np.swapaxes(A, 1, 2) + d * np.eye(d)


def _subspaces(rng, n, d=5, p=2):
    Q, _ = np.linalg.qr(rng.normal(size=(n, d, p)))
    return Q


def _directions(rng, n, d=3):
    """Unit vectors around a pole, so every sample lies in one hemisphere."""
    X = rng.normal(size=(n, d)) * 0.4 + np.eye(d)[-1]
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _renormalised(M, E):
    return (M + E) / np.linalg.norm(M + E)


def _histograms(rng, n, bins=8):
    H = rng.random((n, bins)) + 0.05
    return H / H.sum(axis=1, keepdims=True)


def _sinkhorn_preset(reg=0.1):
    pytest.importorskip("ot")
    return geometries.sinkhorn(cost=grid_cost_matrix((8,)), reg=reg)


# Each case: (preset factory, data factory, perturbation that keeps a point valid,
#             tolerance for the self-distance/identity checks).
CASES = {
    "euclidean": (geometries.euclidean, _vectors,
                  lambda M, E: M + E, 1e-9),
    "spd_affine_invariant": (geometries.spd_affine_invariant, _spd,
                             lambda M, E: sqrtm(M) @ expm(0.5 * (E + E.T)) @ sqrtm(M), 1e-8),
    "spd_log_euclidean": (geometries.spd_log_euclidean, _spd,
                          lambda M, E: expm(logm(M) + 0.5 * (E + E.T)), 1e-8),
    "subspace_chordal": (geometries.subspace_chordal, _subspaces,
                         lambda M, E: np.linalg.qr(M + E)[0], 1e-9),
    "sphere_chordal": (geometries.sphere_chordal, _directions, _renormalised, 1e-12),
    "sphere_geodesic": (geometries.sphere_geodesic, _directions, _renormalised, 1e-12),
    "wasserstein1": (lambda: geometries.wasserstein1(8), _histograms,
                     lambda M, E: M * np.exp(E) / (M * np.exp(E)).sum(), 1e-12),
}


def _case(name):
    preset, data, perturb, tol = CASES[name]
    return preset(), data, perturb, tol


# --------------------------------------------------------------------------- properties

@pytest.mark.parametrize("name", CASES)
def test_distance_properties(name):
    geo, data, _, tol = _case(name)
    rng = np.random.default_rng(0)
    X = data(rng, 6)
    D = geo["distance"](X, X)
    assert D.shape == (6, 6)
    assert (D >= 0).all()
    np.testing.assert_allclose(np.diag(D), 0.0, atol=tol)
    np.testing.assert_allclose(D, D.T, rtol=1e-7, atol=tol)


@pytest.mark.parametrize("name", CASES)
def test_mean_of_identical_points_is_that_point(name):
    geo, data, _, tol = _case(name)
    x = data(np.random.default_rng(1), 1)
    m = geo["mean"](np.repeat(x, 4, axis=0))
    assert float(geo["distance"](m[None], x)[0, 0]) <= 1e-6


@pytest.mark.parametrize("name", CASES)
def test_mean_is_a_local_minimiser(name):
    geo, data, perturb, _ = _case(name)
    rng = np.random.default_rng(2)
    X = data(rng, 12)
    m = geo["mean"](X)
    base = geo["distance"](X, m[None]).sum()
    for _ in range(10):
        E = 1e-3 * rng.normal(size=m.shape)
        worse = geo["distance"](X, perturb(m, E)[None]).sum()
        assert worse >= base - 1e-9 * abs(base), (worse, base)


@pytest.mark.parametrize("name", CASES)
def test_weighted_mean_with_unit_weights_matches(name):
    geo, data, _, _ = _case(name)
    X = data(np.random.default_rng(3), 5)
    a, b = geo["mean"](X), geo["mean"](X, weights=np.ones(5))
    assert float(geo["distance"](a[None], b[None])[0, 0]) <= 1e-8


@pytest.mark.parametrize("name", CASES)
def test_preset_pickles_and_fits(name):
    geo, data, _, _ = _case(name)
    restored = pickle.loads(pickle.dumps(geo))
    assert set(restored) >= {"distance", "mean", "validate"}
    rng = np.random.default_rng(4)
    X = np.concatenate([data(rng, 15) for _ in range(2)])
    model = GeoLloyd(2, **geo, random_state=0, n_jobs=2).fit(X)
    assert model.cluster_centers_.shape == (2,) + X.shape[1:]
    if geo["validate"] is not None:
        geo["validate"](model.cluster_centers_)


def test_spd_validator_rejects_bad_input():
    validate = geometries.spd_log_euclidean()["validate"]
    S = _spd(np.random.default_rng(0), 3)
    validate(S)
    asym = S.copy()
    asym[0, 0, 1] += 1.0
    neg = S.copy()
    neg[1] = -neg[1]
    for bad in (asym, neg, S[:, :2, :], S[0]):
        with pytest.raises(ValueError):
            validate(bad)


def test_subspace_validator_rejects_bad_input():
    validate = geometries.subspace_chordal()["validate"]
    Q = _subspaces(np.random.default_rng(0), 3)
    validate(Q)
    for bad in (2.0 * Q, np.swapaxes(Q, 1, 2), Q[0]):
        with pytest.raises(ValueError):
            validate(bad)


def test_subspace_mean_spans_the_common_subspace():
    rng = np.random.default_rng(5)
    base = _subspaces(rng, 1)[0]
    rotations = np.linalg.qr(rng.normal(size=(4, 2, 2)))[0]
    X = base[None] @ rotations  # four bases of the same subspace
    m = geometries.subspace_chordal()["mean"](X)
    np.testing.assert_allclose(m @ m.T, base @ base.T, atol=1e-10)


def test_spd_matches_pyriemann():
    pytest.importorskip("pyriemann")
    try:
        from pyriemann.geometry.distance import distance_riemann
        from pyriemann.geometry.mean import mean_riemann
    except ImportError:  # pyriemann < 0.12
        from pyriemann.utils.distance import distance_riemann
        from pyriemann.utils.mean import mean_riemann

    S = _spd(np.random.default_rng(6), 6)
    geo = geometries.spd_affine_invariant()
    D = geo["distance"](S, S[:2])
    ref = np.array([[distance_riemann(a, b) ** 2 for b in S[:2]] for a in S])
    np.testing.assert_allclose(D, ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(geo["mean"](S), mean_riemann(S), rtol=1e-6)


# --------------------------------------------------------------------------- cost matrix

def test_grid_cost_matrix():
    C = grid_cost_matrix((2, 3), metric="euclidean", normalize=False)
    assert C.shape == (6, 6)
    # Flattened C order: bin 2 is (0, 2), bin 3 is (1, 0).
    assert C[0, 2] == 2.0 and C[0, 3] == 1.0 and C[2, 3] == np.sqrt(5.0)
    sq = grid_cost_matrix((2, 3))
    assert sq.max() == 1.0 and np.allclose(sq, sq.T) and (np.diag(sq) == 0).all()
    np.testing.assert_allclose(grid_cost_matrix((4,), spacing=[2.0], normalize=False)[0, 3], 36.0)
    coords = grid_cost_matrix((3,), metric="euclidean", spacing=[[0.0, 1.0, 5.0]],
                              normalize=False)
    assert coords[0, 2] == 5.0
    with pytest.raises(ValueError):
        grid_cost_matrix((3,), metric="cityblock")


# --------------------------------------------------------------------------- sinkhorn basics

def test_sinkhorn_properties_with_small_reg():
    # The entropic bias makes d(x, x) > 0; a small reg keeps it small.
    geo = _sinkhorn_preset(reg=0.01)
    H = _histograms(np.random.default_rng(0), 5)
    D = geo["distance"](H, H)
    assert (D >= 0).all()
    np.testing.assert_allclose(np.diag(D), 0.0, atol=0.02)
    np.testing.assert_allclose(D, D.T, atol=1e-6)
    m = geo["mean"](np.repeat(H[:1], 3, axis=0))
    assert float(geo["center_shift"](m[None], H[:1])[0]) < 0.02


def test_sinkhorn_mean_is_near_a_local_minimiser():
    geo = _sinkhorn_preset(reg=0.01)
    rng = np.random.default_rng(1)
    H = _histograms(rng, 10)
    m = geo["mean"](H)
    base = geo["distance"](H, np.vstack([m, m]))[:, 0].sum()
    for _ in range(10):
        p = np.clip(m + 1e-3 * rng.normal(size=m.shape), 1e-12, None)
        worse = geo["distance"](H, np.vstack([p / p.sum()] * 2))[:, 0].sum()
        # Approximate: the barycenter minimises the regularised objective, not this cost.
        assert worse >= base * (1 - 1e-3), (worse, base)


def test_sinkhorn_preset_pickles_and_validates():
    geo = _sinkhorn_preset()
    restored = pickle.loads(pickle.dumps(geo))
    assert restored["center_tol"] == 9e-5 and restored["inertia_rtol"] is None
    H = _histograms(np.random.default_rng(0), 4)
    geo["validate"](H)
    zero_row = H.copy()
    zero_row[1] = 0.0
    negative = H.copy()
    negative[0, 0] = -0.1
    for bad in (zero_row, negative, H[:, :5], H[None]):
        with pytest.raises(ValueError):
            geo["validate"](bad)


def test_sinkhorn_without_pot_raises_a_clear_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ot", None)  # makes `import ot` fail
    with pytest.raises(ImportError, match=r"geolloyd\[ot\]"):
        geometries.sinkhorn(cost=np.eye(3))


def test_spd_validator_rejects_ill_conditioned_input():
    validate = geometries.spd_affine_invariant()["validate"]
    rng = np.random.default_rng(0)
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    ok = R @ np.diag([1.0, 1.0, 1e-10]) @ R.T
    validate(ok[None])
    bad = R @ np.diag([1.0, 1.0, 1e-15]) @ R.T
    with pytest.raises(ValueError, match="condition number"):
        validate(np.stack([ok, bad]))


def test_subspace_bases_within_tolerance_are_reorthonormalised():
    rng = np.random.default_rng(0)
    Q = _subspaces(rng, 40) * (1 - 2e-9)  # accepted by validate, not exactly orthonormal
    g = geometries.subspace_chordal()
    g["validate"](Q)
    assert np.abs(np.diag(g["distance"](Q[:10], Q[:10]))).max() < 1e-12
    model = GeoLloyd(3, **g, random_state=0).fit(Q)  # bounds="sqrt-metric" check passes
    exact = GeoLloyd(3, **g, random_state=0).fit(np.linalg.qr(Q)[0])
    np.testing.assert_array_equal(model.labels_, exact.labels_)
