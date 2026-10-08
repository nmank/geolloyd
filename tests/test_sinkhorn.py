"""Sinkhorn geometry: the research regression fixture and the lifted research tests.

The fixture (tests/fixtures/paper1_sinkhorn.npz) comes from the research ``Wasserstein``
class at Nathan's fix commit on ``paper1``; see docs/planning/fixtures/make_fixtures.py.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

ot = pytest.importorskip("ot")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402
from geolloyd.geometries.sinkhorn import _count_unconverged, _solver_warnings  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "paper1_sinkhorn.npz"
TOY_COST = grid_cost_matrix((6, 7), metric="euclidean")


# --------------------------------------------------------------------------- regression

@pytest.fixture(scope="module")
def fixture():
    with np.load(FIXTURE) as f:
        return {k: f[k] for k in f.files}


def test_default_research_cost_is_a_grid_cost(fixture):
    assert np.array_equal(grid_cost_matrix((20,), metric="euclidean"), fixture["C"])


def _same_libraries(f):
    """True if numpy/scipy/POT match the versions the fixture was generated with."""
    import scipy

    return (str(f["version_numpy"]), str(f["version_scipy"]), str(f["version_pot"])) == (
        np.__version__, scipy.__version__, ot.__version__)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("case", ["a", "b", "c"])
def test_reproduces_research_fit(fixture, case, reuse):
    """(a) full updates, (b) mean_subsample=10, (c) a forced reseed.

    Bit-identical in the env the fixture was generated in. Under other numpy/scipy/POT
    versions (the min-deps job) solver round-off differs in the last bits, so floats get
    a tight tolerance there; labels and every count must still match exactly.

    With ``reuse=True`` the fit is the same, but solves whose result is already known are
    skipped, so the solve counts can only be lower.
    """
    f = fixture
    n_stoch = int(f[f"{case}_n_samples_stochastic"])
    model = GeoLloyd(
        3,
        **geometries.sinkhorn(cost=f["C"], reg=float(f["setting_reg"])),
        init=f[f"{case}_init"],
        max_iter=int(f["setting_max_iter"]),
        center_patience=int(f["setting_center_patience"]),
        mean_subsample=n_stoch or None,
        batch_size=int(f["setting_batch_size"]),
        n_jobs=int(f["setting_max_workers"]),
        random_state=int(f["setting_random_seed"]),
        reuse=reuse,
    ).fit(f["X"])
    assert model.center_tol == float(f["setting_center_threshold"])
    assert np.array_equal(model.labels_, f[f"{case}_labels"])
    if _same_libraries(f):
        assert np.array_equal(model.cluster_centers_, f[f"{case}_centers"])
        assert np.array_equal(model.center_shift_history_, f[f"{case}_center_scores"])
    else:
        np.testing.assert_allclose(model.cluster_centers_, f[f"{case}_centers"], rtol=1e-9)
        np.testing.assert_allclose(model.center_shift_history_, f[f"{case}_center_scores"],
                                   rtol=1e-9, atol=1e-13)
    assert model.n_iter_ == int(f[f"{case}_n_iter"])
    assert model.converged_ == bool(f[f"{case}_converged"])
    assert model.n_reseeds_ == int(f[f"{case}_n_reseeds"])
    assert model.n_retired_clusters_ == int(f[f"{case}_n_retired_clusters"])
    if reuse:
        # A subsampled update moves every center on every pass, so (b) saves nothing.
        assert model.n_distance_solves_ <= int(f[f"{case}_n_sinkhorn_solves"])
        if case != "b":
            assert model.n_distance_solves_ < int(f[f"{case}_n_sinkhorn_solves"])
        assert model.n_mean_solves_ <= int(f[f"{case}_n_barycenter_solves"])
    else:
        assert model.n_distance_solves_ == int(f[f"{case}_n_sinkhorn_solves"])
        assert model.n_mean_solves_ == int(f[f"{case}_n_barycenter_solves"])
        assert model.n_unconverged_ == (int(f[f"{case}_n_sinkhorn_unconverged"])
                                        + int(f[f"{case}_n_barycenter_unconverged"]))
    if case == "c":
        assert model.n_reseeds_ > 0


# --------------------------------------------------------------------------- lifted tests
# From the research tests/run_tests.py (paper1), on the same toy data.

def _toy_histograms(n_per=30, seed=0):
    """Three well-separated unit-mass blobs on the 6x7 grid."""
    rng = np.random.default_rng(seed)
    corners = [(0, 0), (5, 6), (0, 6)]
    rr, cc = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
    data, labels = [], []
    for k, (r0, c0) in enumerate(corners):
        base = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / 1.5).ravel()
        for _ in range(n_per):
            h = base * rng.uniform(0.8, 1.2, size=42) + 1e-6
            data.append(h / h.sum())
            labels.append(k)
    return np.asarray(data), np.asarray(labels)


def _dead_spike():
    """A spike on grid cell (5, 0), the corner farthest from all three blobs."""
    dead = np.full(42, 1e-9)
    dead[5 * 7 + 0] = 1.0
    return dead / dead.sum()


def _model(k=3, **kw):
    kw = {"max_iter": 10, "n_jobs": 2, "random_state": 0, **kw}
    return GeoLloyd(k, **geometries.sinkhorn(cost=TOY_COST, reg=kw.pop("reg", 0.1),
                                             num_iter=kw.pop("num_iter", 3000)), **kw)


def test_recovers_toy_clusters():
    x, y = _toy_histograms()
    model = _model().fit(x)
    assert adjusted_rand_score(y, model.labels_) == 1.0
    assert model.n_solves_ > 0


def test_reseeds_empty_cluster():
    x, _ = _toy_histograms()
    model = _model(init=np.stack([x[0], x[30], _dead_spike()])).fit(x)
    assert model.n_reseeds_ >= 1, "empty cluster was not reseeded"
    assert np.unique(model.labels_).size == 3


def test_tolerates_iteration_cap():
    """A 2-iteration Sinkhorn cap is survivable, and is counted per solve.

    3 assignment passes (max_iter=2 plus the closing relabel) over 30 rows against 3
    centers is 270 Sinkhorn solves, all capped. Assignments this rough can empty a
    cluster, so reseeding is off: its shortlist re-scoring would add solves. ``reuse`` is
    off so that every pass is a full one.
    """
    x, _ = _toy_histograms(n_per=10)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*hold no samples", category=UserWarning)
        with pytest.warns(ConvergenceWarning, match="solves did not converge during fit"):
            model = _model(num_iter=2, max_iter=2, init=x[[0, 10, 20]],
                           reseed_empty=False, reuse=False).fit(x)
    assert model.labels_.shape == (30,)
    assert model.n_iter_ == 2 and model.converged_ is False, "cap exit is not convergence"
    assert model.n_distance_solves_ == 30 * 3 * (model.n_iter_ + 1)
    assert 0 < model.n_mean_solves_ <= 3 * model.n_iter_
    assert model.n_unconverged_ >= model.n_distance_solves_
    with pytest.warns(ConvergenceWarning, match="90 of 90 solves"):
        model.transform(x)


def test_reseed_on_final_pass_returns_a_barycenter():
    x, _ = _toy_histograms()
    model = _model(init=np.stack([x[0], x[30], _dead_spike()]), max_iter=1).fit(x)
    assert model.n_reseeds_ >= 1 and model.n_iter_ == 1
    for k, centre in enumerate(model.cluster_centers_):
        assert not any(np.array_equal(centre, row) for row in x), f"centre {k} is a raw row"
    # exp(-C/reg) smoothing lifts every bin well clear of a raw row's 1e-6 floor.
    assert model.cluster_centers_.min() > 1e-5


def test_reports_cap_exit_as_not_converged():
    x, _ = _toy_histograms(n_per=10)
    capped = _model(max_iter=1).fit(x)
    assert capped.converged_ is False and capped.n_iter_ == 1
    assert capped.center_shift_history_ == []
    settled = _model(max_iter=30).fit(x)
    assert settled.converged_ is True and settled.n_iter_ < 30
    assert len(settled.center_shift_history_) == settled.n_iter_ - 1


def test_caps_reseeds_and_reports_dead_clusters():
    """k=5 on three well-separated blobs: surplus clusters retire, and the fit converges."""
    x, _ = _toy_histograms(n_per=20)
    with pytest.warns(UserWarning, match="hold no samples"):
        model = _model(5, max_iter=20).fit(x)
    assert model.n_reseeds_ <= 5 * 2, f"reseed budget blown: {model.n_reseeds_}"
    assert model.converged_ is True
    assert model.n_iter_ < 20
    assert int(np.count_nonzero(model.cluster_sizes_)) == 3
    assert model.n_retired_clusters_ >= 2
    assert len(model.empty_clusters_) == 2


def test_stopping_rule_is_exact_ot():
    x, _ = _toy_histograms(n_per=10)
    model = _model(max_iter=6).fit(x)
    c = model.cluster_centers_[0]
    assert float(ot.emd2(c / c.sum(), c / c.sum(), TOY_COST)) == 0.0
    w_reg = float(ot.sinkhorn2(c, c, M=TOY_COST, reg=0.1, method="sinkhorn_log",
                               numItermax=3000, stopThr=1e-7, warn=False))
    assert w_reg > 1e-2, f"expected an entropic bias floor, got {w_reg}"
    assert all(0.0 <= v <= float(TOY_COST.max()) for v in model.center_shift_history_)


def test_rejects_nonfinite_input():
    x, _ = _toy_histograms(n_per=10)
    for bad in (np.nan, np.inf):
        corrupt = x.copy()
        corrupt[3, 7] = bad
        with pytest.raises(ValueError, match="1 of 30"):
            _model().fit(corrupt)


def test_rejects_zero_mass_rows():
    x, _ = _toy_histograms(n_per=10)
    zero = np.vstack([x * 50.0, np.zeros((2, 42))])
    with pytest.raises(ValueError, match="non-positive total mass"):
        _model(max_iter=2).fit(zero)
    _model(max_iter=2).fit(zero[:-2])


def test_single_cluster_is_supported():
    """POT's sinkhorn_log fails on one target column; the preset pads to two."""
    x, _ = _toy_histograms(n_per=5)
    geo = geometries.sinkhorn(cost=TOY_COST)
    one = geo["distance"](x, x[:1])
    two = geo["distance"](x, x[:2])
    assert np.array_equal(one[:, 0], two[:, 0])
    model = GeoLloyd(1, **geo, max_iter=3).fit(x)
    assert (model.labels_ == 0).all()


def test_solver_warning_filter():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with _solver_warnings() as caught:
            warnings.warn("Sinkhorn did not converge. You might want to increase", UserWarning)
        assert len(caught) == 1
        for category, message in ((UserWarning, "another solver problem"),
                                  (RuntimeWarning, "overflow")):
            with pytest.raises(category):
                with _solver_warnings():
                    warnings.warn(message, category)


def test_counts_only_convergence_warnings():
    with _solver_warnings() as caught:
        warnings.warn("some numpy deprecation", DeprecationWarning)
        warnings.warn("Sinkhorn did not converge. Increase numItermax.", UserWarning)
    assert len(caught) == 2
    assert _count_unconverged(caught) == 1
