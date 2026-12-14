"""Sinkhorn geometry: a frozen reference fit, the solvers' edge cases, and fits.

``tests/fixtures/sinkhorn_reference.npz`` holds frozen reference outputs of the
``sinkhorn()`` preset on three cases on 20-bin histograms (``X``, cost ``C``): (a) full
updates, (b) ``mean_subsample=10``, (c) a forced reseed. The ``setting_*`` arrays record
the engine settings and the ``version_*`` arrays the library versions it was made with.
"""
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

ot = pytest.importorskip("ot")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

from geolloyd import ConvergenceWarning, GeoLloyd, geometries  # noqa: E402
from geolloyd.geometries.cost import grid_cost_matrix  # noqa: E402
from geolloyd.geometries.sinkhorn import (  # noqa: E402
    BATCHED_MAX_RATIO,
    BatchedSinkhornDistance,
    SinkhornBarycenter,
    SinkhornDistance,
    _count_unconverged,
    _log_barycenter,
    _solver_warnings,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sinkhorn_reference.npz"
TOY_COST = grid_cost_matrix((6, 7), metric="euclidean")


# --------------------------------------------------------------------------- regression

@pytest.fixture(scope="module")
def fixture():
    with np.load(FIXTURE) as f:
        return {k: f[k] for k in f.files}


def test_reference_cost_is_a_grid_cost(fixture):
    assert np.array_equal(grid_cost_matrix((20,), metric="euclidean"), fixture["C"])


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("case", ["a", "b", "c"])
def test_reproduces_reference_fit(fixture, case, reuse):
    """(a) full updates, (b) mean_subsample=10, (c) a forced reseed.

    Sinkhorn solver round-off can differ in the last bits across platforms even when the
    library versions match, so float outputs use a tight tolerance; labels and counts must
    still match exactly.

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


# --------------------------------------------------------------------------- toy fits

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
                                             num_iter=kw.pop("num_iter", 3000),
                                             batched=kw.pop("batched", False)), **kw)


@pytest.mark.parametrize("batched", [False, True])
def test_recovers_toy_clusters(batched):
    x, y = _toy_histograms()
    model = _model(batched=batched).fit(x)
    assert adjusted_rand_score(y, model.labels_) == 1.0
    assert model.n_solves_ > 0


def test_reseeds_empty_cluster():
    x, _ = _toy_histograms()
    model = _model(init=np.stack([x[0], x[30], _dead_spike()])).fit(x)
    assert model.n_reseeds_ >= 1, "empty cluster was not reseeded"
    assert np.unique(model.labels_).size == 3


@pytest.mark.parametrize("batched", [False, True])
def test_tolerates_iteration_cap(batched):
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
                           reseed_empty=False, reuse=False, batched=batched).fit(x)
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
    zero = np.vstack([x, np.zeros((2, 42))])
    with pytest.raises(ValueError, match="non-positive total mass"):
        _model(max_iter=2).fit(zero)
    _model(max_iter=2).fit(zero[:-2])


@pytest.mark.parametrize("batched", [False, True])
def test_single_cluster_is_supported(batched):
    """POT's sinkhorn_log fails on one target column; the preset pads to two."""
    x, _ = _toy_histograms(n_per=5)
    geo = geometries.sinkhorn(cost=TOY_COST, batched=batched)
    one = geo["distance"](x, x[:1])
    two = geo["distance"](x, x[:2])
    # The batched products differ in shape, so they may differ in the last bits.
    np.testing.assert_allclose(one[:, 0], two[:, 0], rtol=1e-12 if batched else 0, atol=0)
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


# --------------------------------------------------------------------------- batched

def _pair(num_iter=3000, reg=0.1, stop_thr=1e-7):
    args = (TOY_COST, reg, "sinkhorn_log", num_iter, stop_thr)
    return SinkhornDistance(*args), BatchedSinkhornDistance(*args)


def _centers(x, k=8, seed=1):
    return x[np.random.default_rng(seed).choice(len(x), k, replace=False)]


def _n_warned(fn, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args)
    return out, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def _sparse_histograms():
    """Toy rows with their lower half of bins set to exactly zero, plus point masses."""
    x, _ = _toy_histograms(n_per=10)
    x[x < np.quantile(x, 0.5)] = 0.0
    spikes = np.eye(42)[[0, 13, 41]]
    x = np.vstack([x, spikes])
    return x / x.sum(axis=1, keepdims=True)


def test_batched_matches_reference():
    x, _ = _toy_histograms(n_per=40)
    ref, bat = _pair()
    tol = 10 * ref.stop_thr * TOY_COST.max()
    np.testing.assert_allclose(bat(x, _centers(x)), ref(x, _centers(x)), rtol=0, atol=tol)


def test_batched_is_independent_of_batch():
    """Per-problem stopping: a row's cost does not depend on the rows beside it."""
    x, _ = _toy_histograms(n_per=20)
    c = _centers(x)
    _, bat = _pair()
    whole = bat(x, c)
    for size in (1, 7, 32):
        parts = np.vstack([bat(x[s:s + size], c) for s in range(0, len(x), size)])
        np.testing.assert_allclose(parts, whole, rtol=1e-12, atol=0)
    perm = np.random.default_rng(0).permutation(len(x))
    np.testing.assert_allclose(bat(x[perm], c)[np.argsort(perm)], whole, rtol=1e-12, atol=0)
    np.testing.assert_allclose(bat(x, c[::-1])[:, ::-1], whole, rtol=1e-12, atol=0)


def test_batched_single_row_and_single_center():
    x, _ = _toy_histograms(n_per=5)
    ref, bat = _pair()
    for rows, cents in ((x[:1], x[:4]), (x, x[:1]), (x[:1], x[1:2])):
        np.testing.assert_allclose(bat(rows, cents), ref(rows, cents), rtol=0, atol=1e-6)


def test_batched_accepts_zero_bins():
    """sinkhorn_log takes log(0), which the reference escalates; plain Sinkhorn gives a
    zero scaling instead, and the cost matches POT's own log-domain value."""
    x = _sparse_histograms()
    c = x[[0, 12, 31, 32]]
    ref, bat = _pair(num_iter=1000)
    with pytest.raises(RuntimeWarning, match="divide by zero"):
        ref(x[:2], c)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        out = bat(x, c)
    assert np.isfinite(out).all()
    with warnings.catch_warnings(), np.errstate(divide="ignore"):
        warnings.simplefilter("ignore")
        pot = np.array([ot.sinkhorn2(h, c.T, M=TOY_COST, reg=0.1, method="sinkhorn_log",
                                     numItermax=1000, stopThr=1e-7) for h in x])
    np.testing.assert_allclose(out, pot, rtol=0, atol=1e-6)


def test_rejects_zero_bins_unless_batched():
    """The per-row distance would fail mid-fit on a zero bin, so fit refuses it up front."""
    x = _sparse_histograms()
    with pytest.raises(ValueError, match=r"rows have a zero bin.*batched=True"):
        _model(max_iter=2).fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _model(max_iter=2, batched=True).fit(x).predict(x)
    floored = _model(max_iter=2).fit((x + 1e-6) / (x + 1e-6).sum(axis=1, keepdims=True))
    with pytest.raises(ValueError, match="zero bin"):
        floored.predict(x)  # predict validates too


def test_batched_counts_each_capped_problem():
    """One ConvergenceWarning per capped problem, the same count as the reference, and
    the same as solving each pair on its own."""
    x, _ = _toy_histograms(n_per=10)
    c = _centers(x, k=4)
    ref, bat = _pair(num_iter=15, reg=0.02)
    _, n_ref = _n_warned(ref, x, c)
    _, n_bat = _n_warned(bat, x, c)
    n_alone = sum(_n_warned(bat, x[i:i + 1], c[j:j + 1])[1]
                  for i in range(len(x)) for j in range(len(c)))
    assert 0 < n_bat < x.shape[0] * c.shape[0]
    assert n_bat == n_ref == n_alone


def test_batched_keeps_entropic_self_distance():
    x, _ = _toy_histograms(n_per=5)
    ref, bat = _pair()
    self_bat = np.diag(bat(x, x))
    assert (self_bat > 1e-2).all()
    np.testing.assert_allclose(self_bat, np.diag(ref(x, x)), rtol=0, atol=1e-6)


def test_batched_unequal_masses_match_reference():
    """Balanced Sinkhorn cannot meet both marginals, so every problem runs to the cap;
    both paths return the same capped cost and count the same caps."""
    x, _ = _toy_histograms(n_per=5)
    ref, bat = _pair(num_iter=200)
    rows, c = 2.0 * x, x[[0, 5, 10]]
    out_ref, n_ref = _n_warned(ref, rows, c)
    out_bat, n_bat = _n_warned(bat, rows, c)
    assert n_bat == n_ref == rows.shape[0] * c.shape[0]
    np.testing.assert_allclose(out_bat, out_ref, rtol=1e-6)


def test_batched_guard():
    reg_ok = TOY_COST.max() / BATCHED_MAX_RATIO
    geometries.sinkhorn(cost=TOY_COST, reg=reg_ok, batched=True)
    geometries.sinkhorn(cost=TOY_COST, reg=reg_ok / 10)  # the log-domain path has no guard
    with pytest.raises(ValueError, match="batched=True needs cost.max"):
        geometries.sinkhorn(cost=TOY_COST, reg=reg_ok / 2, batched=True)
    # Past the guard a failure raises, with advice, rather than returning garbage.
    x, _ = _toy_histograms(n_per=5)
    bat = BatchedSinkhornDistance(TOY_COST, TOY_COST.max() / 1000, "sinkhorn_log", 100, 1e-7)
    with pytest.raises(FloatingPointError, match="batched=False"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            bat(x, x[:3])


def test_batched_runs_in_worker_processes():
    import pickle
    _, bat = _pair()
    clone = pickle.loads(pickle.dumps(bat))
    x, y = _toy_histograms(n_per=10)
    np.testing.assert_array_equal(clone(x, x[:3]), bat(x, x[:3]))
    model = _model(batched=True, backend="processes", n_jobs=2).fit(x)
    assert adjusted_rand_score(y, model.labels_) == 1.0


def test_batched_fit_matches_reference():
    x, _ = _toy_histograms()
    kw = {"max_iter": 20, "init": x[[0, 1, 2]], "reuse": False}  # a deliberately poor start
    ref = _model(**kw).fit(x)
    bat = _model(**kw, batched=True, batch_size=None, backend="serial").fit(x)
    assert np.array_equal(bat.labels_, ref.labels_)
    shifts = [ot.emd2(r / r.sum(), b / b.sum(), TOY_COST)
              for r, b in zip(ref.cluster_centers_, bat.cluster_centers_)]
    assert max(shifts) <= 10 * ref.center_tol
    assert (bat.n_iter_, bat.converged_) == (ref.n_iter_, ref.converged_)
    assert bat.n_unconverged_ == ref.n_unconverged_
    assert bat.n_distance_solves_ == ref.n_distance_solves_
    np.testing.assert_allclose(bat.inertia_, ref.inertia_, rtol=1e-5)


# --------------------------------------------------------------------------- log barycenter

def _pot_floor():
    """The floor POT's log-domain barycenter adds before taking logs: 1e-15 in 0.9.4,
    1e-16 later. Parity is checked against the installed POT with its own floor."""
    src = inspect.getsource(ot.bregman._barycenter._barycenter_sinkhorn_log)
    return 1e-15 if "1e-15" in src else 1e-16


def _pot_barycenter(x, cost, reg, num_iter, weights=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bary, log = ot.barycenter(x.T, cost, reg, weights=weights, method="sinkhorn_log",
                                  numItermax=num_iter, stopThr=1e-7, log=True)
    return bary, log["niter"], not any("did not converge" in str(w.message) for w in caught)


def _parity_cases():
    x, _ = _toy_histograms()
    w = np.random.default_rng(0).random(5)
    with np.load(FIXTURE) as f:
        x20, c20 = f["X"][:30], f["C"]
    return {
        "1 member": (x[:1], TOY_COST, 0.1, 3000, None),
        "5 members": (x[[0, 30, 60, 1, 31]], TOY_COST, 0.1, 3000, None),
        "90 members": (x, TOY_COST, 0.1, 3000, None),
        "weights": (x[[0, 30, 60, 1, 31]], TOY_COST, 0.1, 3000, w / w.sum()),
        "1-D fixture cost": (x20, c20, 0.1, 3000, None),
        "reg 0.02": (x[[0, 30, 60, 1, 31]], TOY_COST, 0.02, 3000, None),
        "zero bins": (_sparse_histograms()[:10], TOY_COST, 0.1, 3000, None),
        # POT's loop runs to its cap at the guard, so a short cap keeps this quick.
        "ratio at the guard": (x[::8], TOY_COST, TOY_COST.max() / BATCHED_MAX_RATIO, 300, None),
        "capped": (x[[0, 30, 60, 1, 31]], TOY_COST, 0.1, 5, None),
    }


@pytest.mark.parametrize("case", list(_parity_cases()))
def test_log_barycenter_matches_pot(case):
    """The vectorised iteration is POT's, so it stops on the same iteration with the same
    status, and agrees to round-off (measured: below 2e-14 relative)."""
    x, cost, reg, num_iter, weights = _parity_cases()[case]
    ref, ref_iter, ref_converged = _pot_barycenter(x, cost, reg, num_iter, weights)
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        bary, n_iter, converged = _log_barycenter(x.T, np.exp(-cost / reg), weights, num_iter,
                                                  1e-7, floor=_pot_floor())
    assert (n_iter, converged) == (ref_iter, ref_converged)
    np.testing.assert_allclose(bary, ref, rtol=1e-12, atol=0)


def test_log_barycenter_rejects_mismatched_weights():
    x, _ = _toy_histograms(n_per=2)
    with pytest.raises(ValueError, match="weights"):
        _log_barycenter(x.T, np.exp(-TOY_COST / 0.1), np.ones(3) / 3, 10, 1e-7)


def test_log_barycenter_cap_warns_once_per_call():
    x, _ = _toy_histograms(n_per=5)
    mean = SinkhornBarycenter(TOY_COST, 0.1, "sinkhorn_log", 5, 1e-7)
    assert mean.vectorized
    _, n_warned = _n_warned(mean, x)
    assert n_warned == 1


def test_barycenter_path_selection(fixture):
    """sinkhorn_log (any case) takes the vectorised iteration up to the ratio guard;
    the existing regression tests therefore exercise it."""
    assert geometries.sinkhorn(cost=fixture["C"], reg=float(fixture["setting_reg"]))["mean"].vectorized
    assert geometries.sinkhorn(cost=grid_cost_matrix((12,)))["mean"].vectorized  # test_speedups
    assert geometries.sinkhorn(cost=grid_cost_matrix((8,)), reg=0.01)["mean"].vectorized
    assert geometries.sinkhorn(cost=TOY_COST, batched=True)["mean"].vectorized
    assert SinkhornBarycenter(TOY_COST, 0.1, "SINKHORN_LOG", 10, 1e-7).vectorized
    assert not geometries.sinkhorn(cost=TOY_COST, method="sinkhorn")["mean"].vectorized
    above = TOY_COST.max() / (2 * BATCHED_MAX_RATIO)
    assert not geometries.sinkhorn(cost=TOY_COST, reg=above)["mean"].vectorized


def test_barycenter_above_the_guard_is_pot_bit_for_bit():
    x, _ = _toy_histograms(n_per=4)
    reg = TOY_COST.max() / (2 * BATCHED_MAX_RATIO)
    mean = SinkhornBarycenter(TOY_COST, reg, "sinkhorn_log", 200, 1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = mean(x)
        pot = ot.barycenter(x.T, TOY_COST, reg, method="sinkhorn_log", numItermax=200,
                            stopThr=1e-7)
    np.testing.assert_array_equal(ours, pot)


def test_vectorised_barycenter_pickles_and_runs_in_threads():
    import pickle
    x, _ = _toy_histograms(n_per=10)
    mean = geometries.sinkhorn(cost=TOY_COST)["mean"]
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(mean))(x), mean(x))
    kw = {"max_iter": 10, "init": x[[0, 10, 20]], "reuse": False}
    serial = _model(**kw, n_jobs=None).fit(x)
    threads = _model(**kw, backend="threads").fit(x)
    assert np.array_equal(threads.labels_, serial.labels_)
    assert (threads.n_iter_, threads.n_mean_solves_) == (serial.n_iter_, serial.n_mean_solves_)
    np.testing.assert_allclose(threads.cluster_centers_, serial.cluster_centers_, rtol=1e-12)


@pytest.mark.parametrize("batched", [False, True])
def test_validate_rejects_rows_that_do_not_sum_to_one(batched):
    validate = geometries.sinkhorn(TOY_COST, batched=batched)["validate"]
    H = np.random.default_rng(0).random((5, 42)) + 0.05
    H /= H.sum(axis=1, keepdims=True)
    validate(H)
    validate(H.astype(np.float32).astype(np.float64))  # float32 round-off is fine
    with pytest.raises(ValueError, match="do not sum to 1"):
        validate(np.vstack([H, 3 * H[:1]]))


def test_num_iter_must_be_positive():
    with pytest.raises(ValueError, match="num_iter"):
        geometries.sinkhorn(TOY_COST, num_iter=0)
