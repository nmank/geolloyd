"""The Lloyd engine.

Ported from an earlier Wasserstein k-means research implementation, with its Sinkhorn
calls replaced by the user's ``distance`` and ``mean``. What is kept: batched parallel
assignment, parallel per-cluster updates, member subsampling with the per-(seed,
iteration, cluster) RNG, worst-fit reseeding of empty clusters with a per-cluster budget,
patience-based convergence, and the final relabel against the returned centers.
"""
import numbers
import time
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _assign, _tasks
from ._init import INIT_STRINGS, initial_centers
from ._parallel import Executor, assign_chunksize, resolve_n_jobs
from ._warnings import Captured, ConvergenceWarning, reemit

BOUNDS = (None, "sqrt-metric")


class GeoLloyd(ClusterMixin, TransformerMixin, BaseEstimator):
    """k-means (Lloyd's algorithm) with a user-supplied distance and mean.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    distance : callable ``distance(X_batch, centers) -> ndarray (len(X_batch), k)``
        One-to-many on purpose: it receives a batch of points and all centers at once.
        It must return the **per-point loss term that ``mean`` minimises**, for example
        the *squared* Euclidean distance for the arithmetic mean. Returning a plain
        (unsquared) distance with an arithmetic mean is the most likely mistake: Lloyd's
        iterations then no longer decrease a single objective.
    mean : callable ``mean(X_members, weights=None, init=None) -> center``
        The minimiser of the summed ``distance`` loss over ``X_members``. ``init`` is the
        cluster's previous center, for warm-starting iterative means.
    init : {"k-means++", "random"}, array of shape (n_clusters, *X.shape[1:]) or callable
        ``"k-means++"`` samples by D², using the loss values from ``distance``.
        ``"random"`` picks ``n_clusters`` distinct rows of X. A callable is called as
        ``init(X, n_clusters, rng)`` with a ``numpy.random.Generator``.
    n_init : int
        Number of runs with different seeds; the one with the lowest ``inertia_`` is
        kept. Run 0 uses the seed itself.
    max_iter : int
        Maximum number of Lloyd iterations per run.
    center_tol : float
        A pass counts as quiet when the largest center movement is below this.
    center_patience : int
        Converged after this many consecutive quiet passes.
    reseed_empty : bool
        Restart a cluster that wins no samples at a badly fitted sample.
    reseed_max_attempts : int
        Restarts allowed per cluster. A cluster that empties again after spending its
        budget is retired: the data does not support ``n_clusters`` there.
    reseed_min_separation : float or "auto"
        A restart row is rejected if it lies within this half-L1 distance (total
        variation, for histograms) of a row already chosen in the same pass. A float is
        in the units of ``X``: the default 1e-3 suits unit-mass histograms, but on data
        whose rows differ by less than that, only one empty cluster per pass can be
        restarted and the rest are retired at once. ``"auto"`` scales the threshold
        with the data, to 1e-3 times the mean half-L1 distance of the rows from their
        coordinate-wise mean, so rescaling ``X`` leaves the fit unchanged; and an empty
        cluster that finds no restart row then spends one attempt and waits for the next
        pass, rather than being retired at once.
    mean_subsample : int or None
        If set, each cluster's update uses at most this many members, sampled without
        replacement by a generator seeded with ``seed + iteration * 1000 + cluster``.
    batch_size : int or None
        Rows per assignment batch. None puts all rows in one batch.
    n_jobs : int or None
        Workers. None means 1, which runs serially in-process for any backend; -1 means
        all cores.
    backend : {"processes", "threads", "serial"}
        ``"processes"`` needs picklable, importable callables. ``"threads"`` suits
        callables that release the GIL (most numpy-heavy code).
    validate : callable or None
        Called as ``validate(X)`` by ``fit``, ``predict`` and ``transform``; it should
        raise ``ValueError`` for inputs the geometry cannot handle.
    center_shift : callable ``center_shift(new, old) -> ndarray (k,)`` or None
        Per-cluster center movement. None uses ``distance(new[j], old[j])``.
    inertia_rtol : float or None
        Warn once per fit if inertia rises between consecutive Lloyd iterations by more
        than this relative amount: for a consistent distance/mean pair it cannot. None
        disables the check, as the Sinkhorn preset does (its barycenter minimises the
        regularised objective, not the transport cost the distance reports). The check
        is also skipped when ``mean_subsample`` is set, since subsampled updates are
        noisy by design.
    reuse : bool
        Skip work whose result is already known; results are unchanged. A cluster whose
        members did not change since its center was computed keeps that center instead of
        calling ``mean`` again (not with ``mean_subsample``), and the assignment
        re-evaluates ``distance`` only against centers that changed since the last pass,
        starting from the columns k-means++ computed. Assumes ``distance`` and ``mean`` are
        deterministic and ``mean`` depends only on the members; a mean that iterates from
        ``init`` (the Karcher mean) is then reproduced to its own tolerance. Costs one
        n x n_clusters float array. False re-evaluates everything, as the research code did.
    bounds : {None, "sqrt-metric"}
        ``"sqrt-metric"`` declares that ``sqrt(distance)`` is a metric (true for the
        squared Euclidean, affine-invariant, log-Euclidean and chordal presets; false for
        Sinkhorn) and prunes the assignment with Elkan's triangle-inequality bounds, which
        skips (point, center) pairs that cannot win. Labels are unchanged; it pays off when
        each evaluation is expensive. ``fit`` spot-checks the metric property on a few rows
        and raises ``ValueError`` if it fails.
    random_state : int, numpy.random.Generator or None
    verbose : bool

    Attributes
    ----------
    labels_, cluster_centers_, inertia_, n_iter_, converged_
    inertia_history_ : list of float, one per iteration, from its assignment pass
    center_shift_history_ : list of float, ``max_k center_shift``, from iteration 2 on
    n_reseeds_, n_retired_clusters_, cluster_sizes_, empty_clusters_
    n_distance_solves_, n_mean_solves_, n_solves_, n_unconverged_
    fit_time_seconds_, init_time_seconds_, n_features_in_
    """

    def __init__(
        self,
        n_clusters,
        distance,
        mean,
        *,
        init="k-means++",
        n_init=1,
        max_iter=20,
        center_tol=1e-3,
        center_patience=3,
        reseed_empty=True,
        reseed_max_attempts=2,
        reseed_min_separation=1e-3,
        mean_subsample=None,
        batch_size=32,
        n_jobs=None,
        backend="processes",
        validate=None,
        center_shift=None,
        inertia_rtol=1e-6,
        reuse=True,
        bounds=None,
        random_state=None,
        verbose=False,
    ):
        self.n_clusters = n_clusters
        self.distance = distance
        self.mean = mean
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.center_tol = center_tol
        self.center_patience = center_patience
        self.reseed_empty = reseed_empty
        self.reseed_max_attempts = reseed_max_attempts
        self.reseed_min_separation = reseed_min_separation
        self.mean_subsample = mean_subsample
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        self.backend = backend
        self.validate = validate
        self.center_shift = center_shift
        self.inertia_rtol = inertia_rtol
        self.reuse = reuse
        self.bounds = bounds
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ validation

    def _check_params(self, n_samples):
        def _int(name, low):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < low:
                raise ValueError(f"{name} must be an int >= {low}, got {value!r}")

        _int("n_clusters", 1)
        _int("n_init", 1)
        _int("max_iter", 1)
        _int("center_patience", 1)
        _int("reseed_max_attempts", 0)
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_samples={n_samples} should be >= n_clusters={self.n_clusters}."
            )
        for name in ("distance", "mean"):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable, got {getattr(self, name)!r}")
        for name in ("validate", "center_shift"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None, got {value!r}")
        if self.mean_subsample is not None:
            _int("mean_subsample", 1)
        if self.batch_size is not None:
            _int("batch_size", 1)
        for name in ("center_tol", "reseed_min_separation", "inertia_rtol"):
            value = getattr(self, name)
            if name == "inertia_rtol" and value is None:
                continue
            if name == "reseed_min_separation" and isinstance(value, str):
                if value != "auto":
                    raise ValueError(
                        f"reseed_min_separation must be a float >= 0 or 'auto', got {value!r}"
                    )
                continue
            if not isinstance(value, numbers.Real) or value < 0:
                raise ValueError(f"{name} must be a float >= 0, got {value!r}")
        if not isinstance(self.reuse, (bool, np.bool_)):
            raise ValueError(f"reuse must be a bool, got {self.reuse!r}")
        if self.bounds not in BOUNDS:
            raise ValueError(f"bounds must be one of {BOUNDS}, got {self.bounds!r}")
        if isinstance(self.init, str) and self.init not in INIT_STRINGS:
            raise ValueError(f"init must be one of {INIT_STRINGS}, an array or a callable; got {self.init!r}")
        resolve_n_jobs(self.n_jobs)

    def _check_X(self, X, reset):
        X = validate_data(self, X, reset=reset, allow_nd=True, dtype=np.float64,
                          ensure_all_finite=False)
        if reset:
            self._point_shape = X.shape[1:]
        elif X.shape[1:] != self._point_shape:
            raise ValueError(
                f"X has points of shape {X.shape[1:]}, but {type(self).__name__} was fitted "
                f"on points of shape {self._point_shape}."
            )
        if self.validate is not None:
            self.validate(X)
        # Geometry-agnostic: a NaN cost makes argmin assign arbitrarily, the cluster's
        # mean turns NaN, and from then on that center can win every sample while the
        # fit looks like ordinary slow convergence.
        finite = np.isfinite(X).reshape(len(X), -1).all(axis=1)
        if not finite.all():
            raise ValueError(
                f"Input X contains NaN or infinity in {int((~finite).sum())} of {len(X)} rows."
            )
        return X

    def _state(self):
        return {"distance": self.distance, "mean": self.mean}

    def _executor(self):
        return Executor(self.backend, self.n_jobs, self._state())

    def _batches(self, n_samples):
        size = n_samples if self.batch_size is None else int(self.batch_size)
        return [slice(start, start + size) for start in range(0, n_samples, size)]

    # ------------------------------------------------------------------ fit

    def fit(self, X, y=None):
        """Cluster X, an array of shape (n_samples, ...)."""
        X = self._check_X(X, reset=True)
        self._check_params(len(X))
        seed = _resolve_seed(self.random_state)
        seeds = [seed]
        if self.n_init > 1:
            extra = np.random.default_rng(seed).integers(0, 2**31 - 1, size=self.n_init - 1)
            seeds += [int(s) for s in extra]

        start = time.perf_counter()
        best = None
        n_solves = n_unconverged = n_check = 0
        with self._executor() as executor:
            if self.bounds is not None:
                with Captured() as cap:
                    n_check = _assign.check_sqrt_metric(self.distance, X, seed)
                reemit(cap.others)
            for run_seed in seeds:
                run = self._fit_once(X, run_seed, executor)
                n_solves += run["n_distance_solves_"] + run["n_mean_solves_"]
                n_unconverged += run["n_unconverged_"]
                if best is None or run["inertia_"] < best["inertia_"]:
                    best = run
        best["n_distance_solves_"] += n_check
        best["n_solves_"] += n_check
        n_solves += n_check
        inertia_rose = best.pop("_inertia_rose")
        for name, value in best.items():
            setattr(self, name, value)
        self.fit_time_seconds_ = float(time.perf_counter() - start)

        if n_unconverged:
            warnings.warn(
                f"{n_unconverged:,} of {n_solves:,} solves did not converge during fit; "
                "their last iterates were used.",
                ConvergenceWarning,
                stacklevel=2,
            )
        if self.empty_clusters_:
            warnings.warn(
                f"{len(self.empty_clusters_)} of {self.n_clusters} clusters hold no samples "
                f"(clusters {self.empty_clusters_}); their centers are not fitted to any data. "
                f"{self.n_retired_clusters_} cluster(s) were retired after "
                f"{self.reseed_max_attempts} restart(s) each; n_clusters may exceed what the "
                "data supports.",
                UserWarning,
                stacklevel=2,
            )
        if inertia_rose:
            warnings.warn(
                "inertia rose between Lloyd iterations. Either mean does not minimise the "
                "summed distance loss (an inconsistent distance/mean pair; check that "
                "distance returns the loss term, e.g. a squared distance), or the mean is "
                "only approximate. Set inertia_rtol=None to silence this check.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _fit_once(self, X, seed, executor):
        n_samples = len(X)
        k = self.n_clusters
        batches = self._batches(n_samples)
        chunksize = assign_chunksize(n_samples, batches[0].stop - batches[0].start,
                                     executor.n_workers)
        counts = {"dist": 0, "dist_unconv": 0, "mean": 0, "mean_unconv": 0}
        args = (X, self.batch_size, executor, chunksize, counts)
        if self.bounds == "sqrt-metric":
            assign = _assign.Elkan(*args, k)
        elif self.reuse:
            assign = _assign.Cached(*args, k)
        else:
            assign = _assign.BruteForce(*args)
        # Skip the update of a cluster whose members are those its center was computed
        # from. With a subsample, the same members still give a different center.
        skip_refits = self.reuse and self.mean_subsample is None

        init_start = time.perf_counter()
        centers, n_init_solves, n_init_warn, init_columns = initial_centers(
            self.init, X, k, seed, executor, batches
        )
        counts["dist"] += n_init_solves
        counts["dist_unconv"] += n_init_warn
        if self.reuse:
            assign.seed(init_columns, centers)
        init_time = time.perf_counter() - init_start

        center_scores = []
        inertia_history = []
        reseeded_passes = []
        streak = 0
        prev = centers.copy()
        n_reseeds = 0
        # Per-cluster restart budget. A cluster that keeps emptying is telling us the
        # data does not support this k; restarting it forever resets the patience streak
        # every pass, so the fit could never converge.
        attempts = np.zeros(k, dtype=np.int64)
        retired = set()
        seeded_rows = set()
        # fitted[i] is row i's label in the assignment the centers were last updated from;
        # from_mean[j] says center j is mean() of exactly those members (not an initial
        # center, a reseed, or an empty cluster's frozen center).
        fitted = None
        from_mean = np.zeros(k, dtype=bool)
        it = 0
        auto_separation = isinstance(self.reseed_min_separation, str)
        if auto_separation:
            spread = np.abs(X - X.mean(axis=0)).reshape(n_samples, -1).sum(axis=1)
            min_separation = 1e-3 * 0.5 * float(spread.mean())
        else:
            min_separation = self.reseed_min_separation

        while streak < self.center_patience and it < self.max_iter:
            labels, costs = assign(centers)
            inertia_history.append(float(costs.sum()))

            keep = np.zeros(k, dtype=bool)
            if skip_refits and fitted is not None:
                diff = labels != fitted
                changed = np.zeros(k, dtype=bool)
                changed[labels[diff]] = True
                changed[fitted[diff]] = True
                keep = from_mean & ~changed
            # Each task gets only its own cluster's rows, in their original order (what
            # the subsample indexes into), plus that cluster's previous center, which an
            # empty cluster keeps.
            todo = np.flatnonzero(~keep)
            tasks = [
                (X[labels == j], centers[j], j, it, seed, self.mean_subsample)
                for j in todo
            ]
            results, n_warn = executor.map(_tasks.mean_task, tasks, chunksize=1)
            counts["mean_unconv"] += n_warn
            sizes = np.bincount(labels, minlength=k)
            empty = [int(j) for j in np.flatnonzero(sizes == 0)]
            centers = centers.copy()
            for j, (center, size) in zip(todo, results):
                centers[j] = center
                counts["mean"] += int(size > 0)
            fitted = labels
            from_mean = sizes > 0

            # Restart each empty cluster at the mean of a badly fitted sample, and reset
            # the patience streak so the restarted center gets to settle. The restart is
            # mean({row}), not the row itself, so every center is the same kind of object
            # on every pass, including the last.
            reseeded = False
            for j in empty:
                if attempts[j] >= self.reseed_max_attempts:
                    retired.add(j)
            to_reseed = [j for j in empty if j not in retired]
            if self.reseed_empty and to_reseed:
                # costs rank rows against the PREVIOUS centers, which the update above
                # has replaced: good enough to shortlist, not to decide. Re-score the
                # shortlist against the current centers, through the executor like every
                # other solve, so the pick cannot depend on the backend.
                shortlist = min(n_samples, 10 * len(to_reseed))
                candidates = np.argsort(costs)[::-1][:shortlist]
                _, fresh_costs = assign.score(centers, rows=candidates)
                picks = _pick_reseed_rows(fresh_costs, candidates, seeded_rows,
                                          len(to_reseed), min_separation, X)
                # it + max_iter keeps the task's generator seed distinct from the update
                # task this iteration already ran for the same cluster.
                seed_tasks = [
                    (X[idx : idx + 1], centers[j], j, it + self.max_iter, seed,
                     self.mean_subsample)
                    for j, idx in zip(to_reseed, picks)
                ]
                # Not counted as solves: a one-point mean is a closed form for any
                # consistent pair. n_reseeds_ records these.
                seed_results, _ = executor.map(_tasks.mean_task, seed_tasks, chunksize=1)
                for j, idx, (center, _) in zip(to_reseed, picks, seed_results):
                    centers[j] = center
                    from_mean[j] = False
                    seeded_rows.add(idx)
                    attempts[j] += 1
                n_reseeds += len(picks)
                reseeded = bool(picks)
                # The shortlist can run out of distinct unused rows before every empty
                # cluster is filled. Retire the rest rather than seed duplicates; under
                # "auto", count it as a spent attempt and let them retry next pass.
                if auto_separation:
                    for j in to_reseed[len(picks):]:
                        attempts[j] += 1
                else:
                    retired.update(to_reseed[len(picks):])
            reseeded_passes.append(reseeded)

            if it > 0:
                score = float(np.max(self._center_shift(centers, prev)))
                if reseeded:
                    streak = 0
                else:
                    streak = streak + 1 if score < self.center_tol else 0
                center_scores.append(score)
            elif reseeded:
                streak = 0

            prev = centers.copy()
            if self.verbose:
                shift = f"{center_scores[-1]:.3g}" if center_scores else "n/a"
                print(f"[GeoLloyd] iteration {it + 1}/{self.max_iter}: "
                      f"inertia {inertia_history[-1]:.6g}, center shift {shift}, "
                      f"empty {len(empty)}, reseeded {reseeded}")
            it += 1

        # The loop's labels come from the assignment BEFORE the last update (and any
        # reseed), so relabel against the centers actually returned.
        labels, costs = assign(centers)
        inertia = float(costs.sum())
        sizes = np.bincount(labels, minlength=k)
        return {
            "labels_": labels,
            "cluster_centers_": centers,
            "inertia_": inertia,
            "n_iter_": int(it),
            "converged_": bool(streak >= self.center_patience),
            "inertia_history_": inertia_history,
            "center_shift_history_": center_scores,
            "n_reseeds_": int(n_reseeds),
            "n_retired_clusters_": int(len(retired)),
            "cluster_sizes_": sizes,
            "empty_clusters_": [int(j) for j in np.flatnonzero(sizes == 0)],
            "n_distance_solves_": int(counts["dist"]),
            "n_mean_solves_": int(counts["mean"]),
            "n_solves_": int(counts["dist"] + counts["mean"]),
            "n_unconverged_": int(counts["dist_unconv"] + counts["mean_unconv"]),
            "init_time_seconds_": float(init_time),
            "_inertia_rose": (
                self.inertia_rtol is not None and self.mean_subsample is None
                and _inertia_rose(inertia_history + [inertia], reseeded_passes + [False],
                                  self.inertia_rtol)
            ),
        }

    def _center_shift(self, new, old):
        """Per-cluster movement, computed in the calling process (k evaluations)."""
        with Captured() as cap:
            if self.center_shift is not None:
                shift = self.center_shift(new, old)
            else:
                shift = [
                    float(np.asarray(self.distance(new[j : j + 1], old[j : j + 1])).ravel()[0])
                    for j in range(len(new))
                ]
        reemit(cap.others)
        shift = np.asarray(shift, dtype=np.float64)
        if shift.shape != (len(new),):
            raise ValueError(f"center_shift must return shape ({len(new)},); got {shift.shape}")
        return shift

    # ------------------------------------------------------------------ inference

    def transform(self, X):
        """The ``distance`` loss of every point to every center, shape (n_samples, k)."""
        check_is_fitted(self, "cluster_centers_")
        X = self._check_X(X, reset=False)
        with self._executor() as executor:
            tasks = [(X[s], self.cluster_centers_) for s in self._batches(len(X))]
            chunksize = assign_chunksize(len(X), tasks[0][0].shape[0], executor.n_workers)
            results, n_warn = executor.map(_tasks.distance_task, tasks, chunksize=chunksize)
        if n_warn:
            n_solves = len(X) * len(self.cluster_centers_)
            warnings.warn(
                f"{n_warn:,} of {n_solves:,} solves did not converge during transform; "
                "their last iterates were used.",
                ConvergenceWarning,
                stacklevel=2,
            )
        return np.concatenate(results)

    def predict(self, X):
        """Index of the nearest center (lowest ``distance`` loss) for each point."""
        return np.argmin(self.transform(X), axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = False
        return tags


def _pick_reseed_rows(fresh_costs, candidates, used, n_wanted, min_separation, X):
    """Choose up to ``n_wanted`` distinct, unused rows to restart empty clusters at.

    Ranked by ``fresh_costs`` (the candidates' cost under the current centers), worst
    first. Rows already used as a seed are skipped, so a persistent outlier is not
    re-picked every iteration, and a row is accepted only if its half-L1 distance to
    every row already accepted exceeds ``min_separation``, so two empty clusters are
    never restarted at the same point.
    """
    chosen = []
    for pos in np.argsort(fresh_costs)[::-1]:
        if len(chosen) == n_wanted:
            break
        idx = int(candidates[pos])
        if idx in used:
            continue
        row = X[idx]
        if any(0.5 * np.abs(row - X[j]).sum() <= min_separation for j in chosen):
            continue
        chosen.append(idx)
    return chosen


def _inertia_rose(history, reseeded, rtol):
    """True if inertia rose between consecutive assignment passes.

    A pass right after a reseed is skipped: a restart moves a center outside the mean
    step, so it is not a Lloyd decrease.
    """
    for i in range(1, len(history)):
        if reseeded[i - 1]:
            continue
        before, after = history[i - 1], history[i]
        if after - before > rtol * max(abs(before), np.finfo(float).tiny):
            return True
    return False


def _resolve_seed(random_state):
    """Reduce ``random_state`` to one non-negative int seed per fit."""
    if random_state is None:
        return int(np.random.SeedSequence().generate_state(1)[0] >> 1)
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    if isinstance(random_state, numbers.Integral) and not isinstance(random_state, bool):
        if random_state < 0:
            raise ValueError(f"random_state must be non-negative, got {random_state}")
        return int(random_state)
    raise ValueError(
        f"random_state must be an int, a numpy Generator or None; got {random_state!r}"
    )
