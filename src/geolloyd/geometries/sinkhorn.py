"""Entropic optimal transport between histograms (needs POT: ``pip install geolloyd[ot]``).

The distance is the entropic OT cost ``ot.sinkhorn2`` and the mean the entropic
barycenter ``ot.barycenter``, called with the research code's arguments. The pair
is only approximately consistent: the barycenter minimises the regularised objective,
``sinkhorn2`` returns the transport cost, and ``d(x, x) > 0``. That self-distance bias
is why the preset measures center movement with exact OT (``ot.emd2``) instead.

The ``sinkhorn_log`` barycenter runs POT's iteration in a vectorised copy,
:func:`_log_barycenter`, which stops on the same iteration and agrees to round-off;
POT itself loops over the members in Python on every iteration.

``sinkhorn(..., batched=True)`` swaps the per-row ``sinkhorn2`` loop for
:class:`BatchedSinkhornDistance`, which solves every (row, center) pair together and
returns the same cost; see its docstring.
"""
import warnings
from contextlib import contextmanager

import numpy as np

from .._warnings import ConvergenceWarning

# Default convergence threshold on max_k emd2(old_k, new_k), derived rather than tuned
# in the research code. For a centroid change d with sum(d) = 0, d has at least two
# non-zeros, so ||d||_1 >= sqrt(2) ||d||_2, and moving that mass costs at least the
# smallest off-diagonal cost c_min:
#     emd2 >= c_min * ||d||_1 / 2 >= (c_min / sqrt(2)) * ||d||_2.
# On the normalised 6x7 Euclidean grid (c_min = 0.12804) emd2 < 9.05e-5 implies an L2
# movement below 1e-3. For another cost, 1e-3 * c_min / sqrt(2) is the matching value.
CENTER_TOL = 9e-5

# Largest cost.max() / reg the batched (plain, not log-domain) distance accepts. Plain
# Sinkhorn works with K = exp(-C / reg) and scalings of up to about 1 / min(K), so it
# breaks once exp(-ratio) nears the float64 underflow at exp(-709). On the 6x7 grid it
# matched the log-domain solver to 1e-13 up to a ratio of 700 and overflowed at 1000;
# 500 leaves headroom. Past the guard a numerical failure still raises, never corrupts.
#
# The same ratio bounds where the sinkhorn_log barycenter runs vectorised. That iteration
# keeps log-domain potentials and shifts each column by its max before multiplying by K,
# so the largest term is at least exp(-ratio) relative to the shift whatever the size of
# the potentials: at a ratio of 500 on the 6x7 grid their column spread reached 500, and
# the result matched POT to 3e-14 after the same 1461 iterations. Above the guard POT's
# own loop is used.
BATCHED_MAX_RATIO = 500.0

# Balanced OT compares probability distributions: rows of X must sum to 1 to within
# this (absolute). Loose enough for float32-normalised histograms with many bins.
MASS_TOL = 1e-5


def _require_ot():
    try:
        import ot
    except ImportError as exc:
        raise ImportError(
            "geolloyd.geometries.sinkhorn needs the POT package. Install it with "
            "pip install 'geolloyd[ot]'."
        ) from exc
    return ot


@contextmanager
def _solver_warnings():
    """Escalate solver warnings to errors, except hitting the iteration cap.

    Numerical failures (overflow, divide-by-zero, NaN: RuntimeWarning) and any
    other solver UserWarning still raise. A Sinkhorn or barycenter solve that
    reaches numItermax is different: POT returns its last iterate, which is a
    usable approximation, and one such solve used to kill a whole experiment job.
    So those warnings are recorded instead; the yielded list holds them, and the
    caller passes it to _count_unconverged.

    The yielded list is NOT only non-convergence warnings -- see _count_unconverged.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", UserWarning)
        # filterwarnings prepends, so this rule takes precedence over the line above.
        warnings.filterwarnings("always", message=".*did not converge.*", category=UserWarning)
        yield caught


def _count_unconverged(caught):
    """How many of the recorded warnings are actually non-convergence warnings.

    ``catch_warnings(record=True)`` installs a catch-all "always" filter on entry,
    and _solver_warnings only adds rules for RuntimeWarning and UserWarning. Any
    OTHER category -- a DeprecationWarning from numpy or POT, say -- therefore falls
    through to that catch-all and lands in ``caught`` as well. ``len(caught)`` is
    consequently "every warning that was not escalated", not "non-converged solves".
    """
    return sum(
        1 for w in caught
        if issubclass(w.category, UserWarning) and "did not converge" in str(w.message)
    )


def _emit(n_unconverged, what):
    for _ in range(n_unconverged):
        warnings.warn(f"{what} hit its iteration cap; using the last iterate.",
                      ConvergenceWarning, stacklevel=3)


class _SinkhornBase:
    def __init__(self, cost, reg, method, num_iter, stop_thr):
        self.cost = cost
        self.reg = reg
        self.method = method
        self.num_iter = num_iter
        self.stop_thr = stop_thr

    def __repr__(self):
        return (f"{type(self).__name__}(cost=<{self.cost.shape[0]}x{self.cost.shape[1]}>, "
                f"reg={self.reg}, method={self.method!r}, num_iter={self.num_iter}, "
                f"stop_thr={self.stop_thr})")


class SinkhornDistance(_SinkhornBase):
    """Entropic OT cost of each histogram to every center (one ``sinkhorn2`` per row).

    With ``method="sinkhorn_log"``, one call solves one problem per center and each
    sub-solve warns on its own, so the number of ConvergenceWarnings emitted is the
    exact number of capped solves. The vectorised methods warn once per call.
    """

    def __call__(self, X, centers):
        ot = _require_ot()
        centers = np.asarray(centers)
        # POT's sinkhorn_log fails on a single-column b (it builds its warm-start list
        # only for more than one histogram), so a lone center is solved as a duplicated
        # pair; sinkhorn_log solves the columns separately, so column 0 is unchanged.
        single = centers.shape[0] == 1
        targets = np.vstack([centers, centers]) if single else centers
        out = np.empty((len(X), centers.shape[0]), dtype=np.float64)
        n_unconverged = 0
        for i, h in enumerate(X):
            with _solver_warnings() as caught:
                costs = ot.sinkhorn2(
                    h,
                    targets.T,
                    M=self.cost,
                    reg=self.reg,
                    method=self.method,
                    numItermax=self.num_iter,
                    stopThr=self.stop_thr,
                    warn=True,
                )
            n = _count_unconverged(caught)
            if single:
                costs, n = costs[:1], n // 2
            out[i] = costs
            n_unconverged += n
        _emit(n_unconverged, "a Sinkhorn solve")
        return out


class BatchedSinkhornDistance(_SinkhornBase):
    """Entropic OT cost of each histogram to every center, all pairs solved together.

    Every problem in a fit shares the cost matrix, hence the Gibbs kernel
    ``K = exp(-C / reg)``, so all ``len(X) * k`` problems advance together and an
    iteration is two matrix products against ``K``. The iteration is POT's
    ``sinkhorn_knopp`` (v then u, the b-marginal error checked every 10 iterations)
    and the result is the same transport cost ``sinkhorn2`` returns, but each problem
    stops on its own. That keeps a row's cost independent of which rows share its
    batch, up to BLAS round-off, which the engine relies on when it reuses columns
    and scores row subsets.

    It is plain, not log-domain, Sinkhorn: ``method`` is ignored, and the preset
    refuses a ``cost.max() / reg`` large enough to underflow ``K``. One
    ConvergenceWarning is emitted per problem still running at ``num_iter``.
    """

    CHECK_EVERY = 10

    def __init__(self, cost, reg, method, num_iter, stop_thr):
        super().__init__(cost, reg, method, num_iter, stop_thr)
        self.K = np.exp(-cost / reg)
        self.KC = self.K * cost

    def __call__(self, X, centers):
        X = np.asarray(X, dtype=np.float64)
        centers = np.asarray(centers, dtype=np.float64)
        B, n = X.shape
        k = centers.shape[0]
        # Problem p = i * k + j pairs row i with center j.
        a = np.repeat(X, k, axis=0)
        b = np.tile(centers, (B, 1))
        u = np.full_like(a, 1.0 / n)
        v = np.full_like(b, 1.0 / n)
        # Working copies hold only the problems still running; a problem's scalings
        # are written back to u, v when it converges, or at the cap.
        idx = np.arange(B * k)
        ua, va, aa, ba = u, v, a, b
        K, KT = self.K, self.K.T
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                for it in range(self.num_iter):
                    va = ba / (ua @ K)
                    # a / (K v), not POT's (K / a) v: a zero bin gives u = 0, not 1/0.
                    ua = aa / (va @ KT)
                    if it % self.CHECK_EVERY == 0:
                        err = np.linalg.norm(va * (ua @ K) - ba, axis=1)
                        done = err < self.stop_thr
                        if done.any():
                            u[idx[done]], v[idx[done]] = ua[done], va[done]
                            keep = ~done
                            idx, ua, va, aa, ba = idx[keep], ua[keep], va[keep], aa[keep], ba[keep]
                            if idx.size == 0:
                                break
        except FloatingPointError as exc:
            raise FloatingPointError(
                f"batched Sinkhorn hit a numerical error ({exc}) with "
                f"cost.max() / reg = {self.cost.max() / self.reg:.3g}. Use a larger reg, "
                "or batched=False for the log-domain solver."
            ) from None
        u[idx], v[idx] = ua, va
        out = ((u @ self.KC) * v).sum(axis=1).reshape(B, k)  # <P, C>, P = diag(u) K diag(v)
        _emit(int(idx.size), "a Sinkhorn solve")
        return out


def _log_barycenter(A, K, weights, num_iter, stop_thr, floor=1e-16):
    """POT's ``_barycenter_sinkhorn_log`` iteration, vectorised over the histograms.

    ``A`` holds one histogram per column and ``K = exp(-C / reg)``. POT computes, for
    each column k in a Python loop, ``logsumexp_j(-C_ij / reg + G_jk)``; here every column
    is shifted by its max m_k and the sum becomes one product with K:
    ``m_k + log((K @ exp(G - m))_ik)``. The update order, the error (checked when
    ``ii % 10 == 1``, before G is updated) and the floor added before the log (1e-16, as
    in POT 0.9.7; 0.9.4 used 1e-15) are POT's, so it stops on the same iteration.

    Returns ``(barycenter, ii, converged)``, with ``ii`` POT's 0-based ``niter``; at the
    cap the last iterate is returned. Needs ``K`` without underflow (see
    ``BATCHED_MAX_RATIO``); ``exp(G - m)`` underflowing is harmless.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[1]
    if weights is None:
        w = np.full(n, 1.0 / n)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {w.shape}")
    logA = np.log(A + floor)
    G = np.zeros_like(logA)
    KT = K.T
    for ii in range(num_iter):
        m = G.max(axis=0)
        F = logA - (m + np.log(K @ np.exp(G - m)))
        m2 = F.max(axis=0)
        log_KU = m2 + np.log(KT @ np.exp(F - m2))
        log_bar = log_KU @ w
        if ii % 10 == 1:
            err = np.exp(G + log_KU).std(axis=1).sum()
            if err < stop_thr:
                return np.exp(log_bar), ii, True
        G = log_bar[:, None] - log_KU
    return np.exp(log_bar), ii, False


class SinkhornBarycenter(_SinkhornBase):
    """Entropic Wasserstein barycenter (``ot.barycenter``). ``init`` is ignored: POT's
    barycenter has no warm start.

    With ``method="sinkhorn_log"`` and ``cost.max() / reg <= BATCHED_MAX_RATIO`` (see
    :attr:`vectorized`) it runs :func:`_log_barycenter`, POT's iteration without the
    per-histogram Python loop; otherwise it calls POT.
    """

    @property
    def vectorized(self):
        """Whether calls run :func:`_log_barycenter` rather than ``ot.barycenter``."""
        return (self.method.lower() == "sinkhorn_log"
                and float(self.cost.max()) / self.reg <= BATCHED_MAX_RATIO)

    def __call__(self, X, weights=None, init=None):
        X = np.asarray(X)
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            weights = weights / weights.sum()
        if self.vectorized:
            bary, converged = self._vectorized(X, weights)
            _emit(int(not converged), "a barycenter solve")
            return bary
        ot = _require_ot()
        with _solver_warnings() as caught:
            bary = ot.barycenter(
                X.T,
                M=self.cost,
                reg=self.reg,
                method=self.method,
                numItermax=self.num_iter,
                stopThr=self.stop_thr,
                warn=True,
                weights=weights,
            ).reshape(X.shape[1])
        _emit(_count_unconverged(caught), "a barycenter solve")
        return bary

    def _vectorized(self, X, weights):
        # Numerical failures raise here, as with POT under _solver_warnings, but through
        # errstate: catch_warnings is process-global, so it would race under threads.
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                bary, _, converged = _log_barycenter(X.T, np.exp(-self.cost / self.reg),
                                                     weights, self.num_iter, self.stop_thr)
        except FloatingPointError as exc:
            raise FloatingPointError(
                f"the sinkhorn_log barycenter hit a numerical error ({exc}) with "
                f"cost.max() / reg = {self.cost.max() / self.reg:.3g}. Use a larger reg."
            ) from None
        return bary, converged


class EMDShift:
    """Per-cluster center movement as exact OT, ``ot.emd2(old/Σold, new/Σnew, C)``.

    Not the entropic cost the assignment uses: its bias puts a floor under
    ``W_reg(c, c)``, so no threshold near the convergence scale could ever be met. The
    renormalisation is there because ``emd2`` needs equal masses and a barycenter sums
    to 1 only to float tolerance.
    """

    def __init__(self, cost):
        self.cost = cost

    def __call__(self, new, old):
        ot = _require_ot()
        return np.array([
            float(ot.emd2(prev / prev.sum(), cur / cur.sum(), self.cost))
            for prev, cur in zip(old, new)
        ])

    def __repr__(self):
        return f"EMDShift(cost=<{self.cost.shape[0]}x{self.cost.shape[1]}>)"


class ValidateHistograms:
    """2-D, finite, nonnegative rows with positive mass, and one bin per cost row.

    Unless ``allow_zero_bins``, every bin must also be positive: the per-row distance
    takes the log (or, with ``method="sinkhorn"``, the reciprocal) of every bin, so a
    zero bin fails mid-fit. The batched distance and the barycenters handle zeros.

    With ``unit_mass``, every row must also sum to 1 to within ``MASS_TOL``. Balanced
    Sinkhorn between rows of unequal mass never converges, its cost grows with the mass,
    and the barycenter keeps the members' mass, so clusters would follow total mass
    rather than shape. The rows are checked, not rescaled: data that passes is used
    exactly as given.
    """

    def __init__(self, n_bins, allow_zero_bins=False, unit_mass=False):
        self.n_bins = n_bins
        self.allow_zero_bins = allow_zero_bins
        self.unit_mass = unit_mass

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must have shape (n_samples, n_bins); got {X.shape}")
        if X.shape[1] != self.n_bins:
            raise ValueError(
                f"X has {X.shape[1]} bins but the geometry has {self.n_bins}"
            )
        finite = np.isfinite(X).all(axis=1)
        if not finite.all():
            # np.log(nan) emits no warning, so nothing escalates: sinkhorn2 returns NaN
            # costs and the fit collapses silently. Refuse it here.
            raise ValueError(
                f"X contains NaN or infinity in {int((~finite).sum())} of {X.shape[0]} rows; "
                "OT would propagate them silently into every center."
            )
        if (X < 0).any():
            raise ValueError("histograms must be nonnegative")
        mass = X.sum(axis=1)
        if not (mass > 0).all():
            raise ValueError(
                f"{int((mass <= 0).sum())} of {X.shape[0]} rows have non-positive total mass; "
                "balanced OT needs a positive marginal. Drop those rows first."
            )
        if self.unit_mass:
            off = np.flatnonzero(np.abs(mass - 1.0) > MASS_TOL)
            if len(off):
                raise ValueError(
                    f"{len(off)} of {X.shape[0]} rows do not sum to 1 (row {off[0]} sums to "
                    f"{mass[off[0]]:.6g}); balanced OT compares probability distributions. "
                    "Normalise first: X = X / X.sum(axis=1, keepdims=True)"
                )
        if not self.allow_zero_bins:
            zero = (X == 0).any(axis=1)
            if zero.any():
                raise ValueError(
                    f"{int(zero.sum())} of {X.shape[0]} rows have a zero bin, which the "
                    "per-row Sinkhorn distance cannot take (it uses the log of every bin). "
                    "Add a small floor and renormalise, e.g. X = (X + 1e-6) / (X + 1e-6)"
                    ".sum(axis=1, keepdims=True), or use sinkhorn(..., batched=True), "
                    "which accepts zero bins."
                )

    def __repr__(self):
        return (f"ValidateHistograms(n_bins={self.n_bins}, "
                f"allow_zero_bins={self.allow_zero_bins}, unit_mass={self.unit_mass})")


def sinkhorn(cost, reg=0.1, method="sinkhorn_log", num_iter=3000, stop_thr=1e-7,
             batched=False):
    """Entropic-OT k-means on histograms: ``GeoLloyd(k, **sinkhorn(cost=C))``.

    Parameters
    ----------
    cost : ndarray of shape (n_bins, n_bins)
        Ground cost between bins. Required: there is no safe default, because a 1-D cost
        on flattened 2-D histograms silently gives meaningless clusters. See
        :func:`geolloyd.geometries.cost.grid_cost_matrix`.
    reg : float
        Entropic regularisation.
    method, num_iter, stop_thr
        Passed to POT as ``method``, ``numItermax`` and ``stopThr``. With
        ``method="sinkhorn_log"`` and ``cost.max() / reg <= BATCHED_MAX_RATIO`` the
        barycenter runs POT's iteration vectorised instead (same stopping rule, same
        result to round-off); see :class:`SinkhornBarycenter`. ``num_iter`` must be at
        least 1.
    batched : bool
        Use :class:`BatchedSinkhornDistance`: every (row, center) pair of a batch is
        solved together with matrix products, which is orders of magnitude faster and
        returns the same cost to round-off. It is plain, not log-domain, Sinkhorn, so
        ``method`` then applies to the barycenter only, and ``cost.max() / reg`` must
        not exceed ``BATCHED_MAX_RATIO`` (500). Unlike the per-row distance it
        accepts histograms with zero bins. Pair it with a ``batch_size`` of a few hundred
        to a few thousand and ``backend="serial"`` or ``"threads"``: the default
        ``batch_size=32`` hides most of the gain, ``batch_size=None`` falls out of cache,
        and the matrix products are already multithreaded by BLAS,
        so ``"processes"`` oversubscribes the cores. With the distance batched, the
        barycenter is about half of the fit; ``method="sinkhorn"`` makes it plain
        Sinkhorn as well, 2 to 2.5x faster than the vectorised ``sinkhorn_log`` one. It
        stays finite up to the same ratio limit, but from a ratio of about 100 it can
        need more than ``num_iter``.

    Rows of ``X`` must be nonnegative and sum to 1 (to within ``MASS_TOL``; ``validate``
    checks this and does not rescale). With ``batched=False`` every
    bin must also be positive, because the per-row distance takes the log of every bin;
    ``validate`` rejects zero bins up front instead of failing mid-fit. Add a small
    floor and renormalise, or use ``batched=True``.

    Returns a dict with ``distance``, ``mean``, ``validate``, ``center_shift`` (exact
    ``emd2``), ``center_tol`` (9e-5; see ``CENTER_TOL``) and ``inertia_rtol=None``. The
    inertia diagnostic is off because the pair is only approximately consistent: the
    barycenter minimises the regularised objective, while inertia sums the transport
    cost, so inertia can rise by tens of percent at large ``reg`` (for example from
    sharp initial rows to the first, blurred barycenters) with nothing wrong.
    """
    _require_ot()
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"cost must be a square matrix, got shape {cost.shape}")
    if (cost < 0).any() or not np.isfinite(cost).all():
        raise ValueError("cost must be finite and nonnegative")
    if int(num_iter) < 1:
        raise ValueError(f"num_iter must be at least 1, got {num_iter}")
    args = (cost, float(reg), str(method), int(num_iter), float(stop_thr))
    if batched:
        ratio = float(cost.max()) / float(reg)
        if ratio > BATCHED_MAX_RATIO:
            raise ValueError(
                f"batched=True needs cost.max() / reg <= {BATCHED_MAX_RATIO:g}, got "
                f"{ratio:.3g}: plain Sinkhorn loses accuracy and then underflows as "
                "exp(-cost / reg) shrinks. Use a larger reg, rescale the cost, or "
                "batched=False for the log-domain solver."
            )
    return {
        "distance": (BatchedSinkhornDistance if batched else SinkhornDistance)(*args),
        "mean": SinkhornBarycenter(*args),
        "validate": ValidateHistograms(cost.shape[0], allow_zero_bins=bool(batched),
                                       unit_mass=True),
        "center_shift": EMDShift(cost),
        "center_tol": CENTER_TOL,
        "inertia_rtol": None,
    }
