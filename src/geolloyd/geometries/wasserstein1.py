"""Exact 1-Wasserstein distance and barycenter for 1-D histograms, from their CDFs.

On a line both halves have closed forms. With bins at increasing coordinates
z_1 < ... < z_n, gaps Δ_j = z_{j+1} − z_j and F(x)_j = Σ_{l<=j} x_l / Σ x the CDF of a
histogram x (j = 1..n−1; F(x)_n = 1 always), the exact transport cost is

    W1(x, c) = Σ_j Δ_j |F(x)_j − F(c)_j|,

the value ``ot.emd2`` gives with ``grid_cost_matrix((n,), metric="euclidean")``. The
barycenter minimising Σ_i w_i W1(x_i, b) separates over j because every Δ_j > 0: G_j is
the weighted median of the F(x_i)_j. A pointwise median of nondecreasing sequences is
nondecreasing, so G is a CDF and b = diff([0, G, 1]). It does not depend on Δ, and it is
a global minimiser, so the pair is exactly consistent: Lloyd here is k-medians on the
Δ-scaled CDF vectors, and inertia cannot rise.

When the members split evenly the median is an interval; the midpoint is used, as
``np.median`` does. That keeps G monotone (IEEE addition and halving are monotone) and the
mean deterministic, which ``reuse`` needs.

This holds on a line only. On a 2-D grid L1 between CDFs is not W1, and pointwise medians
of 2-D CDFs need not be CDFs; use :func:`geolloyd.geometries.sinkhorn` there.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .cost import _axis_coords
from .sinkhorn import ValidateHistograms


def _cdfs(X):
    """``F(x)_1..F(x)_{n-1}`` of each row, divided by the row's mass.

    Dividing the cumulative sums by their last entry keeps every value in [0, 1] and each
    row nondecreasing, exactly, in floating point.
    """
    F = np.cumsum(np.asarray(X, dtype=np.float64), axis=1)
    return F[:, :-1] / F[:, -1:]


def _weighted_median(F, w):
    """Midpoint of the interval minimising ``Σ_i w_i |F_ij − g|`` over g, per column j.

    Per column, sort and accumulate the weights: the interval runs from the first value
    whose cumulative weight reaches half the total to the first that passes it. Exact
    ties at one half are detected to within the summation round-off, so unit weights
    give ``np.median`` and a zero-weight member is never picked.
    """
    order = np.argsort(F, axis=0, kind="stable")
    Fs = np.take_along_axis(F, order, axis=0)
    cw = np.cumsum(w[order], axis=0)
    half = 0.5 * cw[-1]
    tol = 2 * len(w) * np.finfo(np.float64).eps * cw[-1]
    lo = (cw < half - tol).sum(axis=0)
    hi = (cw <= half + tol).sum(axis=0)
    cols = np.arange(F.shape[1])
    return 0.5 * (Fs[lo, cols] + Fs[hi, cols])


class Wasserstein1Distance:
    """Exact W1 between each histogram and every center: Δ-weighted L1 between CDFs."""

    def __init__(self, delta):
        self.delta = np.asarray(delta, dtype=np.float64)

    def __call__(self, X, centers):
        # Δ > 0, so Σ_j Δ_j |a_j − b_j| is the L1 distance between Δa and Δb.
        return cdist(_cdfs(X) * self.delta, _cdfs(centers) * self.delta, "cityblock")

    def __repr__(self):
        return f"Wasserstein1Distance(n_bins={self.delta.size + 1})"


class Wasserstein1Barycenter:
    """Exact W1 barycenter: the pointwise (weighted) median of the members' CDFs.

    ``init`` is ignored. The result sums to 1 to round-off; a bin is clipped at 0 only to
    absorb a one-ulp overshoot of the weighted median.
    """

    def __call__(self, X, weights=None, init=None):
        F = _cdfs(X)
        if weights is None:
            G = np.median(F, axis=0)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (len(F),):
                raise ValueError(f"weights must have shape ({len(F)},), got {w.shape}")
            if not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0:
                raise ValueError("weights must be finite and nonnegative with a positive sum")
            G = _weighted_median(F, w)
        return np.maximum(np.diff(np.concatenate([[0.0], G, [1.0]])), 0.0)

    def __repr__(self):
        return "Wasserstein1Barycenter()"


def wasserstein1(n_bins, spacing=None, normalize=True):
    """Exact 1-Wasserstein k-means on 1-D histograms: ``GeoLloyd(k, **wasserstein1(n))``.

    Parameters
    ----------
    n_bins : int
        Number of bins, at least 2.
    spacing : None, float or array of shape (n_bins,)
        Where the bins sit, as one axis of
        :func:`~geolloyd.geometries.cost.grid_cost_matrix`: None for unit spacing, a
        positive bin width, or strictly increasing bin coordinates.
    normalize : bool
        Divide the gaps by the span ``z_n − z_1``, so W1 lies in [0, 1]. This matches
        ``grid_cost_matrix((n_bins,), metric="euclidean")``, the research code's cost.

    Rows of ``X`` must be nonnegative with positive mass; zero bins are fine. Each row is
    divided by its mass, so rows are compared as probability distributions. For 2-D
    histograms use :func:`~geolloyd.geometries.sinkhorn`: the closed forms hold on a line
    only.

    Returns a dict with ``distance`` (exact W1), ``mean`` (the exact W1 barycenter),
    ``validate`` and ``center_tol``. The pair is exactly consistent, so the inertia
    diagnostic stays on, and the default ``center_shift``, each center's W1 movement, is
    exact too. ``center_tol`` is ``1e-3 * min(Δ) / sqrt(2)``, the derivation of
    :data:`geolloyd.geometries.sinkhorn.CENTER_TOL` with ``c_min = min(Δ)``: a movement
    below it is an L2 movement below 1e-3. ``sqrt(W1)`` is a metric, so
    ``bounds="sqrt-metric"`` is valid, but the distance is cheap enough that the bounds
    rarely pay.
    """
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError(f"n_bins must be at least 2, got {n_bins}")
    z = _axis_coords(n_bins, spacing)
    delta = np.diff(z)
    if not (np.isfinite(z).all() and (delta > 0).all()):
        raise ValueError(
            "spacing must be a positive bin width or strictly increasing, finite bin "
            "coordinates"
        )
    if normalize:
        delta = delta / (z[-1] - z[0])
    return {
        "distance": Wasserstein1Distance(delta),
        "mean": Wasserstein1Barycenter(),
        "validate": ValidateHistograms(n_bins, allow_zero_bins=True),
        "center_tol": float(1e-3 * delta.min() / np.sqrt(2.0)),
    }
