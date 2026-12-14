"""Points on the unit sphere S^{d-1} in R^d: chordal and geodesic (great-circle) geometries.

numpy and scipy only. Points are arrays of shape (n, d) with unit-norm rows, d >= 2.

``sphere_chordal`` is spherical k-means (Dhillon & Modha 2001): the loss
``2(1 − ⟨x, c⟩) = ‖x − c‖²`` and the normalised mean, in closed form. ``sphere_geodesic``
is its intrinsic Riemannian counterpart: the squared arc length and the Karcher (Fréchet)
mean, found by a fixed-point iteration. The two agree closely on tight clusters.
"""
import warnings

import numpy as np
from scipy.spatial.distance import cdist

from .._warnings import ConvergenceWarning

# Below this norm the members' (weighted) sum has no direction to normalise.
_MIN_MEAN_NORM = 1e-12
# Angles are clipped to at most pi - _PI_MARGIN in the log map; see SphereKarcherMean.
_PI_MARGIN = 1e-7
NORM_TOL = 1e-6


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


def _rows(X):
    X = np.asarray(X, dtype=float)
    return X.reshape(len(X), -1)


def _unit(X):
    """Rows of X divided by their norms.

    ``ValidateSphere`` accepts rows within ``NORM_TOL`` of unit norm (float32-normalised
    embeddings land around 1e-7 off). The chordal loss ``2 − 2⟨x, c⟩`` equals
    ``‖x − c‖²`` only for exactly unit rows, so every distance and mean renormalises first;
    otherwise ``d(x, x) > 0`` and ``sqrt(distance)`` stops being a metric.
    """
    X = _rows(X)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _angles(X, C):
    """Great-circle angles between the rows of X and C, shape (len(X), len(C)).

    ``2·atan2(‖x − c‖, ‖x + c‖)`` keeps full relative accuracy at every angle, where
    ``arccos⟨x, c⟩`` loses half the digits near 0 and pi.
    """
    return 2.0 * np.arctan2(cdist(X, C), cdist(X, -C))


class ChordalSphereDistance:
    """Squared chordal distance ``2 − 2⟨x, c⟩ = ‖x − c‖²`` for unit vectors, clipped at 0."""

    def __call__(self, X, centers):
        return np.maximum(2.0 - 2.0 * (_unit(X) @ _unit(centers).T), 0.0)

    def __repr__(self):
        return "ChordalSphereDistance()"


class NormalizedMean:
    """``Σ wᵢ xᵢ / ‖Σ wᵢ xᵢ‖``: the exact minimiser of ``Σ wᵢ ‖xᵢ − c‖²`` over the sphere.

    When the members cancel (the weighted sum has norm below 1e-12, e.g. an antipodal
    pair), every point of the sphere is a minimiser. It then returns ``init`` (the
    cluster's previous center, which ``GeoLloyd`` always passes), or without one the
    heaviest member, and emits a UserWarning, rather than abort the fit.
    """

    def __call__(self, X, weights=None, init=None):
        X = _unit(X)
        m = np.average(X, axis=0, weights=weights)
        norm = np.linalg.norm(m)
        if norm >= _MIN_MEAN_NORM:
            return m / norm
        warnings.warn(
            f"the members' mean has norm {norm:.3g}: they cancel out (e.g. antipodal "
            "points), so the chordal mean is not defined for this cluster; keeping "
            + ("its previous center" if init is not None else "its heaviest member"),
            UserWarning, stacklevel=2,
        )
        if init is not None:
            c = np.asarray(init, dtype=float).ravel()
            return c / np.linalg.norm(c)
        w = np.ones(len(X)) if weights is None else np.asarray(weights, dtype=float)
        return X[np.argmax(w)].copy()

    def __repr__(self):
        return "NormalizedMean()"


class GeodesicSphereDistance:
    """Squared great-circle distance ``arccos(⟨x, c⟩)²``."""

    def __call__(self, X, centers):
        return _angles(_unit(X), _unit(centers)) ** 2

    def __repr__(self):
        return "GeodesicSphereDistance()"


def _log(c, X):
    """Riemannian log map at c of each row of X: tangent vectors of length θ = d(c, x)."""
    u = X - (X @ c)[:, None] * c          # component of x orthogonal to c, length sin θ
    sin = np.linalg.norm(u, axis=1)
    theta = np.minimum(_angles(X, c[None])[:, 0], np.pi - _PI_MARGIN)
    # θ / sin θ → 1 as θ → 0, so a member at the center contributes nothing; an exactly
    # antipodal member (sin θ = 0, θ = pi) has no direction and also contributes nothing.
    scale = np.divide(theta, sin, out=np.zeros_like(sin), where=sin > 0)
    return scale[:, None] * u


def _exp(c, v):
    """Riemannian exp map at c of the tangent vector v, renormalised."""
    r = np.linalg.norm(v)
    if r == 0.0:
        return c
    out = np.cos(r) * c + np.sin(r) * (v / r)
    return out / np.linalg.norm(out)


class SphereKarcherMean:
    """Weighted Karcher (Fréchet) mean on the sphere, by the fixed-point iteration

    ``v̄ = Σ wᵢ log_c(xᵢ)``, ``c ← exp_c(v̄)``,

    warm-started from ``init`` (the cluster's previous center), else from the normalised
    mean, until ``‖v̄‖ < tol``. It minimises ``Σ wᵢ d(xᵢ, c)²`` and is unique when the
    members lie in an open hemisphere (Karcher 1977; Afsari 2011). Antipodal members make
    it ill-defined; the log map clips angles at ``pi − 1e-7`` so such clusters stay finite.
    Emits a ConvergenceWarning if ``max_iter`` is reached.
    """

    def __init__(self, max_iter=50, tol=1e-8):
        self.max_iter = max_iter
        self.tol = tol

    def __call__(self, X, weights=None, init=None):
        X = _unit(X)
        w = _weights(len(X), weights)
        c = self._start(X, w) if init is None else np.asarray(init, dtype=float).ravel()
        c = c / np.linalg.norm(c)
        for _ in range(self.max_iter):
            v = w @ _log(c, X)
            c = _exp(c, v)
            if np.linalg.norm(v) < self.tol:
                return c
        warnings.warn(f"spherical Karcher mean did not reach tol={self.tol} in "
                      f"{self.max_iter} iterations", ConvergenceWarning, stacklevel=2)
        return c

    @staticmethod
    def _start(X, w):
        m = w @ X
        norm = np.linalg.norm(m)
        if norm >= _MIN_MEAN_NORM:
            return m / norm
        return X[np.argmax(w)]

    def __repr__(self):
        return f"SphereKarcherMean(max_iter={self.max_iter}, tol={self.tol})"


class ValidateSphere:
    """Shape (n, d) with d >= 2, finite, and every row of norm 1 to within 1e-6.

    Rows inside that tolerance are accepted and renormalised by the distances and means;
    rows outside it raise, since they are more likely a missing normalisation than
    round-off.
    """

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError(f"sphere input must have shape (n, d) with d >= 2; got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("Input X contains NaN or infinity")
        norms = np.linalg.norm(X, axis=1)
        zero = np.flatnonzero(norms == 0)
        if len(zero):
            raise ValueError(
                f"{len(zero)} row(s) of X are zero (first: row {zero[0]}); a zero vector has "
                "no direction on the sphere. Drop them before fitting."
            )
        bad = np.flatnonzero(np.abs(norms - 1.0) > NORM_TOL)
        if len(bad):
            raise ValueError(
                f"sphere input must have unit-norm rows; {len(bad)} row(s) do not (row "
                f"{bad[0]} has norm {norms[bad[0]]:.6g}). Normalise first: "
                "X = X / np.linalg.norm(X, axis=1, keepdims=True)"
            )

    def __repr__(self):
        return "ValidateSphere()"


def sphere_chordal():
    """Spherical k-means: squared chordal distance ``2(1 − ⟨x, c⟩)`` + normalised mean.

    Closed form and fast. It is k-means on cosine similarity, suited to normalised
    embeddings, text vectors, and directions or interpretability features. The pair is
    exactly consistent, and the square root of the loss, the chordal distance
    ``‖x − c‖``, is a metric, so the preset turns on ``bounds="sqrt-metric"``.
    """
    return {"distance": ChordalSphereDistance(), "mean": NormalizedMean(),
            "validate": ValidateSphere(), "bounds": "sqrt-metric"}


def sphere_geodesic(max_iter=50, tol=1e-8):
    """Intrinsic sphere geometry: squared great-circle distance + Karcher mean.

    The Riemannian counterpart of :func:`sphere_chordal`. The mean is iterative
    (``max_iter`` and ``tol`` as in :class:`SphereKarcherMean`), so the pair is
    consistent up to the iteration's tolerance. The arc length is a metric, so the preset
    turns on ``bounds="sqrt-metric"``.
    """
    return {"distance": GeodesicSphereDistance(), "mean": SphereKarcherMean(max_iter, tol),
            "validate": ValidateSphere(), "bounds": "sqrt-metric"}
