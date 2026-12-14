"""Symmetric positive definite matrices: affine-invariant and log-Euclidean geometries.

numpy only. Points are arrays of shape (n, d, d).
"""
import warnings

import numpy as np

from .._warnings import ConvergenceWarning


def _eigh_fn(S, f):
    """``V diag(f(λ)) Vᵀ`` for symmetric S, batched over leading axes."""
    w, V = np.linalg.eigh(S)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def _sym(S):
    return 0.5 * (S + np.swapaxes(S, -1, -2))


def sqrtm(S):
    return _eigh_fn(S, np.sqrt)


def invsqrtm(S):
    return _eigh_fn(S, lambda w: 1.0 / np.sqrt(w))


def logm(S):
    return _eigh_fn(S, np.log)


def expm(S):
    return _eigh_fn(S, np.exp)


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


class AIRMDistance:
    """Squared affine-invariant distance ``Σ log² eig(C^{-1/2} X C^{-1/2})``."""

    def __call__(self, X, centers):
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), len(centers)))
        for j, C in enumerate(np.asarray(centers, dtype=float)):
            W = invsqrtm(C)
            ev = np.linalg.eigvalsh(_sym(W @ X @ W))
            out[:, j] = (np.log(ev) ** 2).sum(axis=-1)
        return out

    def __repr__(self):
        return "AIRMDistance()"


class KarcherMean:
    """Affine-invariant (Karcher) mean by the fixed-point iteration

    ``T = Σ wᵢ log(M^{-1/2} Xᵢ M^{-1/2})``, ``M ← M^{1/2} exp(T) M^{1/2}``,

    warm-started from ``init`` (or the log-Euclidean mean), until ``‖T‖_F < tol``.
    Emits a ConvergenceWarning if ``max_iter`` is reached.
    """

    def __init__(self, max_iter=50, tol=1e-8):
        self.max_iter = max_iter
        self.tol = tol

    def __call__(self, X, weights=None, init=None):
        X = np.asarray(X, dtype=float)
        w = _weights(len(X), weights)
        M = log_euclidean_mean(X, w) if init is None else np.asarray(init, dtype=float)
        for _ in range(self.max_iter):
            M_half, M_inv_half = sqrtm(M), invsqrtm(M)
            T = np.einsum("i,ijk->jk", w, logm(_sym(M_inv_half @ X @ M_inv_half)))
            M = _sym(M_half @ expm(T) @ M_half)
            if np.linalg.norm(T) < self.tol:
                return M
        warnings.warn(f"Karcher mean did not reach tol={self.tol} in {self.max_iter} iterations",
                      ConvergenceWarning, stacklevel=2)
        return M

    def __repr__(self):
        return f"KarcherMean(max_iter={self.max_iter}, tol={self.tol})"


def log_euclidean_mean(X, weights=None):
    w = _weights(len(X), weights)
    return expm(np.einsum("i,ijk->jk", w, logm(X)))


class LogEuclideanDistance:
    """Squared log-Euclidean distance ``‖log X − log C‖²_F``."""

    def __call__(self, X, centers):
        LX = logm(np.asarray(X, dtype=float)).reshape(len(X), -1)
        LC = logm(np.asarray(centers, dtype=float)).reshape(len(centers), -1)
        D = (LX * LX).sum(1)[:, None] - 2.0 * LX @ LC.T + (LC * LC).sum(1)[None, :]
        return np.maximum(D, 0.0)

    def __repr__(self):
        return "LogEuclideanDistance()"


class LogEuclideanMean:
    """``exp(Σ wᵢ log Xᵢ / Σ wᵢ)``, closed form."""

    def __call__(self, X, weights=None, init=None):
        return log_euclidean_mean(np.asarray(X, dtype=float), weights)

    def __repr__(self):
        return "LogEuclideanMean()"


# Largest accepted condition number. Past about 1e14 the AIRM distance's eigensolve of
# C^{-1/2} X C^{-1/2} loses all accuracy: it returns NaN, fails to converge, or gives
# d(X, X) > 0. 1e12 leaves room for the centers, which can be worse conditioned.
MAX_CONDITION = 1e12


class ValidateSPD:
    """Shape (n, d, d), symmetric to ``1e-10 · ‖X‖``, positive definite, and condition
    number at most ``MAX_CONDITION`` (1e12).

    Ill-conditioned matrices are refused, not repaired: how to regularise them (shrinkage,
    a ridge, dropping a near-null direction) is a modelling choice.
    """

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[1] != X.shape[2]:
            raise ValueError(f"SPD input must have shape (n, d, d); got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("Input X contains NaN or infinity")
        asym = np.linalg.norm(X - np.swapaxes(X, 1, 2), axis=(1, 2))
        if (asym > 1e-10 * np.linalg.norm(X, axis=(1, 2))).any():
            raise ValueError("SPD input must be symmetric")
        ev = np.linalg.eigvalsh(X)
        if (ev[:, 0] <= 0).any():
            raise ValueError("SPD input must be positive definite")
        cond = ev[:, -1] / ev[:, 0]
        bad = np.flatnonzero(cond > MAX_CONDITION)
        if len(bad):
            raise ValueError(
                f"{len(bad)} of {len(X)} SPD matrices have condition number above "
                f"{MAX_CONDITION:.0e} (matrix {bad[0]}: {cond[bad[0]]:.3g}), where the "
                "affine-invariant and log-Euclidean geometries lose their accuracy. "
                "Regularise them first, e.g. a ridge "
                "X + eps * np.trace(X, axis1=1, axis2=2)[:, None, None] / d * np.eye(d), "
                "or shrinkage."
            )

    def __repr__(self):
        return "ValidateSPD()"


def spd_affine_invariant(max_iter=50, tol=1e-8):
    """Affine-invariant (AIRM) geometry, the same as pyRiemann ``Kmeans(metric="riemann")``.

    The square root of the loss is the geodesic distance, a metric, so the preset turns
    on ``bounds="sqrt-metric"``: each AIRM evaluation is costly enough that pruning pays.
    """
    return {"distance": AIRMDistance(), "mean": KarcherMean(max_iter, tol),
            "validate": ValidateSPD(), "bounds": "sqrt-metric"}


def spd_log_euclidean():
    """Log-Euclidean geometry: a cheap reference SPD geometry with a closed-form mean."""
    return {"distance": LogEuclideanDistance(), "mean": LogEuclideanMean(),
            "validate": ValidateSPD()}
