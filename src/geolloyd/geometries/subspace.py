"""Subspaces of fixed dimension p, as n×p orthonormal bases: chordal distance and flag mean."""
import numpy as np


def _orthonormal(X):
    """Re-orthonormalise each basis of X (shape (..., d, p)) with a reduced QR.

    ``ValidateOrthonormal`` accepts ``‖XᵀX − I‖ ≤ 1e-8``. The loss ``p − ‖XᵀC‖²`` equals the
    squared chordal distance only for exactly orthonormal bases; otherwise ``d(X, X) > 0``
    and ``sqrt(distance)`` stops being a metric. QR keeps the span, which is all the
    chordal distance and the flag mean depend on.
    """
    return np.linalg.qr(np.asarray(X, dtype=float))[0]


class ChordalDistance:
    """Squared chordal distance ``p − ‖XᵀC‖²_F``, clipped at 0."""

    def __call__(self, X, centers):
        X = _orthonormal(X)
        centers = _orthonormal(centers)
        p = X.shape[-1]
        overlap = np.einsum("ndp,kdq->nkpq", X, centers)
        return np.maximum(p - (overlap**2).sum(axis=(2, 3)), 0.0)

    def __repr__(self):
        return "ChordalDistance()"


class FlagMean:
    """The first p left singular vectors of ``[√w₁ X₁ … √w_N X_N]``.

    For fixed p these span the chordal (projection) mean, so the pair is consistent.
    """

    def __call__(self, X, weights=None, init=None):
        X = _orthonormal(X)
        n, d, p = X.shape
        w = np.full(n, 1.0) if weights is None else np.asarray(weights, dtype=float)
        stacked = np.concatenate(np.sqrt(w)[:, None, None] * X, axis=1)  # (d, n*p)
        U, _, _ = np.linalg.svd(stacked, full_matrices=False)
        return U[:, :p]

    def __repr__(self):
        return "FlagMean()"


class ValidateOrthonormal:
    """Shape (n, d, p) with ``‖XᵢᵀXᵢ − I‖ ≤ 1e-8`` for every i.

    Bases inside that tolerance are accepted and re-orthonormalised by the distance and
    the mean; bases outside it raise.
    """

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[2] > X.shape[1]:
            raise ValueError(f"subspace input must have shape (n, d, p) with p <= d; got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("Input X contains NaN or infinity")
        gram = np.swapaxes(X, 1, 2) @ X
        err = np.linalg.norm(gram - np.eye(X.shape[2]), axis=(1, 2))
        if (err > 1e-8).any():
            raise ValueError("subspace bases must have orthonormal columns")

    def __repr__(self):
        return "ValidateOrthonormal()"


def subspace_chordal():
    """Grassmannian points of fixed dimension p: squared chordal distance + flag mean.

    The square root of the loss, ``‖XXᵀ − CCᵀ‖_F / √2``, is a metric, so the preset turns
    on ``bounds="sqrt-metric"``.
    """
    return {"distance": ChordalDistance(), "mean": FlagMean(), "validate": ValidateOrthonormal(),
            "bounds": "sqrt-metric"}
