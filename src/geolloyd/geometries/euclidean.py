"""Euclidean geometry: squared Euclidean loss and the arithmetic mean."""
import numpy as np


class SquaredEuclidean:
    """``‖x − c‖²`` over the flattened trailing dimensions, clipped at 0."""

    def __call__(self, X, centers):
        Xf = np.asarray(X, dtype=float).reshape(len(X), -1)
        Cf = np.asarray(centers, dtype=float).reshape(len(centers), -1)
        D = (Xf * Xf).sum(axis=1)[:, None] - 2.0 * Xf @ Cf.T + (Cf * Cf).sum(axis=1)[None, :]
        return np.maximum(D, 0.0)

    def __repr__(self):
        return "SquaredEuclidean()"


class ArithmeticMean:
    """The (weighted) arithmetic mean, which minimises the summed squared distance."""

    def __call__(self, X, weights=None, init=None):
        return np.average(np.asarray(X, dtype=float), axis=0, weights=weights)

    def __repr__(self):
        return "ArithmeticMean()"


def euclidean():
    """Classic k-means: ``GeoLloyd(k, **euclidean())``."""
    return {"distance": SquaredEuclidean(), "mean": ArithmeticMean(), "validate": None}
