"""Euclidean geometry: squared Euclidean loss and the arithmetic mean."""
import numpy as np

from .._ops import cdist_sqeuclidean


class SquaredEuclidean:
    """``‖x − c‖²`` over the flattened trailing dimensions, nonnegative."""

    def __call__(self, X, centers):
        Xf = np.asarray(X, dtype=float).reshape(len(X), -1)
        Cf = np.asarray(centers, dtype=float).reshape(len(centers), -1)
        return cdist_sqeuclidean(Xf, Cf)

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
