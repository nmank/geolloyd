"""geolloyd: a k-means engine with pluggable distance and mean."""
import numpy as np

from . import geometries
from ._estimator import GeoLloyd
from ._torch import torch_geometry
from ._warnings import ConvergenceWarning

__version__ = "0.1.0.dev0"


class _Pairwise:
    def __init__(self, d):
        self.d = d

    def __call__(self, X, centers):
        return np.array([[self.d(x, c) for c in centers] for x in X], dtype=np.float64)

    def __repr__(self):
        return f"pairwise({self.d!r})"


def pairwise(d):
    """Turn a scalar loss ``d(x, c)`` into the one-to-many ``distance(X_batch, centers)``.

    The result is picklable whenever ``d`` is (a module-level function, say).
    """
    if not callable(d):
        raise TypeError(f"pairwise needs a callable, got {d!r}")
    return _Pairwise(d)


__all__ = ["GeoLloyd", "ConvergenceWarning", "geometries", "pairwise", "torch_geometry",
           "__version__"]
