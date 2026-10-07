"""Ready-made geometries. Each returns a dict to unpack into ``GeoLloyd``."""
from .euclidean import euclidean
from .sinkhorn import sinkhorn
from .spd import spd_affine_invariant, spd_log_euclidean
from .subspace import subspace_chordal

__all__ = ["euclidean", "sinkhorn", "spd_affine_invariant", "spd_log_euclidean",
           "subspace_chordal"]
