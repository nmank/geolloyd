"""Ready-made geometries. Each returns a dict to unpack into ``GeoLloyd``."""
from .euclidean import euclidean
from .point_cloud_sinkhorn import point_cloud_sinkhorn
from .sinkhorn import sinkhorn
from .sinkhorn_torch import sinkhorn_torch
from .spd import spd_affine_invariant, spd_log_euclidean
from .sphere import sphere_chordal, sphere_geodesic
from .subspace import subspace_chordal
from .tree_wasserstein import TreeEmbedding, tree_wasserstein
from .unbalanced_sinkhorn import unbalanced_sinkhorn
from .wasserstein1 import wasserstein1

__all__ = ["euclidean", "point_cloud_sinkhorn", "sinkhorn", "sinkhorn_torch",
           "spd_affine_invariant", "spd_log_euclidean", "sphere_chordal", "sphere_geodesic",
           "subspace_chordal", "TreeEmbedding", "tree_wasserstein", "unbalanced_sinkhorn",
           "wasserstein1"]
