"""Exact 1-Wasserstein distance between histograms whose bins sit on a weighted tree.

With a ground metric that is a tree metric (the cost between two bins is the summed edge
weight of the path between their nodes), exact optimal transport has a closed form
(Evans & Matsen 2012; Le et al. 2019):

    W1(x, c) = Σ_e w_e |x(e) − c(e)|,

where e runs over the edges (each non-root node and the edge to its parent), w_e is the
edge weight and x(e) is the mass of the unit-mass histogram x inside the subtree below e.
The map x ↦ (w_e x(e))_e is linear, so W1 is the L1 distance between the embedded
histograms, as cheap as a Euclidean distance. A line is the tree whose nodes form a path;
then x(e) is one minus the CDF and this is :func:`~geolloyd.geometries.wasserstein1`.

Several histograms per point, ``X`` of shape ``(n, ..., n_bins)``, are summed: the loss
is Σ_s W1(x_s, c_s) over the slices s, a product geometry (for example one histogram
per time step).

Clustering runs on the embedded points. The coordinate-wise median minimises the summed
L1 loss over all of R^E, so the pair is exactly consistent (Lloyd is k-medians on the
embedding). A median need not be the embedding of a histogram, though, since the subtree
masses of a histogram satisfy x(parent) ≥ Σ x(children); centers are thus a relaxation,
and :meth:`TreeEmbedding.project` returns the histogram whose embedding is closest in L1.
Distances between two points are exact W1 in every case.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

from .wasserstein1 import _weighted_median


class TreeEmbedding:
    """Linear map from histograms on a tree's bins to weighted subtree masses.

    Parameters
    ----------
    parents : sequence of int, length n_nodes
        Parent of each node, -1 for the single root. Nodes may be listed in any order.
    weights : sequence of float, length n_nodes
        Weight of the edge from each node to its parent, positive; the root's is ignored.
    bins : sequence of int or None
        Node of each histogram bin. None: the leaves, in node order.
    """

    def __init__(self, parents, weights, bins=None):
        parents = np.asarray(parents, dtype=int)
        weights = np.asarray(weights, dtype=np.float64)
        n = parents.size
        if parents.ndim != 1 or weights.shape != (n,):
            raise ValueError("parents and weights must be 1-D arrays of the same length")
        roots = np.flatnonzero(parents < 0)
        if roots.size != 1:
            raise ValueError(f"the tree needs exactly one root (parent -1), got {roots.size}")
        if (parents >= n).any():
            raise ValueError("a parent index is out of range")
        edges = np.flatnonzero(parents >= 0)
        if not (np.isfinite(weights[edges]).all() and (weights[edges] > 0).all()):
            raise ValueError("edge weights must be finite and positive")
        # ancestor-or-self sets, checking that every node reaches the root (no cycles)
        anc = np.zeros((n, n), dtype=bool)
        for v in range(n):
            u, steps = v, 0
            while u >= 0:
                anc[v, u] = True
                u, steps = parents[u], steps + 1
                if steps > n:
                    raise ValueError("parents contain a cycle")
        if bins is None:
            bins = np.setdiff1d(np.arange(n), parents[edges])
        bins = np.asarray(bins, dtype=int)
        if bins.ndim != 1 or bins.size < 2 or len(set(bins.tolist())) != bins.size:
            raise ValueError("bins must list at least two distinct nodes")
        self.parents, self.weights, self.bins = parents, weights, bins
        self.edges = edges
        # A[e, j] = w_e if bin j lies in the subtree below edge e
        self.matrix = anc[bins][:, edges].T * weights[edges][:, None]

    @property
    def n_bins(self):
        return self.bins.size

    @property
    def n_edges(self):
        return self.edges.size

    def __call__(self, H):
        """Embed histograms ``(n, ..., n_bins)`` -> ``(n, ..., n_edges)``, each slice at unit mass."""
        H = np.asarray(H, dtype=np.float64)
        if H.shape[-1] != self.n_bins:
            raise ValueError(f"H has {H.shape[-1]} bins but the tree has {self.n_bins}")
        mass = H.sum(axis=-1, keepdims=True)
        if not (np.isfinite(H).all() and (H >= 0).all() and (mass > 0).all()):
            raise ValueError("histograms must be finite, nonnegative, with positive mass")
        return (H / mass) @ self.matrix.T

    def cost_matrix(self):
        """Ground cost between the bins: the summed edge weight of the path between them.

        For cross-checks against ``ot.emd2`` and for other geometries (``sinkhorn``).
        """
        A = self.matrix > 0
        w = self.weights[self.edges]
        return (A[:, :, None] ^ A[:, None, :]).astype(np.float64).T @ w

    def project(self, center):
        """Histograms ``(..., n_bins)`` whose embedding is closest in L1 to ``center``.

        One small linear program per slice (HiGHS). Use it to read a center as a
        histogram; the clustering itself does not need it.
        """
        center = np.asarray(center, dtype=np.float64)
        if center.shape[-1] != self.n_edges:
            raise ValueError(f"center has {center.shape[-1]} entries, the tree has {self.n_edges} edges")
        flat = center.reshape(-1, self.n_edges)
        A, B, E = self.matrix, self.n_bins, self.n_edges
        # variables [b (B), t (E)]: min Σ t  s.t. ±(A b − c) ≤ t, Σ b = 1, b, t ≥ 0
        A_ub = np.block([[A, -np.eye(E)], [-A, -np.eye(E)]])
        A_eq = np.concatenate([np.ones(B), np.zeros(E)])[None]
        cost = np.concatenate([np.zeros(B), np.ones(E)])
        out = np.empty((len(flat), B))
        for i, c in enumerate(flat):
            res = linprog(cost, A_ub=A_ub, b_ub=np.concatenate([c, -c]), A_eq=A_eq, b_eq=[1.0],
                          bounds=(0, None), method="highs")
            if not res.success:
                raise RuntimeError(f"projection failed: {res.message}")
            out[i] = np.maximum(res.x[:B], 0.0)
        return out.reshape(center.shape[:-1] + (B,))

    def __repr__(self):
        return f"TreeEmbedding(n_nodes={self.parents.size}, n_bins={self.n_bins})"


class L1Distance:
    """L1 between flattened points and centers: summed exact tree-W1 on embedded points."""

    def __call__(self, X, centers):
        Xf = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
        Cf = np.asarray(centers, dtype=np.float64).reshape(len(centers), -1)
        return cdist(Xf, Cf, "cityblock")

    def __repr__(self):
        return "L1Distance()"


class CoordinateMedian:
    """Coordinate-wise (weighted) median, the minimiser of the summed L1 loss. ``init`` is ignored."""

    def __call__(self, X, weights=None, init=None):
        X = np.asarray(X, dtype=np.float64)
        F = X.reshape(len(X), -1)
        if weights is None:
            m = np.median(F, axis=0)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (len(F),):
                raise ValueError(f"weights must have shape ({len(F)},), got {w.shape}")
            if not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0:
                raise ValueError("weights must be finite and nonnegative with a positive sum")
            m = _weighted_median(F, w)
        return m.reshape(X.shape[1:])

    def __repr__(self):
        return "CoordinateMedian()"


class ValidateEmbedded:
    """Finite points whose last axis has one entry per tree edge."""

    def __init__(self, n_edges):
        self.n_edges = n_edges

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim < 2 or X.shape[-1] != self.n_edges:
            raise ValueError(
                f"X must be embedded histograms of shape (n, ..., {self.n_edges}); got {X.shape}. "
                "Embed them first with TreeEmbedding(...)(H)."
            )
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")


def tree_wasserstein(embedding):
    """Exact tree-W1 k-medians: ``GeoLloyd(k, **tree_wasserstein(emb)).fit(emb(H))``.

    Parameters
    ----------
    embedding : TreeEmbedding
        The tree. Fit on ``embedding(H)``, with ``H`` of shape ``(n, ..., n_bins)``.

    Returns a dict with ``distance`` (L1 on the embedding: the summed exact W1 over the
    slices), ``mean`` (coordinate-wise median), ``validate`` and ``center_tol``. The pair
    is exactly consistent, so the inertia diagnostic stays on. ``sqrt`` of an L1
    distance is a metric, so ``bounds="sqrt-metric"`` is valid but rarely pays at this
    cost per evaluation. ``center_tol`` is ``1e-3 * min(w) / sqrt(2)``, as in
    :func:`~geolloyd.geometries.wasserstein1`.
    """
    if not isinstance(embedding, TreeEmbedding):
        raise TypeError(f"embedding must be a TreeEmbedding, got {embedding!r}")
    w = embedding.weights[embedding.edges]
    return {
        "distance": L1Distance(),
        "mean": CoordinateMedian(),
        "validate": ValidateEmbedded(embedding.n_edges),
        "center_tol": float(1e-3 * w.min() / np.sqrt(2.0)),
    }
