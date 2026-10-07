"""Generic synthetic data per geometry. Regenerable in seconds; no real-data content.

Every generator returns ``(X, y)``: points and the generating cluster of each.
"""
import numpy as np


def histograms(n, grid=(20,), k=3, width=1.5, jitter=1.0, seed=0):
    """Gaussian bumps on a 1-D or 2-D bin grid, one bump location per cluster, with
    per-sample jitter in location and width. Rows are L1-normalised with a small floor."""
    rng = np.random.default_rng(seed)
    axes = np.meshgrid(*[np.arange(s, dtype=float) for s in grid], indexing="ij")
    coords = np.stack([a.ravel() for a in axes], axis=1)  # (n_bins, ndim)
    centers = rng.uniform(0, 1, size=(k, len(grid))) * (np.asarray(grid) - 1)
    y = rng.integers(0, k, size=n)
    loc = centers[y] + rng.uniform(-jitter, jitter, size=(n, len(grid)))
    w = width * rng.uniform(0.7, 1.3, size=(n, 1))
    d2 = ((coords[None, :, :] - loc[:, None, :]) ** 2).sum(-1)
    X = np.exp(-0.5 * d2 / w**2) + 1e-4
    return X / X.sum(axis=1, keepdims=True), y


def spd(n, d=8, k=3, df=None, seed=0):
    """Wishart-perturbed SPD clusters: X = C^{1/2} W C^{1/2}, W ~ Wishart(df, I/df)."""
    rng = np.random.default_rng(seed)
    df = 4 * d if df is None else df
    A = rng.normal(size=(k, d, d))
    C = A @ np.swapaxes(A, 1, 2) / d + 0.5 * np.eye(d)
    w, V = np.linalg.eigh(C)
    C_half = (V * np.sqrt(w)[:, None, :]) @ np.swapaxes(V, 1, 2)
    y = rng.integers(0, k, size=n)
    G = rng.normal(size=(n, d, df))
    W = G @ np.swapaxes(G, 1, 2) / df
    X = C_half[y] @ W @ C_half[y]
    return 0.5 * (X + np.swapaxes(X, 1, 2)), y


def subspaces(n, d=20, p=3, k=3, noise=0.15, seed=0):
    """Perturbed random p-dimensional subspaces of R^d, as orthonormal bases."""
    rng = np.random.default_rng(seed)
    bases = np.linalg.qr(rng.normal(size=(k, d, p)))[0]
    y = rng.integers(0, k, size=n)
    X = np.linalg.qr(bases[y] + noise * rng.normal(size=(n, d, p)))[0]
    return X, y


def vectors(n, dim=2, k=3, seed=0):
    from sklearn.datasets import make_blobs

    return make_blobs(n_samples=n, n_features=dim, centers=k, random_state=seed)
