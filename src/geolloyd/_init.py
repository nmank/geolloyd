"""Initial centers: k-means++ with the user's distance, random rows, an array, or a callable."""
import numpy as np

from . import _tasks

INIT_STRINGS = ("k-means++", "random")


def initial_centers(init, X, k, seed, executor, batches):
    """Return ``(centers, n_solves, n_unconverged)`` for one run.

    ``batches`` is the list of row slices the fit's assignment uses, so k-means++ runs
    its distance evaluations through the same executor and batching.
    """
    rng = np.random.default_rng(seed)
    point_shape = X.shape[1:]
    n_solves = n_unconverged = 0
    if isinstance(init, str):
        if init == "random":
            centers = X[rng.choice(len(X), size=k, replace=False)].copy()
        elif init == "k-means++":
            centers, n_solves, n_unconverged = _kmeans_plusplus(X, k, rng, executor, batches)
        else:
            raise ValueError(f"init must be one of {INIT_STRINGS}, an array or a callable; got {init!r}")
    elif callable(init):
        centers = np.asarray(init(X, k, rng), dtype=np.float64)
    else:
        centers = np.array(init, dtype=np.float64)
    if centers.shape != (k,) + point_shape:
        raise ValueError(
            f"initial centers must have shape {(k,) + point_shape} (n_clusters, *X.shape[1:]); "
            f"got {centers.shape}"
        )
    return centers, n_solves, n_unconverged


def _kmeans_plusplus(X, k, rng, executor, batches):
    """D² sampling, where D² is the loss the user's distance returns.

    The ``distance`` contract already returns the per-point loss (for example a squared
    distance), so its values are the sampling weights as they are.
    """
    n = len(X)
    chosen = [int(rng.integers(n))]
    closest = np.full(n, np.inf)
    n_solves = n_unconverged = 0
    for _ in range(1, k):
        newest = X[chosen[-1] : chosen[-1] + 1]
        results, n_warn = executor.map(
            _tasks.distance_task, [(X[s], newest) for s in batches]
        )
        n_unconverged += n_warn
        n_solves += n
        closest = np.minimum(closest, np.concatenate([r[:, 0] for r in results]))
        weights = np.clip(closest, 0.0, None)
        weights[chosen] = 0.0
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            # Every remaining point coincides with a chosen center: fall back to uniform.
            weights = np.ones(n)
            weights[chosen] = 0.0
            total = weights.sum()
        chosen.append(int(rng.choice(n, p=weights / total)))
    return X[chosen].copy(), n_solves, n_unconverged
