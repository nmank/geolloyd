"""Module-level task functions, so the processes backend can pickle them by name.

Each takes ``(state, task)``: ``state`` is the fixed dict of callables the executor
holds, and ``task`` carries only what changes between tasks.
"""
import numpy as np


def _check_costs(D, n_rows, n_centers):
    D = np.asarray(D, dtype=np.float64)
    if D.shape != (n_rows, n_centers):
        raise ValueError(
            f"distance(X_batch, centers) must return shape (len(X_batch), len(centers)) = "
            f"({n_rows}, {n_centers}); got {D.shape}"
        )
    return D


def distance_task(state, task):
    """The full loss matrix of one batch against all centers."""
    X_batch, centers = task
    return _check_costs(state["distance"](X_batch, centers), len(X_batch), len(centers))


def assign_task(state, task):
    """Nearest-center labels and costs for one batch, and how many solves that was.

    One row of the loss matrix counts as ``len(centers)`` solves, as in the research
    code (one ``sinkhorn2`` call solves one problem per center).
    """
    X_batch, centers = task
    D = distance_task(state, task)
    labels = np.argmin(D, axis=1).astype(np.int64)
    costs = D[np.arange(len(labels)), labels]
    return labels, costs, len(X_batch) * len(centers)


def mean_task(state, task):
    """One cluster's new center.

    ``members`` are the cluster's own rows in their original order: the subsample draws
    positions within it, so the order is part of the result. An empty cluster keeps its
    previous center and is not a solve. The subsampling generator is built here from
    ``seed + it * 1000 + k``, so it does not depend on which worker runs the task.
    """
    members, prev, k, it, seed, subsample = task
    size = int(members.shape[0])
    if size == 0:
        return prev.copy(), 0
    if subsample is not None:
        count = min(subsample, size)
        rng = np.random.default_rng(seed + it * 1000 + k)
        members = members[rng.choice(size, size=count, replace=False)]
    center = np.asarray(state["mean"](members, weights=None, init=prev), dtype=np.float64)
    if center.size != prev.size:
        raise ValueError(
            f"mean(X_members) must return one point of shape {prev.shape}; got {center.shape}"
        )
    return center.reshape(prev.shape), size
