"""A straightforward serial Lloyd loop using the same callables as the engine.

Per-point distance calls, serial means, no batching, no subsampling, no reseeding; the
same initial centers and the same patience stopping rule. The engine is measured
against this, so the comparison is about the engine and not about any geometry's maths.
"""
import numpy as np


def naive_lloyd(X, init, distance, mean, center_shift=None, max_iter=20, center_tol=1e-3,
                center_patience=3, **_):
    centers = np.array(init, dtype=float)
    k = len(centers)
    shift = center_shift or (lambda new, old: np.array(
        [distance(new[j : j + 1], old[j : j + 1])[0, 0] for j in range(k)]))
    streak = it = 0
    while streak < center_patience and it < max_iter:
        labels = np.array([np.argmin(distance(X[i : i + 1], centers)[0]) for i in range(len(X))])
        prev = centers.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):
                centers[j] = mean(members, init=prev[j])
        if it > 0:
            streak = streak + 1 if np.max(shift(centers, prev)) < center_tol else 0
        it += 1
    labels = np.array([np.argmin(distance(X[i : i + 1], centers)[0]) for i in range(len(X))])
    return labels, centers, it
