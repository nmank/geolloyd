"""Assignment passes: brute force, a distance cache, and Elkan's bound pruning.

All three return the same ``(labels, costs)`` for the same centers, up to exact ties and
floating-point round-off; they differ only in how many ``distance`` evaluations they spend.

* :class:`BruteForce` evaluates every (point, center) pair on every pass.
* :class:`Cached` keeps the n x k loss matrix and re-evaluates only the columns of
  centers that changed since they were last evaluated (bitwise). It assumes nothing
  beyond a deterministic ``distance``. Once Lloyd's labels settle, the remaining
  patience passes and the final relabel cost nothing.
* :class:`Elkan` additionally assumes that ``sqrt(distance)`` is a metric, and skips
  pairs that the triangle inequality rules out (Elkan 2003).
"""
import numpy as np

from . import _tasks

# Relative slack on every bound comparison, so that round-off in the user's distance
# cannot prune a pair that is in truth (barely) closer.
_SLACK = 1e-6


class BruteForce:
    def __init__(self, X, batch_size, executor, chunksize, counts):
        self.X = X
        self.batch_size = len(X) if batch_size is None else int(batch_size)
        self.executor = executor
        self.chunksize = chunksize
        self.counts = counts

    def _slices(self, n_rows):
        return [slice(s, s + self.batch_size) for s in range(0, n_rows, self.batch_size)]

    def _map(self, fn, tasks):
        results, n_warn = self.executor.map(fn, tasks, chunksize=self.chunksize)
        self.counts["dist_unconv"] += n_warn
        return results

    def score(self, centers, rows=None):
        """Nearest-center labels and costs of ``rows`` (all if None), by brute force."""
        Xr = self.X if rows is None else self.X[rows]
        results = self._map(_tasks.assign_task, [(Xr[s], centers) for s in self._slices(len(Xr))])
        self.counts["dist"] += sum(r[2] for r in results)
        return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])

    def seed(self, columns, centers):
        """Accept loss columns already computed during initialisation (ignored here)."""

    def __call__(self, centers):
        return self.score(centers)

    def columns(self, centers, rows=None):
        """The loss matrix of ``rows`` (all if None) against ``centers``."""
        Xr = self.X if rows is None else self.X[rows]
        results = self._map(_tasks.distance_task,
                            [(Xr[s], centers) for s in self._slices(len(Xr))])
        self.counts["dist"] += len(Xr) * len(centers)
        return np.concatenate(results)


class Cached(BruteForce):
    def __init__(self, X, batch_size, executor, chunksize, counts, k):
        super().__init__(X, batch_size, executor, chunksize, counts)
        self.D = np.empty((len(X), k))
        self.at = [None] * k  # the center each column of D was evaluated for

    def seed(self, columns, centers):
        for j, col in (columns or {}).items():
            self.D[:, j] = col
            self.at[j] = centers[j].copy()

    def _refresh(self, centers):
        moved = [j for j, at in enumerate(self.at)
                 if at is None or not np.array_equal(at, centers[j])]
        if moved:
            self.D[:, moved] = self.columns(centers[moved])
            for j in moved:
                self.at[j] = centers[j].copy()
        return moved

    def __call__(self, centers):
        self._refresh(centers)
        labels = np.argmin(self.D, axis=1)
        return labels, self.D[np.arange(len(labels)), labels]


class Elkan(Cached):
    """Elkan's algorithm on ``r = sqrt(distance)``, which must be a metric.

    Per point: an upper bound ``u`` on r to its own center and a lower bound ``l[:, c]``
    on r to every center. After the centers move by ``delta``, ``u += delta[own]`` and
    ``l -= delta``. A center c can only win point x if ``u > l[x, c]`` and
    ``u > r(own, c) / 2``; every other pair is skipped. The first pass is a full one
    (through the cache, so k-means++ columns are reused).

    Every point whose own center moved gets that distance re-evaluated, so ``u`` is tight
    before pruning and the returned costs (and so ``inertia_history_``) are exact.
    Skipping those evaluations too (classic Elkan) saved only a few percent more in the
    benchmarks, at the price of an inexact inertia history.
    """

    def __init__(self, X, batch_size, executor, chunksize, counts, k):
        super().__init__(X, batch_size, executor, chunksize, counts, k)
        self.labels = None

    def _pairs(self, centers, rows_by_center):
        """Evaluate ``distance(X[rows], centers[j])`` for each ``(j, rows)``, in one map."""
        tasks, where = [], []
        for j, rows in rows_by_center:
            for s in self._slices(len(rows)):
                tasks.append((self.X[rows[s]], centers[j : j + 1]))
                where.append((j, rows[s]))
        if not tasks:
            return []
        results = self._map(_tasks.distance_task, tasks)
        self.counts["dist"] += sum(len(rows) for _, rows in where)
        return [(j, rows, res[:, 0]) for (j, rows), res in zip(where, results)]

    def _own(self, centers, rows):
        """Exact loss of ``rows`` to their own centers; tightens ``u`` and ``l``."""
        by_center = [(j, rows[self.labels[rows] == j]) for j in range(len(centers))]
        for j, r, vals in self._pairs(centers, [(j, r) for j, r in by_center if len(r)]):
            self.cost[r] = vals
            self.u[r] = self.l[r, j] = np.sqrt(np.maximum(vals, 0.0))

    def __call__(self, centers):
        if self.labels is None:
            labels, costs = super().__call__(centers)
            self.labels, self.cost = labels, costs.copy()
            self.l = np.sqrt(np.maximum(self.D, 0.0))
            self.u = self.l[np.arange(len(labels)), labels]
            self.bounds_at = centers.copy()
            self.D = None  # bounds replace the cache from here on
            return labels.copy(), costs
        k = len(centers)
        moved = [j for j in range(k) if not np.array_equal(self.bounds_at[j], centers[j])]
        if moved:
            self._move(centers, moved)
            self._own(centers, np.flatnonzero(np.isin(self.labels, moved)))
            self._prune_and_scan(centers)
        return self.labels.copy(), self.cost.copy()

    def _move(self, centers, moved):
        k = len(centers)
        # Movement of each moved center, as r(old, new): one evaluation each.
        tasks = [(centers[j : j + 1], self.bounds_at[j : j + 1]) for j in moved]
        results = self._map(_tasks.distance_task, tasks)
        self.counts["dist"] += len(moved)
        delta = np.zeros(k)
        delta[moved] = np.sqrt(np.maximum([r[0, 0] for r in results], 0.0))
        self.u += delta[self.labels]
        self.l = np.maximum(self.l - delta[None, :], 0.0)
        self.bounds_at = centers.copy()
        # Center-to-center r, symmetrised downwards (a smaller value only prunes less).
        cc = self._map(_tasks.distance_task, [(centers, centers)])[0]
        self.counts["dist"] += k * k
        cc = np.sqrt(np.maximum(cc, 0.0))
        self.cc = np.minimum(cc, cc.T)

    def _candidates(self):
        u = self.u * (1 + _SLACK)
        k = self.l.shape[1]
        half = 0.5 * self.cc
        if k > 1:
            s = np.min(np.where(np.eye(k, dtype=bool), np.inf, half), axis=1)
        else:
            s = np.full(1, np.inf)
        need = u > s[self.labels]
        cand = (need[:, None] & (u[:, None] > self.l) & (u[:, None] > half[self.labels]))
        cand[np.arange(len(u)), self.labels] = False
        return cand

    def _prune_and_scan(self, centers):
        cand = self._candidates()
        rows = np.flatnonzero(cand.any(axis=1))
        if not len(rows):
            return
        k = len(centers)
        evaluated = np.full((len(rows), k), np.inf)
        evaluated[np.arange(len(rows)), self.labels[rows]] = self.cost[rows]
        pos = np.full(len(self.u), -1)
        pos[rows] = np.arange(len(rows))
        sub = cand[rows]
        for j, r, vals in self._pairs(centers, [(j, rows[sub[:, j]]) for j in range(k)
                                                if sub[:, j].any()]):
            evaluated[pos[r], j] = vals
            self.l[r, j] = np.sqrt(np.maximum(vals, 0.0))
        best = np.argmin(evaluated, axis=1)
        self.labels[rows] = best
        self.cost[rows] = evaluated[np.arange(len(rows)), best]
        self.u[rows] = self.l[rows, best]


def check_sqrt_metric(distance, X, seed, m=12, tol=1e-6):
    """Spot-check that ``sqrt(distance)`` behaves like a metric on ``m`` random rows.

    Returns the number of evaluations spent. Raises ValueError on a clear violation:
    a positive self-distance, asymmetry, or a broken triangle inequality.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(m, len(X)), replace=False)
    D = np.asarray(distance(X[idx], X[idx]), dtype=np.float64)
    R = np.sqrt(np.maximum(D, 0.0))
    scale = max(float(R.max()), np.finfo(float).tiny)
    problems = []
    if (np.diag(R) > tol * scale).any():
        problems.append("distance(x, x) > 0")
    if (np.abs(R - R.T) > tol * scale).any():
        problems.append("it is not symmetric")
    # R[i, k] <= R[i, j] + R[j, k] for all i, j, k.
    if (R[:, None, :] > R[:, :, None] + R[None, :, :] + tol * scale).any():
        problems.append("the triangle inequality fails")
    if problems:
        raise ValueError(
            "bounds='sqrt-metric' needs sqrt(distance) to be a metric, but on a sample of "
            f"X {', '.join(problems)}. Use bounds=None for this geometry."
        )
    return len(idx) ** 2
