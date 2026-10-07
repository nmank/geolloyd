"""External reference points, on matched geometries only.

* pyRiemann ``Kmeans(metric="riemann")`` for SPD-AIRM (the same geometry);
* scikit-learn ``KMeans`` for Euclidean (a correctness check; it will be faster);
* a naive POT loop (``naive.naive_lloyd`` with the Sinkhorn callables) and an OTT-JAX
  Lloyd loop on CPU for Sinkhorn. OTT-JAX on GPU is not tested here.
"""
import numpy as np


def sklearn_kmeans(X, init, max_iter=20, **_):
    from sklearn.cluster import KMeans

    model = KMeans(len(init), init=init, n_init=1, max_iter=max_iter).fit(X)
    return model.labels_, model.cluster_centers_, model.n_iter_


def pyriemann_kmeans(X, init, max_iter=20, n_jobs=1, **_):
    from pyriemann.clustering import Kmeans

    model = Kmeans(len(init), metric="riemann", init=init, n_init=1, max_iter=max_iter,
                   n_jobs=n_jobs).fit(X)
    labels = model.predict(X)
    centers = model.centroids() if callable(getattr(model, "centroids", None)) else model.centroids_
    return labels, np.asarray(centers), getattr(model, "n_iter_", -1)


def ott_lloyd(X, init, cost, reg=0.1, max_iter=20, center_tol=9e-5, center_patience=3,
              stop_thr=1e-7, num_iter=3000, **_):
    """Lloyd with OTT-JAX: vmapped Sinkhorn transport costs, FixedBarycenter updates.

    Same reg, iteration caps and stopping rule (max exact emd2 shift, via POT) as the
    engine's Sinkhorn preset. Runs in float64.
    """
    import jax
    import jax.numpy as jnp
    import ot
    from ott.geometry import geometry
    from ott.problems.linear import barycenter_problem, linear_problem
    from ott.solvers.linear import discrete_barycenter, sinkhorn

    jax.config.update("jax_enable_x64", True)
    geom = geometry.Geometry(cost_matrix=jnp.asarray(cost), epsilon=reg)
    solver = sinkhorn.Sinkhorn(threshold=stop_thr, max_iterations=num_iter)

    @jax.jit
    def costs(Xj, Cj):
        def one(a, b):
            return solver(linear_problem.LinearProblem(geom, a=a, b=b)).primal_cost
        return jax.vmap(lambda a: jax.vmap(lambda b: one(a, b))(Cj))(Xj)

    bary_solver = discrete_barycenter.FixedBarycenter(threshold=stop_thr,
                                                      max_iterations=num_iter)

    def barycenter(members):
        problem = barycenter_problem.FixedBarycenterProblem(geom, jnp.asarray(members))
        return np.asarray(bary_solver(problem).histogram)

    Xj = jnp.asarray(X)
    centers = np.array(init, dtype=float)
    streak = it = 0
    while streak < center_patience and it < max_iter:
        labels = np.asarray(jnp.argmin(costs(Xj, jnp.asarray(centers)), axis=1))
        prev = centers.copy()
        for j in range(len(centers)):
            if (labels == j).any():
                centers[j] = barycenter(X[labels == j])
        if it > 0:
            shift = max(ot.emd2(p / p.sum(), c / c.sum(), cost) for p, c in zip(prev, centers))
            streak = streak + 1 if shift < center_tol else 0
        it += 1
    labels = np.asarray(jnp.argmin(costs(Xj, jnp.asarray(centers)), axis=1))
    return labels, centers, it
