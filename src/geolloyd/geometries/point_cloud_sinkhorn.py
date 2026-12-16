"""Entropic optimal transport between point clouds, in PyTorch (``geolloyd[torch]``).

A point is a cloud of m points in R^d with uniform weights 1/m, an array of shape
``(m, d)``; leading dimensions ``(..., m, d)`` hold several clouds per point, and the loss
sums over them (a product geometry). The ground cost is the squared Euclidean distance
between cloud points, so for a time series one can use the points ``(α t, x_t)``: α sets
what one step in time costs against a unit change in value. With α large, OT can only
match equal times and the loss is ``Σ_t ‖x_t − c_t‖² / m``, the Euclidean one; with α
small, time is ignored.

- **Distance.** The transport cost ``<P, C>`` of the entropic plan P (log-domain
  Sinkhorn, Cuturi 2013), all (point, center, cloud) problems of a batch at once. As in
  :func:`~geolloyd.geometries.sinkhorn.sinkhorn`, it reports the transport cost, not the
  regularised objective, and ``d(x, x) > 0`` by an amount that shrinks with ``reg``.
- **Mean.** The free-support entropic barycenter with m support points of weight 1/m
  (Cuturi & Doucet 2014, Algorithm 2): from ``init`` (the previous center) or the
  members' pointwise mean, repeat ``Y ← Σ_i w_i m P_i X_i`` with P_i the entropic plan
  from Y to member i. Each step is the barycentric projection that minimises the summed
  transport cost for fixed plans, so the pair is consistent only approximately; the
  preset turns the inertia check off.
- **Stopping.** Center movement is the *exact* squared 2-Wasserstein distance: between
  two uniform clouds of equal size the optimal plan is a permutation, found with
  ``scipy.optimize.linear_sum_assignment``. It is zero when a center does not move,
  which the entropic cost is not.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .._torch import _require_torch, _TorchBase
from .sinkhorn import _emit

CHECK_EVERY = 10
EPS_SCALING = (0.5, 10)  # regularisation factor per stage, Sinkhorn steps per stage


def _sq_cost(X, Y):
    """``(P, m, d), (P, n, d) -> (P, m, n)`` squared Euclidean costs, summed directly."""
    return ((X[:, :, None, :] - Y[:, None, :, :]) ** 2).sum(-1)


def _plans(C, reg, num_iter, stop_thr, eps_scaling=EPS_SCALING):
    """Log-domain Sinkhorn with uniform marginals on a batch of costs ``(P, m, n)``.

    Returns the plans and the number of problems still above ``stop_thr`` (L1 error of
    the row marginals) at ``num_iter``. All problems iterate together; the batch stops
    when every one is within tolerance.

    With ``eps_scaling`` (factor, steps per stage), the potentials are first iterated at
    regularisations ``C.max() · factor^s`` down to ``reg``, a few steps each, and carried
    over (they are in cost units, so they stay valid). This leaves the fixed point
    unchanged but cuts the iterations needed when ``C.max() / reg`` is large.
    """
    torch = _require_torch()
    P, m, n = C.shape
    la, lb = -np.log(m), -np.log(n)
    f = torch.zeros(P, m, dtype=C.dtype, device=C.device)
    g = torch.zeros(P, n, dtype=C.dtype, device=C.device)

    def step(f, g, eps):
        f = eps * (la - torch.logsumexp((g[:, None, :] - C) / eps, dim=2))
        g = eps * (lb - torch.logsumexp((f[:, :, None] - C) / eps, dim=1))
        return f, g

    if eps_scaling:
        factor, per_stage = eps_scaling
        eps = float(C.max())
        while eps * factor > reg:
            eps *= factor
            for _ in range(per_stage):
                f, g = step(f, g, eps)
    Cr = C / reg
    n_open = P
    for it in range(1, num_iter + 1):
        f, g = step(f, g, reg)
        if it % CHECK_EVERY == 0 or it == num_iter:
            logP = (f[:, :, None] + g[:, None, :]) / reg - Cr
            err = (torch.exp(torch.logsumexp(logP, dim=2)) - 1.0 / m).abs().sum(1)
            n_open = int((err > stop_thr).sum())
            if n_open == 0:
                break
    return torch.exp((f[:, :, None] + g[:, None, :]) / reg - Cr), n_open


def _flat_clouds(A):
    """``(n, ..., m, d) -> (n, S, m, d)`` with S the product of the middle dimensions."""
    return A.reshape(A.shape[0], -1, A.shape[-2], A.shape[-1])


class _PointCloudBase(_TorchBase):
    def __init__(self, reg, num_iter, stop_thr, eps_scaling, chunk, device, dtype):
        super().__init__(device, dtype)
        self.reg = float(reg)
        self.num_iter = int(num_iter)
        self.stop_thr = float(stop_thr)
        self.eps_scaling = eps_scaling
        self.chunk = int(chunk)

    def __repr__(self):
        return (f"{type(self).__name__}(reg={self.reg}, num_iter={self.num_iter}, "
                f"device={self.device!r}, dtype={self.dtype!r})")


class PointCloudSinkhornDistance(_PointCloudBase):
    """Summed entropic transport cost of each point's clouds to every center's clouds.

    Problems are solved ``chunk`` at a time (one problem = one cloud pair) to bound memory.
    """

    def _compute(self, X, centers):
        torch = _require_torch()
        Xc, Cc = _flat_clouds(X), _flat_clouds(centers)
        n, S, m, d = Xc.shape
        k = Cc.shape[0]
        # problem order (i, j, s): point i, center j, cloud s
        A = Xc[:, None].expand(n, k, S, m, d).reshape(-1, m, d)
        B = Cc[None].expand(n, k, S, m, d).reshape(-1, m, d)
        out, n_open = [], 0
        for lo in range(0, len(A), self.chunk):
            C = _sq_cost(A[lo:lo + self.chunk], B[lo:lo + self.chunk])
            P, o = _plans(C, self.reg, self.num_iter, self.stop_thr, self.eps_scaling)
            out.append((P * C).sum((1, 2)))
            n_open += o
        if n_open:
            _emit(1, f"{n_open} point-cloud Sinkhorn solve(s)")
        return torch.cat(out).reshape(n, k, S).sum(-1)


class PointCloudSinkhornBarycenter(_PointCloudBase):
    """Free-support entropic barycenter of the members' clouds, m uniform support points."""

    def __init__(self, reg, num_iter, stop_thr, eps_scaling, chunk, device, dtype, bary_iter,
                 bary_tol):
        super().__init__(reg, num_iter, stop_thr, eps_scaling, chunk, device, dtype)
        self.bary_iter = int(bary_iter)
        self.bary_tol = float(bary_tol)

    def _compute(self, X, weights=None, init=None):
        torch = _require_torch()
        Xc = _flat_clouds(X)
        n, S, m, d = Xc.shape
        w = (torch.full((n,), 1.0 / n, dtype=X.dtype, device=X.device) if weights is None
             else weights / weights.sum())
        Y = Xc.mul(w[:, None, None, None]).sum(0) if init is None else _flat_clouds(init[None])[0]
        n_open = 0
        for _ in range(self.bary_iter):
            Y_new = torch.zeros_like(Y)
            for lo in range(0, n, max(1, self.chunk // S)):
                Xi = Xc[lo:lo + max(1, self.chunk // S)]                       # (b, S, m, d)
                b = len(Xi)
                Yb = Y[None].expand(b, S, m, d).reshape(-1, m, d)
                P, o = _plans(_sq_cost(Yb, Xi.reshape(-1, m, d)), self.reg, self.num_iter,
                              self.stop_thr, self.eps_scaling)
                n_open += o
                # Barycentric projection. Divide by each row's own mass: Sinkhorn meets
                # the row marginal (1/m) only to stop_thr, and scaling by m instead would
                # scale every support point about the origin, so the barycenter would
                # not follow a translation of the data.
                rows = P.sum(-1, keepdim=True)                                   # (b*S, m, 1)
                if not bool(((rows > 0) & torch.isfinite(rows)).all()):
                    raise FloatingPointError(
                        "a point-cloud barycenter transport plan has a row with zero or "
                        "non-finite mass, so that support point has no projection. "
                        "Increase reg, rescale the coordinates, or use dtype='float64'."
                    )
                proj = (P @ Xi.reshape(-1, m, d)) / rows                         # (b*S, m, d)
                Y_new += (proj.reshape(b, S, m, d) * w[lo:lo + b, None, None, None]).sum(0)
            moved = float((Y_new - Y).abs().max())
            Y = Y_new
            if moved < self.bary_tol:
                break
        if n_open:
            _emit(1, f"{n_open} barycenter Sinkhorn solve(s)")
        return Y.reshape(X.shape[1:])


class ExactW2Shift:
    """Per-cluster movement as the exact squared 2-Wasserstein distance, summed over clouds.

    Uniform clouds of equal size: the optimal plan is a permutation (Birkhoff), so each
    cloud pair is one ``linear_sum_assignment`` on its m x m cost.
    """

    def __call__(self, new, old):
        out = []
        for a, b in zip(new, old):
            A = np.asarray(a, dtype=np.float64)
            B = np.asarray(b, dtype=np.float64)
            A = A.reshape(-1, A.shape[-2], A.shape[-1])
            B = B.reshape(-1, B.shape[-2], B.shape[-1])
            total = 0.0
            for x, y in zip(A, B):
                C = ((x[:, None] - y[None]) ** 2).sum(-1)
                r, c = linear_sum_assignment(C)
                total += C[r, c].mean()
            out.append(total)
        return np.array(out)

    def __repr__(self):
        return "ExactW2Shift()"


class ValidateClouds:
    """Finite points of shape ``(n, ..., m, d)``, with m >= 1 and d >= 1."""

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim < 3:
            raise ValueError(f"X must hold point clouds, shape (n, ..., m, d); got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")


def point_cloud_sinkhorn(reg=1.0, num_iter=100, stop_thr=1e-3, eps_scaling=EPS_SCALING,
                         bary_iter=5, bary_tol=1e-3, chunk=2 ** 20, device=None,
                         dtype="float32"):
    """Entropic-OT k-means on uniform point clouds: ``GeoLloyd(k, **point_cloud_sinkhorn())``.

    Parameters
    ----------
    reg : float
        Entropic regularisation, in the units of the squared-Euclidean cost. Keep it well
        below the cost differences that matter (it blurs plans and adds a positive bias of
        order ``reg`` to every distance), and scale the coordinates rather than ``reg``.
    num_iter, stop_thr
        Sinkhorn iteration cap at ``reg`` and tolerance on the row-marginal L1 error
        (masses sum to 1). Log-domain, so small ``reg`` is stable even in float32. The
        transport cost converges much faster than the worst marginal (on 10-point clouds
        with costs up to 700 and ``reg=1``, 20 iterations after ε-scaling put it within
        0.3% of the converged value; ``bench/new_geometries.py``), so the defaults favour
        speed.
    eps_scaling : (float, int) or None
        ε-scaling schedule (factor, steps per stage) run before the iterations at ``reg``;
        None turns it off. It leaves the fixed point unchanged.
    bary_iter, bary_tol
        Fixed-point steps of the barycenter per call, and the largest coordinate movement
        at which it stops early. ``GeoLloyd`` passes the previous center as ``init``, so
        the steps accumulate over the fit; a few per call suffice, and the barycenter is
        most of the cost of a fit (on 4,000 members, 5 steps took a quarter of the time of
        20; ``bench/new_geometries.py``).
    chunk : int
        Cloud pairs solved at once (memory: about ``6 * chunk * m * m`` floats).
    device, dtype
        As in :func:`~geolloyd.geometries.sinkhorn_torch`. On CUDA, fit with
        ``backend="serial"`` and a large ``batch_size``.

    Returns a dict with ``distance``, ``mean``, ``validate``, ``center_shift`` (exact W2²,
    see :class:`ExactW2Shift`), ``center_tol`` and ``inertia_rtol=None``: the entropic pair
    is consistent only approximately.
    """
    _require_torch()
    if not reg > 0:
        raise ValueError(f"reg must be positive, got {reg}")
    args = (reg, num_iter, stop_thr, eps_scaling, chunk, device, dtype)
    return {
        "distance": PointCloudSinkhornDistance(*args),
        "mean": PointCloudSinkhornBarycenter(*args, bary_iter, bary_tol),
        "validate": ValidateClouds(),
        "center_shift": ExactW2Shift(),
        "center_tol": 1e-4,
        "inertia_rtol": None,
    }
