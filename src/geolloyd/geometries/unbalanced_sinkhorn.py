"""Unbalanced entropic optimal transport between nonnegative measures, in PyTorch.

A point is a nonnegative measure on n fixed bins (any total mass, zeros allowed), an array
of shape ``(n_bins,)``; ``(n, ..., n_bins)`` holds several measures per point and the loss
sums over them (a product geometry, for example one measure over time per variable). The
bins share one ground ``cost``. Mass need not be conserved: creating or destroying it is
penalised by ``reg_m`` times a generalised KL divergence on each marginal (Chizat et al.
2018), the problem POT solves in ``ot.unbalanced.sinkhorn_unbalanced``.

- **Distance.** For the plan P of the entropic problem (regularisation ``reg``, POT's
  ``reg_type="entropy"``), the unregularised unbalanced cost
  ``<P, C> + reg_m KL(P 1 | a) + reg_m KL(Pᵀ 1 | b)``. It is POT's ``total_cost`` without
  the entropy term, so it tends to the exact unbalanced cost as ``reg`` shrinks. All
  (point, center, slice) problems of a batch are solved together, in the log domain, so
  empty bins and empty measures are safe.
- **Mean.** The fixed-support unbalanced barycenter of POT's
  ``barycenter_unbalanced_sinkhorn`` (Chizat et al. 2018), in the log domain and
  vectorised over the slices. Distance and mean come from the same entropic problem, but
  the pair is only approximately consistent, so the preset turns the inertia check off.
- **Choosing ``reg_m``.** Destroying mass m and creating it elsewhere costs about
  ``2 reg_m m`` at most, while transporting it costs ``m · cost``. So mass is moved only
  over ground costs below about ``2 reg_m``; for bins on a time axis with unit spacing,
  ``reg_m`` sets the largest shift (in steps) treated as "the same, but earlier or
  later".
"""
import numpy as np

from .._torch import _require_torch, _TorchBase
from .sinkhorn import _emit

CHECK_EVERY = 10
_FLOOR = 1e-12  # added to every bin, so that the logs stay finite


def _kl(p, q):
    """Generalised KL ``Σ p log(p/q) − p + q`` along the last axis."""
    torch = _require_torch()
    return (torch.special.xlogy(p, p) - torch.special.xlogy(p, q) - p + q).sum(-1)


def _uot_plans(la, lb, logK, fi, num_iter, stop_thr):
    """Log-domain unbalanced Sinkhorn on a batch: ``la (P, n)``, ``lb (P, n)`` log-masses,
    ``logK (n, n)``. Returns log-plans ``(P, n, n)`` and the number of unconverged problems.
    The scalings are POT's ``u = (a / Kv)^fi``, ``v = (b / Kᵀu)^fi``, in logs."""
    torch = _require_torch()
    lu = torch.zeros_like(la)
    lv = torch.zeros_like(lb)
    n_open = la.shape[0]
    for it in range(1, num_iter + 1):
        lu_prev, lv_prev = lu, lv
        lu = fi * (la - torch.logsumexp(logK[None] + lv[:, None, :], dim=2))
        lv = fi * (lb - torch.logsumexp(logK[None] + lu[:, :, None], dim=1))
        if it % CHECK_EVERY == 0 or it == num_iter:
            err = torch.maximum((lu - lu_prev).abs().amax(1), (lv - lv_prev).abs().amax(1))
            n_open = int((err > stop_thr).sum())
            if n_open == 0:
                break
    return lu[:, :, None] + logK[None] + lv[:, None, :], n_open


class _UnbalancedBase(_TorchBase):
    def __init__(self, cost, reg, reg_m, num_iter, stop_thr, chunk, device, dtype):
        super().__init__(device, dtype)
        self.cost = np.asarray(cost, dtype=np.float64)
        self.reg = float(reg)
        self.reg_m = float(reg_m)
        self.num_iter = int(num_iter)
        self.stop_thr = float(stop_thr)
        self.chunk = int(chunk)

    @property
    def fi(self):
        return self.reg_m / (self.reg_m + self.reg)

    def _C(self, X):
        torch = _require_torch()
        return self._cached("C", X.device, X.dtype,
                            lambda: torch.as_tensor(self.cost, device=X.device, dtype=X.dtype))

    def __repr__(self):
        return (f"{type(self).__name__}(cost=<{self.cost.shape[0]}x{self.cost.shape[1]}>, "
                f"reg={self.reg}, reg_m={self.reg_m}, device={self.device!r}, dtype={self.dtype!r})")


class UnbalancedSinkhornDistance(_UnbalancedBase):
    """Unregularised unbalanced cost at the entropic plan, summed over slices."""

    def _compute(self, X, centers):
        torch = _require_torch()
        nb = X.shape[-1]
        Xs = X.reshape(X.shape[0], -1, nb) + _FLOOR
        Cs = centers.reshape(centers.shape[0], -1, nb) + _FLOOR
        n, S, _ = Xs.shape
        k = Cs.shape[0]
        A = Xs[:, None].expand(n, k, S, nb).reshape(-1, nb)
        B = Cs[None].expand(n, k, S, nb).reshape(-1, nb)
        C = self._C(X)
        logK = -C / self.reg
        out, n_open = [], 0
        for lo in range(0, len(A), self.chunk):
            a, b = A[lo:lo + self.chunk], B[lo:lo + self.chunk]
            logP, o = _uot_plans(a.log(), b.log(), logK, self.fi, self.num_iter, self.stop_thr)
            n_open += o
            P = logP.exp()
            out.append((P * C).sum((1, 2)) + self.reg_m * (_kl(P.sum(2), a) + _kl(P.sum(1), b)))
        if n_open:
            _emit(1, f"{n_open} unbalanced Sinkhorn solve(s)")
        return torch.cat(out).reshape(n, k, S).sum(-1)


class UnbalancedSinkhornBarycenter(_UnbalancedBase):
    """POT's ``barycenter_unbalanced_sinkhorn``, log domain, all slices at once. ``init`` is ignored."""

    def _compute(self, X, weights=None, init=None):
        torch = _require_torch()
        nb = X.shape[-1]
        A = (X.reshape(X.shape[0], -1, nb) + _FLOOR).permute(1, 2, 0)            # (S, nb, n)
        S, _, n = A.shape
        w = (torch.full((n,), 1.0 / n, dtype=X.dtype, device=X.device) if weights is None
             else weights / weights.sum())
        lw = w.log()
        logK = -self._C(X) / self.reg                                            # (nb, nb)
        fi = self.fi
        lA = A.log()
        lv = torch.zeros_like(A)
        lq = torch.zeros(S, nb, dtype=X.dtype, device=X.device)
        converged = False
        for it in range(1, self.num_iter + 1):
            lq_prev = lq
            # u = (A / K v)^fi ; Ktu = Kᵀ u ; q = (Σ_i w_i Ktu_i^(1−fi))^(1/(1−fi)) ; v = (q / Ktu)^fi
            lu = fi * (lA - torch.logsumexp(logK[None, :, :, None] + lv[:, None, :, :], dim=2))
            lKtu = torch.logsumexp(logK.T[None, :, :, None] + lu[:, None, :, :], dim=2)
            lq = torch.logsumexp(lw + (1 - fi) * lKtu, dim=2) / (1 - fi)
            lv = fi * (lq[:, :, None] - lKtu)
            if it % CHECK_EVERY == 0 and it > 10:
                q, qp = lq.exp(), lq_prev.exp()
                err = (q - qp).abs().amax(1) / torch.clamp(torch.maximum(q.amax(1), qp.amax(1)), min=1.0)
                if bool((err < self.stop_thr).all()):
                    converged = True
                    break
        if not converged:
            _emit(1, "an unbalanced barycenter solve")
        return lq.exp().reshape(X.shape[1:])


class MassShift:
    """Per-cluster center movement as the L1 change of its bins, summed over slices.

    Not the entropic distance, whose bias keeps ``d(c, c)`` above zero, so that no
    tolerance near convergence could be met.
    """

    def __call__(self, new, old):
        return np.array([float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).sum())
                         for a, b in zip(new, old)])

    def __repr__(self):
        return "MassShift()"


class ValidateMeasures:
    """Finite, nonnegative points of shape ``(n, ..., n_bins)``."""

    def __init__(self, n_bins):
        self.n_bins = n_bins

    def __call__(self, X):
        X = np.asarray(X)
        if X.ndim < 2 or X.shape[-1] != self.n_bins:
            raise ValueError(f"X must have shape (n, ..., {self.n_bins}); got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")
        if (X < 0).any():
            raise ValueError("measures must be nonnegative")


def unbalanced_sinkhorn(cost, reg=0.05, reg_m=1.0, num_iter=1000, stop_thr=1e-6,
                        chunk=2 ** 20, device=None, dtype="float64"):
    """Unbalanced entropic-OT k-means on nonnegative measures: ``GeoLloyd(k, **unbalanced_sinkhorn(C))``.

    Parameters
    ----------
    cost : array of shape (n_bins, n_bins)
        Ground cost between the bins, nonnegative. For bins on a line,
        ``grid_cost_matrix((n_bins,), metric="euclidean", normalize=False)`` gives W1 in
        bin steps.
    reg : float
        Entropic regularisation, in cost units. Small values approach exact unbalanced OT
        and need more iterations; log-domain, so they stay stable.
    reg_m : float
        Marginal relaxation: KL penalty on creating or destroying mass (see the module
        docstring for how it trades against transport).
    num_iter, stop_thr
        Iteration cap and tolerance (largest change of the log-scalings for the distance,
        relative change of the barycenter for the mean, as in POT).
    chunk : int
        Problems (point, center, slice) solved at once.
    device, dtype
        As in :func:`~geolloyd.geometries.sinkhorn_torch`. float64 is the default: the
        problems are small, and masses near zero sit far apart in log space.

    Returns a dict with ``distance``, ``mean``, ``validate``, ``center_shift`` (the L1
    change of a center's bins, :class:`MassShift`), ``center_tol=1e-3`` and
    ``inertia_rtol=None``.
    """
    _require_torch()
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"cost must be a square matrix, got shape {cost.shape}")
    if (cost < 0).any() or not np.isfinite(cost).all():
        raise ValueError("cost must be finite and nonnegative")
    if not (reg > 0 and reg_m > 0):
        raise ValueError("reg and reg_m must be positive")
    args = (cost, reg, reg_m, num_iter, stop_thr, chunk, device, dtype)
    return {
        "distance": UnbalancedSinkhornDistance(*args),
        "mean": UnbalancedSinkhornBarycenter(*args),
        "validate": ValidateMeasures(cost.shape[0]),
        "center_shift": MassShift(),
        "center_tol": 1e-3,
        "inertia_rtol": None,
    }
