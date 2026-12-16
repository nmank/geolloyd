"""Entropic optimal transport between histograms in PyTorch (``geolloyd[torch]``).

``sinkhorn_torch`` is ``sinkhorn(..., batched=True)`` with ``method="sinkhorn_log"``
moved to PyTorch, for a GPU and for gradients. The distance is the batched plain
Sinkhorn iteration of :class:`~geolloyd.geometries.sinkhorn.BatchedSinkhornDistance` and
the mean the vectorised log-domain barycenter of
:func:`~geolloyd.geometries.sinkhorn._log_barycenter`, step for step, so in float64 they
agree with the numpy preset to round-off.

Both are dual-mode (see :mod:`geolloyd._torch`): with tensors they return tensors and
autograd differentiates through the iterations (unrolled), which is the exact gradient of
the returned value. Memory then grows with iterations x problems.
"""
import numpy as np

from .._torch import _require_torch, _TorchBase
from .sinkhorn import (
    BATCHED_MAX_RATIO,
    CENTER_TOL,
    EMDShift,
    ValidateHistograms,
    _emit,
    _require_ot,
)

# float32 limits, measured like BATCHED_MAX_RATIO: float32 against float64 on the 6x7
# grid (Euclidean and squared-Euclidean costs; 300 histograms x 8 centers, 7 member sets
# of 1 to 200 histograms; CPU and CUDA).
# * cost.max() / reg: up to 80 float32 stayed within 2e-6 of float64 with no label flips.
#   At 100 exp(-C / reg) is subnormal in float32 and barycenters were off by 5e-4; at 150
#   both solvers went non-finite. 60 keeps clear of the subnormal range.
# * stop_thr, at ratios up to 60: every distance solve converged at 1e-7 (some never did
#   from 3e-8 down), and every barycenter at 1e-6 (at 3e-7, 6 of 7 stalled at a ratio of
#   60). These floors are also the float32 defaults.
FLOAT32_MAX_RATIO = 60.0
FLOAT32_MIN_STOP_THR_DISTANCE = 1e-7
FLOAT32_MIN_STOP_THR_BARYCENTER = 1e-6

CHECK_EVERY = 10
_FLOOR = 1e-16


def _sinkhorn_cost(X, C, K, KC, num_iter, stop_thr):
    """Transport cost of every (row, center) pair; returns ``(cost (B, k), n_capped)``.

    BatchedSinkhornDistance's iteration: problem p = i * k + j, v then u, the b-marginal
    error checked every CHECK_EVERY iterations, and each problem stopping on its own.
    Finished problems are set aside rather than written into place, which keeps the
    graph free of in-place updates.
    """
    torch = _require_torch()
    B, n = X.shape
    k = C.shape[0]
    a = X.repeat_interleave(k, dim=0)
    b = C.repeat(B, 1)
    ua = torch.full_like(a, 1.0 / n)
    va = torch.full_like(b, 1.0 / n)
    idx = torch.arange(B * k, device=X.device)
    aa, ba = a, b
    KT = K.T
    done_parts = []
    for it in range(num_iter):
        va = ba / (ua @ K)
        # a / (K v), not (K / a) v: a zero bin gives u = 0, not 1/0.
        ua = aa / (va @ KT)
        if it % CHECK_EVERY == 0:
            with torch.no_grad():
                if not (torch.isfinite(ua).all() and torch.isfinite(va).all()):
                    raise FloatingPointError("non-finite Sinkhorn scaling")
                done = torch.linalg.vector_norm(va * (ua @ K) - ba, dim=1) < stop_thr
            if done.any():
                done_parts.append((idx[done], ua[done], va[done]))
                keep = ~done
                idx, ua, va, aa, ba = idx[keep], ua[keep], va[keep], aa[keep], ba[keep]
                if idx.numel() == 0:
                    break
    n_capped = int(idx.numel())
    done_parts.append((idx, ua, va))
    order = torch.argsort(torch.cat([p[0] for p in done_parts]))
    u = torch.cat([p[1] for p in done_parts])[order]
    v = torch.cat([p[2] for p in done_parts])[order]
    if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
        raise FloatingPointError("non-finite Sinkhorn scaling")
    return ((u @ KC) * v).sum(dim=1).reshape(B, k), n_capped


def _log_barycenter(A, K, weights, num_iter, stop_thr, floor=_FLOOR):
    """geolloyd.geometries.sinkhorn._log_barycenter in torch; returns ``(bary, ii, converged)``.

    The column max-shifts are detached: they cancel exactly, so the gradient is unchanged
    and the graph smaller. The stopping error is computed without gradients.
    """
    torch = _require_torch()
    n = A.shape[1]
    if weights is None:
        w = torch.full((n,), 1.0 / n, dtype=A.dtype, device=A.device)
    else:
        w = weights
        if tuple(w.shape) != (n,):
            raise ValueError(f"weights must have shape ({n},), got {tuple(w.shape)}")
    logA = torch.log(A + floor)
    G = torch.zeros_like(logA)
    KT = K.T
    converged = False
    for ii in range(num_iter):
        m = G.max(dim=0).values.detach()
        F = logA - (m + torch.log(K @ torch.exp(G - m)))
        m2 = F.max(dim=0).values.detach()
        log_KU = m2 + torch.log(KT @ torch.exp(F - m2))
        log_bar = log_KU @ w
        if ii % 10 == 1:
            with torch.no_grad():
                # correction=0: numpy's (population) std, which POT's stopping rule uses.
                err = float(torch.exp(G + log_KU).std(dim=1, correction=0).sum())
            if err < stop_thr:
                converged = True
                break
        G = log_bar[:, None] - log_KU
    if not torch.isfinite(log_bar).all():
        raise FloatingPointError("non-finite barycenter potential")
    return torch.exp(log_bar), ii, converged


class _TorchSinkhornBase(_TorchBase):
    def __init__(self, cost, reg, num_iter, stop_thr, device=None, dtype="float64"):
        super().__init__(device, dtype)
        self.cost = np.asarray(cost, dtype=np.float64)
        self.reg = float(reg)
        self.num_iter = int(num_iter)
        self.stop_thr = float(stop_thr)

    MIN_STOP_THR_FLOAT32 = None

    def _check(self, torch, t):
        """Refuse a dtype, ratio, stop_thr or matmul precision the solver is not safe at."""
        ratio = float(self.cost.max()) / self.reg
        if t.dtype == torch.float64:
            limit = BATCHED_MAX_RATIO
        elif t.dtype == torch.float32:
            limit = FLOAT32_MAX_RATIO
            if self.stop_thr < self.MIN_STOP_THR_FLOAT32:
                raise ValueError(
                    f"stop_thr={self.stop_thr:g} is below what float32 can reach here "
                    f"({self.MIN_STOP_THR_FLOAT32:g}); solves would run to num_iter. Use a "
                    "larger stop_thr or float64."
                )
            if t.device.type == "cuda" and _tf32_enabled(torch):
                raise ValueError(
                    "float32 Sinkhorn on CUDA needs full-precision matmuls, but TF32 is "
                    "enabled. Call torch.set_float32_matmul_precision('highest') (and "
                    "torch.backends.cuda.matmul.allow_tf32 = False), or use float64."
                )
        else:
            raise TypeError(f"torch Sinkhorn needs float32 or float64 tensors, got {t.dtype}")
        if ratio > limit:
            raise ValueError(
                f"cost.max() / reg = {ratio:.3g} exceeds {limit:g} for {t.dtype}: the kernel "
                "exp(-cost / reg) loses accuracy and then underflows. Use a larger reg, or "
                "float64."
            )

    def _kernels(self, torch, t):
        def build():
            C = torch.as_tensor(self.cost, device=t.device, dtype=torch.float64)
            K = torch.exp(-C / self.reg)
            return K.to(t.dtype), (K * C).to(t.dtype)

        return self._cached("K", t.device, t.dtype, build)

    def __repr__(self):
        return (f"{type(self).__name__}(cost=<{self.cost.shape[0]}x{self.cost.shape[1]}>, "
                f"reg={self.reg}, num_iter={self.num_iter}, stop_thr={self.stop_thr}, "
                f"device={self.device!r}, dtype={self.dtype!r})")


def _tf32_enabled(torch):
    matmul = torch.backends.cuda.matmul
    return (torch.get_float32_matmul_precision() != "highest"
            or bool(getattr(matmul, "allow_tf32", False))
            or getattr(matmul, "fp32_precision", "none") == "tf32")


class TorchSinkhornDistance(_TorchSinkhornBase):
    """Entropic OT cost of each histogram to every center, all pairs together, in torch."""

    @property
    def MIN_STOP_THR_FLOAT32(self):
        return FLOAT32_MIN_STOP_THR_DISTANCE

    def _compute(self, X, centers):
        torch = _require_torch()
        self._check(torch, X)
        K, KC = self._kernels(torch, X)
        try:
            out, n_capped = _sinkhorn_cost(X, centers, K, KC, self.num_iter, self.stop_thr)
        except FloatingPointError as exc:
            raise FloatingPointError(
                f"torch Sinkhorn hit a numerical error ({exc}) with cost.max() / reg = "
                f"{self.cost.max() / self.reg:.3g}. Use a larger reg, or float64."
            ) from None
        _emit(n_capped, "a Sinkhorn solve")
        return out


class TorchSinkhornBarycenter(_TorchSinkhornBase):
    """Entropic Wasserstein barycenter (POT's log-domain iteration, vectorised) in torch.
    ``init`` is ignored, as in the numpy preset."""

    @property
    def MIN_STOP_THR_FLOAT32(self):
        return FLOAT32_MIN_STOP_THR_BARYCENTER

    def _compute(self, X, weights=None, init=None):
        torch = _require_torch()
        self._check(torch, X)
        K, _ = self._kernels(torch, X)
        if weights is not None:
            weights = weights / weights.sum()
        try:
            bary, _, converged = _log_barycenter(X.T, K, weights, self.num_iter, self.stop_thr)
        except FloatingPointError as exc:
            raise FloatingPointError(
                f"torch barycenter hit a numerical error ({exc}) with cost.max() / reg = "
                f"{self.cost.max() / self.reg:.3g}. Use a larger reg, or float64."
            ) from None
        _emit(int(not converged), "a barycenter solve")
        return bary


def sinkhorn_torch(cost, reg=0.1, num_iter=3000, stop_thr=None, device=None,
                   dtype="float64"):
    """Entropic-OT k-means on histograms, computed in PyTorch.

    The torch counterpart of ``sinkhorn(cost, reg, batched=True)``: the same distance and
    the same (vectorised log-domain) barycenter, agreeing with it to round-off in float64.

    Parameters
    ----------
    cost, reg, num_iter
        As in :func:`~geolloyd.geometries.sinkhorn.sinkhorn`.
    stop_thr : float or None
        None means 1e-7 in float64, and in float32 each solver's floor:
        ``FLOAT32_MIN_STOP_THR_DISTANCE`` (1e-7) for the distance and
        ``FLOAT32_MIN_STOP_THR_BARYCENTER`` (1e-6) for the barycenter, below which
        float32 solves stop converging. A value passed applies to both, so in float32 it
        must be at least the larger floor.
    device : str or None
        None: cuda if available, else cpu, resolved at call time. On CUDA, fit with
        ``backend="serial"`` (or ``"threads"``) and a large ``batch_size``.
    dtype : {"float64", "float32"}
        float32 is opt-in: it needs ``cost.max() / reg <= FLOAT32_MAX_RATIO`` (float64:
        ``BATCHED_MAX_RATIO``), a ``stop_thr`` of at least the float32 floors, and, on
        CUDA, TF32 matmuls switched off.

    Returns the dict of :func:`~geolloyd.geometries.sinkhorn.sinkhorn`, with the torch
    distance and mean (exact ``emd2`` center shift, zero bins accepted).
    """
    _require_torch()
    _require_ot()
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"cost must be a square matrix, got shape {cost.shape}")
    if (cost < 0).any() or not np.isfinite(cost).all():
        raise ValueError("cost must be finite and nonnegative")
    if int(num_iter) < 1:
        raise ValueError(f"num_iter must be at least 1, got {num_iter}")
    if stop_thr is not None:
        stop_d = stop_b = float(stop_thr)
    elif dtype == "float32":
        stop_d, stop_b = FLOAT32_MIN_STOP_THR_DISTANCE, FLOAT32_MIN_STOP_THR_BARYCENTER
    else:
        stop_d = stop_b = 1e-7
    distance = TorchSinkhornDistance(cost, reg, num_iter, stop_d, device, dtype)
    mean = TorchSinkhornBarycenter(cost, reg, num_iter, stop_b, device, dtype)
    # Refuse an unsafe ratio or stop_thr now rather than mid-fit (TF32 is checked per call).
    torch = _require_torch()
    probe = torch.empty(0, dtype=getattr(torch, dtype))
    for part in (distance, mean):
        part._check(torch, probe)
    return {
        "distance": distance,
        "mean": mean,
        "validate": ValidateHistograms(cost.shape[0], allow_zero_bins=True, unit_mass=True),
        "center_shift": EMDShift(cost),
        "center_tol": CENTER_TOL,
        "inertia_rtol": None,
    }
