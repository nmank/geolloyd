"""Distance and median kernels: PyTorch on the CPU when it is installed, else scipy/numpy.

Both paths compute in float64 and return numpy arrays. The L1 distances and the median are
identical on both: the median is ``np.median``'s, the midpoint of the two middle values for
an even count. The squared Euclidean distance is summed directly per pair in PyTorch, while
the fallback keeps the faster BLAS expansion ``‖a‖² − 2a·b + ‖b‖²``, so the two agree to
round-off (the direct sum is the more accurate).
PyTorch's kernels run on all its intra-op threads, which is where the speed comes from; on
one thread they are slower than scipy's. ``backend="threads"`` then adds little (see
``bench/new_geometries.py``).

PyTorch is imported on first use, never by ``import geolloyd``. Set the environment
variable ``GEOLLOYD_DISABLE_TORCH=1`` to use scipy/numpy even when it is installed.
"""
import os

import numpy as np
from scipy.spatial.distance import cdist

_TORCH = None  # the module once imported, False when it is not installed


def _torch():
    """The torch module, or None when it is disabled or not installed."""
    global _TORCH
    if os.environ.get("GEOLLOYD_DISABLE_TORCH"):
        return None
    if _TORCH is None:
        try:
            import torch
        except ImportError:
            _TORCH = False
        else:
            _TORCH = torch
    return _TORCH or None


def _tensor(torch, A):
    # from_numpy warns on read-only arrays (memmaps); copying those is thread-safe, unlike
    # silencing the warning
    return torch.from_numpy(np.require(A, np.float64, ["C_CONTIGUOUS", "WRITEABLE"]))


def cdist_l1(A, B):
    """L1 distance between the rows of ``A`` (n, d) and ``B`` (k, d) -> (n, k)."""
    torch = _torch()
    if torch is None:
        return cdist(A, B, "cityblock")
    return torch.cdist(_tensor(torch, A), _tensor(torch, B), p=1).numpy()


def cdist_sqeuclidean(A, B):
    """Squared Euclidean distance between the rows of ``A`` (n, d) and ``B`` (k, d) -> (n, k)."""
    torch = _torch()
    if torch is None:
        # BLAS expansion: faster than scipy's direct sum, exact up to cancellation round-off
        D = (A * A).sum(axis=1)[:, None] - 2.0 * A @ B.T + (B * B).sum(axis=1)[None, :]
        return np.maximum(D, 0.0)
    D = torch.cdist(_tensor(torch, A), _tensor(torch, B), p=2,
                    compute_mode="donot_use_mm_for_euclid_dist")
    return (D * D).numpy()


def median(F):
    """Column-wise median of ``F`` (n, d) -> (d,), as ``np.median(F, axis=0)``.

    ``torch.median`` returns the lower of the two middle values, so it serves odd counts;
    an even count needs both middles, taken from one sort. Both run along contiguous rows
    of the transposed array, which is much faster than along columns.
    """
    torch = _torch()
    if torch is None:
        return np.median(F, axis=0)
    n = len(F)
    T = _tensor(torch, np.asarray(F, dtype=np.float64).T)
    if n % 2:
        return torch.median(T, dim=1).values.numpy()
    S = torch.sort(T, dim=1).values
    return (0.5 * (S[:, n // 2 - 1] + S[:, n // 2])).numpy()
