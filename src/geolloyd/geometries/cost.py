"""Ground-cost matrices for histograms on regular grids (numpy only)."""
import numpy as np

_METRICS = ("sqeuclidean", "euclidean")


def _axis_coords(n, step):
    """Bin coordinates along one axis: unit spacing (None), a scalar width, or coordinates."""
    if step is None:
        return np.arange(n, dtype=float)
    if np.isscalar(step):
        return np.arange(n, dtype=float) * float(step)
    coords = np.asarray(step, dtype=float)
    if coords.shape != (n,):
        raise ValueError(f"spacing coordinates must have shape ({n},), got {coords.shape}")
    return coords


def grid_cost_matrix(shape, metric="sqeuclidean", normalize=True, spacing=None):
    """Pairwise ground cost between the bins of an n-D grid, in flattened (C) order.

    A 2-D histogram of shape ``(6, 7)`` flattened to 42 bins needs
    ``grid_cost_matrix((6, 7))``, not a 1-D cost on 42 bins: the 1-D cost puts the end of
    one grid row next to the start of the following one.

    Parameters
    ----------
    shape : int or tuple of int
        Grid shape; the matrix has ``prod(shape)`` rows.
    metric : {"sqeuclidean", "euclidean"}
        ``"sqeuclidean"`` (W2-type cost, the usual choice for barycenters) or
        ``"euclidean"`` (W1-type). ``grid_cost_matrix((n,), metric="euclidean")`` is the
        research code's default 1-D cost.
    normalize : bool
        Divide by the largest entry, so costs lie in [0, 1].
    spacing : None or sequence, one entry per axis
        Each entry is a scalar bin width, or an array of ``shape[i]`` bin coordinates.
        None means unit spacing on every axis.
    """
    shape = (int(shape),) if np.isscalar(shape) else tuple(int(s) for s in shape)
    if not shape or any(s < 1 for s in shape):
        raise ValueError(f"shape must be a non-empty tuple of positive ints, got {shape}")
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
    if spacing is None:
        spacing = [None] * len(shape)
    if len(spacing) != len(shape):
        raise ValueError(f"spacing needs one entry per axis ({len(shape)}), got {len(spacing)}")

    axes = [_axis_coords(n, step) for n, step in zip(shape, spacing)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    diff = grid[:, None, :] - grid[None, :, :]
    C = np.einsum("ijd,ijd->ij", diff, diff)
    if metric == "euclidean":
        C = np.sqrt(C)
    if normalize and C.max() > 0:
        C = C / C.max()
    return C
