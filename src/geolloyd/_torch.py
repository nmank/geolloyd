"""PyTorch geometries: a distance or mean computed in torch, inside GeoLloyd or a model.

Needs PyTorch (``pip install 'geolloyd[torch]'``). It is imported when a torch geometry
is built or called, never by ``import geolloyd``.

A torch geometry is dual-mode:

* called with numpy arrays, as ``GeoLloyd`` calls it, it moves them to its ``device``
  and ``dtype``, computes without gradients, and returns a float64 numpy array;
* called with at least one tensor, it converts any numpy argument to that tensor's
  device and dtype, and returns a tensor, so autograd flows through the computation.
"""
import multiprocessing

import numpy as np

DTYPES = ("float64", "float32")


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "geolloyd's PyTorch geometries need PyTorch. Install it with "
            "pip install 'geolloyd[torch]'."
        ) from exc
    return torch


class _TorchBase:
    """Dual-mode calling for a torch computation; subclasses implement ``_compute``.

    ``device=None`` resolves at call time to cuda when available, else cpu, so an
    object pickled on a GPU host still loads and runs on a CPU-only one. Tensors that a
    subclass derives from its parameters are cached per (device, dtype) with
    :meth:`_cached`; the cache is dropped on pickling.
    """

    def __init__(self, device=None, dtype="float64"):
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
        self.device = None if device is None else str(device)
        self.dtype = dtype
        self._cache = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state

    def _resolve_device(self, torch):
        device = self.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        # Each spawned worker would open its own CUDA context (several hundred MB), and
        # a handful of them exhaust a small GPU.
        if device.type == "cuda" and multiprocessing.parent_process() is not None:
            raise RuntimeError(
                "a torch geometry on CUDA cannot run in a worker process. Use "
                "backend='serial' or 'threads', or device='cpu'."
            )
        return device

    def _cached(self, name, device, dtype, build):
        key = (name, str(device), str(dtype))
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def __call__(self, *args, **kwargs):
        torch = _require_torch()
        values = list(args) + list(kwargs.values())
        tensor = next((v for v in values if isinstance(v, torch.Tensor)), None)
        if tensor is not None:
            def convert(a):
                if a is None or isinstance(a, torch.Tensor):
                    return a
                return torch.as_tensor(np.asarray(a), device=tensor.device, dtype=tensor.dtype)

            return self._compute(*map(convert, args),
                                 **{k: convert(v) for k, v in kwargs.items()})
        device = self._resolve_device(torch)
        dtype = getattr(torch, self.dtype)

        def convert(a):
            if a is None:
                return None
            return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=dtype)

        with torch.no_grad():
            out = self._compute(*map(convert, args),
                                **{k: convert(v) for k, v in kwargs.items()})
        return out.detach().to("cpu", torch.float64).numpy()

    def _compute(self, *tensors, **kwargs):
        raise NotImplementedError


class TorchDistance(_TorchBase):
    """``distance(X, C) -> (len(X), len(C))`` tensor, wrapped as a geolloyd distance."""

    def __init__(self, fn, device=None, dtype="float64"):
        super().__init__(device, dtype)
        self.fn = fn

    def _compute(self, X, centers):
        return self.fn(X, centers)

    def __repr__(self):
        return f"TorchDistance({self.fn!r}, device={self.device!r}, dtype={self.dtype!r})"


class TorchMean(_TorchBase):
    """``mean(X, weights=None, init=None) -> center`` tensor, wrapped as a geolloyd mean."""

    def __init__(self, fn, device=None, dtype="float64"):
        super().__init__(device, dtype)
        self.fn = fn

    def _compute(self, X, weights=None, init=None):
        return self.fn(X, weights=weights, init=init)

    def __repr__(self):
        return f"TorchMean({self.fn!r}, device={self.device!r}, dtype={self.dtype!r})"


def torch_geometry(distance, mean, *, device=None, dtype="float64"):
    """Wrap PyTorch callables as a ``GeoLloyd`` distance and mean.

    ``distance(X, C)`` takes tensors of shape ``(n, ...)`` and ``(k, ...)`` and returns the
    ``(n, k)`` loss; ``mean(X, weights=None, init=None)`` returns one center. Both receive
    tensors on ``device`` (None: cuda if available, else cpu) in ``dtype`` ("float64" or
    "float32"). The returned dict unpacks into ``GeoLloyd`` with any other keyword, e.g.
    ``GeoLloyd(k, **torch_geometry(d, m), validate=..., backend="serial")``.

    Each wrapped callable is dual-mode (see the module docstring): the same objects
    compute differentiable tensors when called with tensors. For the processes backend,
    ``distance`` and ``mean`` must be picklable (module-level functions or classes), and
    the device must be the cpu; on CUDA use ``backend="serial"`` or ``"threads"``.
    """
    _require_torch()
    for name, fn in (("distance", distance), ("mean", mean)):
        if not callable(fn):
            raise TypeError(f"{name} must be callable, got {fn!r}")
    return {"distance": TorchDistance(distance, device, dtype),
            "mean": TorchMean(mean, device, dtype)}
