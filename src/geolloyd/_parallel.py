"""Execution backends: serial, threads, processes.

One executor serves a whole ``fit`` (or ``transform``): every assignment pass, every
update step, k-means++ initialisation, the ``n_init`` restarts and the final relabel.
The fixed state -- the ``distance``, ``mean`` and ``center_shift`` callables, and so any
cost matrix they hold -- reaches each worker once:

* ``processes``: the pool initializer stores it in a module global in each worker, so
  tasks carry only what changes between them;
* ``serial`` and ``threads``: it is bound with ``functools.partial``, so two estimators
  fitting concurrently in one process cannot clash.

Process workers use the ``spawn`` start method on every platform, so a worker sees the
same thing on Linux as on macOS: the callables must be importable (module level).
"""
import multiprocessing
import numbers
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

from ._warnings import Captured, reemit

BACKENDS = ("serial", "threads", "processes")

# One assignment chunk is a few per worker, but also bounded in rows, so that a large
# problem does not put hundreds of MB in flight per worker.
_TARGET_CHUNK_ROWS = 20_000

_WORKER_STATE = None


def _init_worker(state):
    """Pool initializer: stash the fit's fixed state in this worker process."""
    global _WORKER_STATE
    _WORKER_STATE = state


def _run_captured(fn, state, task):
    with Captured() as cap:
        out = fn(state, task)
    return out, cap.n_unconverged, cap.others


def _run_in_worker(fn, task):
    return _run_captured(fn, _WORKER_STATE, task)


def resolve_n_jobs(n_jobs):
    """scikit-learn convention: None means 1, -1 means all cores, -2 all but one."""
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, numbers.Integral):
        raise ValueError(f"n_jobs must be None or a non-zero int, got {n_jobs!r}")
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs == 0 is not meaningful; use None or 1 for serial execution")
    if n_jobs > 0:
        return n_jobs
    try:
        n_cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        n_cpus = os.cpu_count() or 1
    return max(1, n_cpus + 1 + n_jobs)


def assign_chunksize(n_samples, batch_size, n_workers):
    """How many assignment batches to ship per process task.

    ``executor.map`` defaults to ``chunksize=1``, one send per batch. Chunking changes
    only how many batches travel together, never a batch's contents, so it cannot
    change a label.
    """
    n_batches = -(-n_samples // batch_size)
    by_balance = -(-n_batches // (n_workers * 4))
    by_rows = max(1, _TARGET_CHUNK_ROWS // batch_size)
    return max(1, min(by_balance, by_rows))


def check_picklable(state):
    """Fail early, with advice, if the processes backend cannot ship the callables."""
    try:
        pickle.dumps(state)
    except Exception as exc:
        raise TypeError(
            "backend='processes' needs picklable callables, but pickling failed "
            f"({type(exc).__name__}: {exc}). Define distance/mean as module-level functions "
            "or callable classes (not lambdas or closures), or use backend='threads', which "
            "suits numpy-heavy callables that release the GIL."
        ) from exc
    main = sys.modules.get("__main__")
    interactive = main is not None and not hasattr(main, "__file__")
    if interactive:
        for name, obj in state.items():
            if obj is not None and getattr(obj, "__module__", None) == "__main__":
                raise TypeError(
                    f"backend='processes' cannot use {name}={obj!r}: it is defined in an "
                    "interactive session (notebook or REPL), which spawned worker processes "
                    "cannot import. Move it into a module, or use backend='threads'."
                )


class Executor:
    """A context manager that maps a task function over tasks with the fixed state.

    ``fn(state, task)`` must be a module-level function. :meth:`map` returns the list of
    results and the number of ConvergenceWarnings the tasks raised; any other warning is
    re-emitted in the calling process.
    """

    def __init__(self, backend, n_jobs, state):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.n_workers = resolve_n_jobs(n_jobs)
        self.backend = "serial" if self.n_workers == 1 else backend
        self.state = state
        self._pool = None

    def __enter__(self):
        if self.backend == "processes":
            check_picklable(self.state)
            self._pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.state,),
            )
        elif self.backend == "threads":
            self._pool = ThreadPoolExecutor(max_workers=self.n_workers)
        return self

    def __exit__(self, exc_type, *exc):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=exc_type is not None)
            self._pool = None
        return False

    def map(self, fn, tasks, chunksize=1):
        tasks = list(tasks)
        if self.backend == "threads":
            # warnings.catch_warnings is process-global before Python 3.14, so it cannot
            # be entered per task from several threads. Capture once around the map.
            with Captured() as cap:
                results = list(self._pool.map(partial(fn, self.state), tasks))
            reemit(cap.others)
            return results, cap.n_unconverged
        if self.backend == "processes":
            raw = list(self._pool.map(partial(_run_in_worker, fn), tasks, chunksize=chunksize))
        else:
            raw = [_run_captured(fn, self.state, task) for task in tasks]
        n_unconverged = 0
        for _, n, others in raw:
            n_unconverged += n
            reemit(others)
        return [r[0] for r in raw], n_unconverged
