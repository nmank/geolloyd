"""Warning classes, and the capture that turns per-solve warnings into counts."""
import warnings

from sklearn.exceptions import ConvergenceWarning as _SklearnConvergenceWarning


class ConvergenceWarning(_SklearnConvergenceWarning):
    """An iterative solver inside a ``distance`` or ``mean`` stopped at its iteration cap.

    Geometry callables emit one of these per unconverged solve. During ``fit`` and
    ``transform`` the engine counts them instead of showing each one, and reports a
    single aggregated warning ("x of y solves did not converge"). It subclasses
    scikit-learn's ``ConvergenceWarning``, so filters on that class also apply here.
    """


class Captured:
    """Records warnings raised inside a block: ConvergenceWarnings are counted, and
    every other warning is kept as ``(category, message)`` so it can be re-emitted in
    the parent process (a worker's own stderr is not the user's).
    """

    def __init__(self):
        self.n_unconverged = 0
        self.others = []

    def __enter__(self):
        self._ctx = warnings.catch_warnings(record=True)
        self._caught = self._ctx.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._ctx.__exit__(*exc)
        for w in self._caught:
            if issubclass(w.category, ConvergenceWarning):
                self.n_unconverged += 1
            else:
                self.others.append((w.category, str(w.message)))
        return False


def reemit(others):
    """Re-emit warnings collected by :class:`Captured`, under the caller's filters."""
    for category, message in others:
        warnings.warn(message, category, stacklevel=3)
