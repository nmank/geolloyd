# Contributing to geolloyd

Bug reports, questions and new geometries are all welcome. Open an issue first for
anything larger than a small fix, so we can agree on the approach before you write it.

## Credit

Contributors of substantive code, such as a new geometry or solver, are added to the
authors in `CITATION.cff`, which is what GitHub's "Cite this repository" button uses.
The maintainer decides what counts as substantive.
AI coding assistants are acknowledged in the README, not listed as authors.

## Development setup

```bash
git clone https://github.com/nmank/geolloyd
cd geolloyd
pip install -e ".[ot,test]"        # add torch for the PyTorch geometries
python -m pytest -q
```

CI runs the suite on Linux and macOS for Python 3.11 to 3.13: with and without POT, with
CPU PyTorch, and at the declared lower bounds of the dependencies.

## Adding a geometry

A geometry is a dict of keyword arguments for `GeoLloyd`, returned by a preset function
in `src/geolloyd/geometries/`. `spd.py`, `subspace.py` and `sphere.py` are short examples
to copy. A new geometry needs five things.

1. **A consistent pair.** `distance(X_batch, centers)` returns the per-point loss, shape
   `(len(X_batch), len(centers))`. `mean(X_members, weights=None, init=None)` returns the
   minimiser of the summed loss. Section 2.2 of `docs/writeup.md` explains why
   this matters. Say in the docstring whether the pair is exact, exact up to an
   iteration's tolerance, or approximate.
2. **A validator.** `validate(X)` raises `ValueError` for inputs the geometry can't handle,
   with a message that says how to fix them.
3. **Picklable callables.** Write module-level classes with a `__repr__`, not closures or
   lambdas, so `backend="processes"` works. An iterative solver that stops at its cap
   should emit `geolloyd.ConvergenceWarning`. The engine counts these warnings and
   reports them once per fit.
4. **Tests** in `tests/test_<geometry>.py`:
   - distance properties: shape, zero on the diagonal, symmetry where it applies;
   - the mean beats random and perturbed candidates on the summed loss;
   - the validator rejects bad input;
   - the preset pickles and fits with `n_jobs=2`.

   `tests/test_sphere.py` is a compact example. If the geometry is cheap, also add it to
   `CASES` in `tests/test_geometries.py`.
5. **Docs:**
   - a row in the README's "Which geometry?" table;
   - a subsection in section 3 of `docs/writeup.md`, and a row in its section 2.2 table;
   - a line in `CHANGELOG.md`.

Set `bounds="sqrt-metric"` only if the square root of the loss is a metric. `fit`
spot-checks this property and raises an error if it fails.

## Numerical compatibility

Published results depend on the existing geometries giving the same numbers from
release to release. `tests/test_compat_491a085.py` fits reference configurations of the
optimal-transport presets and compares them with outputs saved from geolloyd 491a085:
labels exactly, floats to 1e-12. Their defaults and signatures must match too. A change
must keep it passing:

- add new behaviour in new modules or behind new parameters;
- don't change the default value of an existing parameter;
- don't reorder floating-point operations or RNG calls in the shared engine
  (`_estimator.py`, `_assign.py`, `_init.py`, `_tasks.py`).

If a change really must alter existing numbers, open an issue first.

## Style

Follow the surrounding code: numpy-style docstrings, lines of about 100 characters at most,
and no reformatting of code you aren't changing.
