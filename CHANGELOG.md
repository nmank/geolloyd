# Changelog

## 0.1.0 (unreleased)

The first release.

**Engine.** `GeoLloyd` is a scikit-learn-compatible Lloyd (k-means) estimator for a
user-supplied `distance` (a per-point loss) and `mean` (its minimiser).
- `"k-means++"`, `"random"`, array or callable initialisation, with `n_init` restarts.
- Batched assignment across worker processes or threads, and parallel per-cluster
  updates.
- `reuse`: skip solves whose result is already known.
- `bounds="sqrt-metric"`: Elkan triangle-inequality pruning, with a spot-check that the
  square root of the loss is a metric.
- Optional member subsampling in the update (`mean_subsample`).
- Empty clusters restarted at badly fitted points, within a per-cluster budget, then
  retired.
- Patience-based convergence on center movement, in the geometry's own `center_shift`.
- Diagnostics: inertia and center-shift histories, solve counts, one aggregated
  `ConvergenceWarning` for unconverged inner solves, and a check that inertia does not
  rise.
- `pairwise` turns a scalar loss into a one-to-many `distance`. `torch_geometry` wraps
  PyTorch callables for GPUs and gradients.

**Geometries** (`geolloyd.geometries`):
- `euclidean()`: classic k-means.
- `sinkhorn(cost, ...)`: histograms under entropic optimal transport (POT), with an
  optional batched distance. `sinkhorn_torch(...)` is the same in PyTorch.
- `unbalanced_sinkhorn(cost, ...)`: nonnegative measures of any mass under unbalanced
  entropic OT (PyTorch).
- `point_cloud_sinkhorn(...)`: uniform point clouds under entropic OT, with a
  free-support barycenter (PyTorch).
- `wasserstein1(n_bins, ...)`: exact 1-Wasserstein on 1-D histograms.
- `tree_wasserstein(embedding)`: exact 1-Wasserstein on histograms over a weighted
  tree.
- `spd_affine_invariant()`, `spd_log_euclidean()`: SPD matrices.
- `subspace_chordal()`: subspaces under the chordal distance and the flag mean.
- `sphere_chordal()`, `sphere_geodesic()`: unit vectors. Spherical k-means with the
  normalised mean, and its intrinsic version with the squared arc length and the Karcher
  mean.
- `cost.grid_cost_matrix`: ground costs for histograms on grids.

**Compatibility.** `tests/test_compat_491a085.py` pins the optimal-transport presets to
the outputs of geolloyd 491a085. It covers their fits, defaults and signatures, and
later versions must keep passing it.

**Project.** Benchmarks under `bench/`, an example notebook, the logo and hero figure
with their sources (`docs/figures/src/`), `CITATION.cff`, `CONTRIBUTING.md`, CI on Linux
and macOS for Python 3.11–3.13, and trusted publishing to PyPI.
