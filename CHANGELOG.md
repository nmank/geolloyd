# Changelog

Each entry says whether the numbers from existing geometries changed. The paper-facing
optimal-transport presets are checked against geolloyd 491a085 by
`tests/test_compat_491a085.py`.

## Unreleased

Fixes from a bug check of 0.1.0.

- `sphere_chordal`, `sphere_geodesic` and `subspace_chordal` renormalise their input
  (unit rows, orthonormal bases) inside the distance and mean. Input that the validators
  accepted but was not exactly normalised, such as embeddings normalised in float32,
  made `d(x, x) > 0` and failed the `bounds="sqrt-metric"` check.
- `point_cloud_sinkhorn`: the barycenter divides each plan row by its own mass instead of
  multiplying by m. It now follows a translation of the data, and raises if a row has no
  mass.
- `spd_affine_invariant`, `spd_log_euclidean`: `validate` rejects matrices with a
  condition number above 1e12, where the AIRM distance returned NaN or failed.
- `sinkhorn`, `sinkhorn_torch`: `validate` requires rows that sum to 1 (to 1e-5), and
  `num_iter` must be at least 1. Balanced OT between rows of unequal mass never converged
  and clustered by total mass.
- `sphere_chordal`: a cluster whose members cancel out keeps its previous center, with a
  warning, instead of aborting the fit.
- `GeoLloyd(reseed_min_separation="auto")`, opt-in: the reseed separation scales with
  the data. The default, an absolute 1e-3 in the units of X, could restart only one empty
  cluster per pass on small-scale data and retired the rest.

Numerics: identical to 491a085 for the optimal-transport presets on input they accept, and
for the default Lloyd loop. Point-cloud barycenters change. Sphere and subspace results
change only by round-off on exactly normalised input.

## 0.1.0 (unreleased)

First release. See the README and `docs/writeup.md` for the engine and the built-in geometries: Euclidean,
Sinkhorn (POT and PyTorch), unbalanced Sinkhorn, point clouds, exact 1-D and tree
Wasserstein, SPD, subspaces and spheres.

Numerics: identical to 491a085.
