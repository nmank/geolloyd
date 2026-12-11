<h1 align="center">
  <img src="https://raw.githubusercontent.com/nmank/geolloyd/main/docs/figures/logo.svg" alt="geolloyd" height="90">
</h1>

<p align="center"><b>k-means for any geometry that has a distance and a mean.</b></p>

<p align="center">
  <a href="https://pypi.org/project/geolloyd/"><img alt="PyPI" src="https://img.shields.io/pypi/v/geolloyd"></a>
  <a href="https://pypi.org/project/geolloyd/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/geolloyd"></a>
  <a href="https://github.com/nmank/geolloyd/actions/workflows/test.yml"><img alt="tests" src="https://github.com/nmank/geolloyd/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/nmank/geolloyd/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/nmank/geolloyd/main/docs/figures/hero.svg" alt="One Lloyd loop over four geometries: vectors, histograms under optimal transport, covariance matrices and subspaces, plus spherical k-means converging on the sphere" width="100%">
</p>

`geolloyd` provides `GeoLloyd`, a scikit-learn-compatible implementation of Lloyd's
k-means algorithm where you supply the geometry: a `distance` that scores points against
centers, and a `mean` that computes a cluster's center. It is built for geometries where
those are expensive: Wasserstein barycenters of histograms, Karcher means of covariance
matrices, flag means of subspaces, or your own. To that end:
- the assignment step runs in batches across worker processes or threads;
- the per-cluster updates run in parallel;
- each update can optionally use a random subsample of the cluster's members.

Empty clusters are restarted (or retired), convergence is measured in the geometry's own
terms, and every fit records diagnostics. Ready-made geometries cover Euclidean vectors,
histograms under entropic optimal transport, 1-D histograms under exact 1-Wasserstein,
histograms on a tree under exact tree-Wasserstein, nonnegative measures of any mass under
unbalanced entropic optimal transport, point clouds (for example time series as `(t, value)`
points) under entropic optimal transport, SPD matrices, linear subspaces and unit vectors on
the sphere.

Two uses motivated it. In interpretability work, features and embeddings are directions
compared by cosine similarity, and the sphere presets cluster them as such, chordally or
along great circles. In climate science, cloud regimes are found by clustering joint
histograms of cloud-top pressure and optical depth, and the `sinkhorn` and `wasserstein1`
presets compare those histograms by how far mass has to move between bins, not bin by bin.

## Install

```bash
pip install geolloyd              # core: numpy, scipy, scikit-learn
pip install "geolloyd[ot]"        # + POT, for the Sinkhorn geometry
pip install "geolloyd[torch]"     # + PyTorch and POT, for GPU and differentiable geometries
pip install "geolloyd[examples]"  # + what the example notebook needs
```

Python 3.11 or newer.

## Quickstart

```python
import numpy as np
from sklearn.datasets import make_blobs
from geolloyd import GeoLloyd, geometries
from geolloyd.geometries.cost import grid_cost_matrix

# Euclidean: classic k-means
X, _ = make_blobs(n_samples=300, centers=3, random_state=0)
model = GeoLloyd(3, **geometries.euclidean(), random_state=0).fit(X)
print(model.labels_[:10], model.inertia_)

# Histograms on a 6x7 grid (rows: nonnegative, unit mass), under entropic optimal transport
rng = np.random.default_rng(0)
alphas = 0.1 + 20 * rng.random((3, 42)) ** 3
H = np.vstack([rng.dirichlet(a, size=40) for a in alphas])  # three clusters of 40
C = grid_cost_matrix((6, 7))  # ground cost between the 42 bins
model = GeoLloyd(3, **geometries.sinkhorn(cost=C, reg=0.1), random_state=0).fit(H)
print(model.cluster_centers_.shape, model.n_iter_, model.converged_)
```

To run the assignment and update steps in parallel, set `n_jobs`. With the default
`backend="processes"`, workers are started with `spawn`, which re-imports your script in
every worker. So in a script, put the code under a main guard; otherwise each worker re-runs
it:

```python
if __name__ == "__main__":
    model = GeoLloyd(3, **geometries.sinkhorn(cost=C, reg=0.1), n_jobs=4).fit(H)
```

The notebook [`examples/getting_started.ipynb`](examples/getting_started.ipynb) walks
through every geometry and shows, with small sweeps, what each parameter does.

## Writing your own geometry

`GeoLloyd(n_clusters, distance, mean, ...)` takes two callables:

```python
distance(X_batch, centers) -> ndarray of shape (len(X_batch), len(centers))
mean(X_members, weights=None, init=None) -> one center
```

- **`distance` is one-to-many.** It receives a batch of points and all centers at once,
  so a solver that handles several targets in one call can use that.
- **`distance` returns the loss that `mean` minimises**, not necessarily a metric. For the
  arithmetic mean that is the *squared* Euclidean distance. Returning a plain distance with
  an arithmetic mean is the most common mistake (see the next section).
- **`mean` receives a cluster's members**, plus optional `weights` and `init`, the
  cluster's previous center (useful for warm-starting iterative means).
- **Points can be arrays of any shape**: `X` has shape `(n, ...)` and centers share its
  trailing shape.

A scalar loss `d(x, c)` becomes a valid `distance` with `geolloyd.pairwise`. For example,
k-medians:

```python
import numpy as np
from geolloyd import GeoLloyd, pairwise

def manhattan(x, c):
    return np.abs(x - c).sum()

def median(X, weights=None, init=None):
    return np.median(X, axis=0)

model = GeoLloyd(3, pairwise(manhattan), median, random_state=0).fit(X)
```

**Parallel backends:**
- **`backend="processes"`** (the default when `n_jobs > 1`) sends the callables to worker
  processes. They must therefore be picklable and importable: module-level functions or
  classes, not lambdas, closures, or functions defined in a notebook. `GeoLloyd` checks
  this before fitting and says what to change.
- **`backend="threads"`** needs no pickling. It runs in parallel only while your callables
  release the GIL (numpy-heavy code usually does; Python loops do not).
- **`n_jobs=None`** (the default) runs everything serially in the calling process.

**Overriding a preset value:** a geometry preset is a plain dict of keyword arguments. To
override one of its values, merge dicts, for example
`GeoLloyd(3, **{**geometries.sinkhorn(cost=C), "center_tol": 1e-4})`. Passing the same
keyword twice is a `TypeError`.

## Consistent pairs

Lloyd's algorithm alternates two steps:
1. assign each point to the center with the lowest loss;
2. replace each center by the `mean` of its members.

The total loss (inertia) can only decrease when `mean` minimises the summed `distance`
loss over the cluster. A distance and a mean that satisfy this form a **consistent pair**.
The built-in geometries are documented with their pairs:

| Preset | `distance` (loss) | `mean` | Consistency |
|---|---|---|---|
| `euclidean()` | squared Euclidean | arithmetic mean | exact |
| `sinkhorn(cost, reg)` | entropic OT cost (`ot.sinkhorn2`) | entropic barycenter (`ot.barycenter`'s iteration) | approximate (see below) |
| `wasserstein1(n_bins)` | exact W1 on 1-D histograms (Δ-weighted L1 between CDFs) | pointwise median of the CDFs | exact |
| `spd_affine_invariant()` | squared affine-invariant distance | Karcher mean (fixed-point iteration) | exact, up to the iteration's tolerance |
| `spd_log_euclidean()` | squared log-Euclidean distance | `expm(mean(logm(X)))` | exact |
| `subspace_chordal()` | squared chordal distance `p − ‖XᵀC‖²_F` | flag mean | exact for fixed dimension p |
| `sphere_chordal()` | squared chordal distance `2(1 − ⟨x, c⟩)` | normalised mean | exact |
| `sphere_geodesic()` | squared arc length `arccos(⟨x, c⟩)²` | Karcher mean (fixed-point iteration) | exact, up to the iteration's tolerance |
| `tree_wasserstein(emb)` | exact W1 under a tree metric (L1 on embedded subtree masses) | coordinate-wise median of the embeddings | exact (centers relaxed, see below) |
| `unbalanced_sinkhorn(cost)` | unbalanced OT cost (KL marginal penalties) at the entropic plan | unbalanced entropic barycenter | approximate (see below) |
| `point_cloud_sinkhorn()` | entropic OT cost between uniform point clouds | free-support entropic barycenter | approximate (see below) |

`GeoLloyd` records the inertia of every assignment pass in `inertia_history_`. It warns
once per fit if inertia rises by more than a relative `inertia_rtol` (default `1e-6`),
which usually means an inconsistent pair. For the Sinkhorn pair a rise is expected:
- the barycenter minimises the *regularised* objective, while the distance reports the
  transport cost;
- the entropic cost of a histogram with itself is positive.

So the Sinkhorn preset sets `inertia_rtol=None`, which turns the check off. The check is
also skipped when `mean_subsample` is set, because subsampled updates are noisy by
design.

## Built-in geometries

All presets live in `geolloyd.geometries` and return a dict to unpack into `GeoLloyd`.
Each includes a `validate` callable that rejects inputs the geometry cannot handle. They
use numpy and scipy only, except `sinkhorn`, which needs POT.

### Euclidean: `euclidean()`
The squared Euclidean distance on the flattened points, with the arithmetic mean. From
the same initial centers this reproduces scikit-learn's `KMeans` (checked in the test
suite).

### Histograms under entropic optimal transport: `sinkhorn(cost, reg=0.1, ...)`
Points are histograms: rows of `X` that are nonnegative with positive total mass. With
the default per-row distance every bin must also be **positive**: the solver takes the log
of every bin, so `fit` rejects rows with a zero bin. Add a small floor and renormalise,
`X = (X + 1e-6) / (X + 1e-6).sum(axis=1, keepdims=True)`, or use `batched=True` (below),
which accepts zero bins. The method is:

- **Assignment.** Each histogram goes to the center with the lowest entropic transport
  cost, computed with `ot.sinkhorn2` (Cuturi 2013) against all centers at once.
- **Update.** Each center becomes the entropic Wasserstein barycenter of its members
  (Cuturi & Doucet 2014; Benamou et al. 2015). With the default `method="sinkhorn_log"`
  it runs `ot.barycenter`'s log-domain iteration, vectorised over the members instead of
  looping over them in Python: it stops on the same iteration as POT and matches it to
  round-off. Above `cost.max() / reg = 500` it calls `ot.barycenter` itself.
- **Stopping.** Center movement is measured with *exact* OT, `ot.emd2`, between each old
  and new center (both renormalised to unit mass). Exact OT is zero when a center doesn't
  move, which the entropic cost is not. The fit stops after `center_patience` consecutive
  iterations in which the largest movement is below `center_tol`. The preset's default
  `center_tol=9e-5` was derived for a max-normalised Euclidean cost on a 6 × 7 grid. There,
  an exact-OT movement below 9e-5 implies a Euclidean movement below 1e-3. For another
  cost, `1e-3 · c_min / √2` (with `c_min` the smallest off-diagonal cost) is the analogous
  value; see `geolloyd.geometries.sinkhorn.CENTER_TOL`.
- **`reg`** is the entropic regularisation. Larger values make solves cheaper and better
  conditioned but blur the barycenters; smaller values need more solver iterations.
- **`method`, `num_iter`, `stop_thr`** are passed to POT, and mean the same in the
  vectorised barycenter. The default `method="sinkhorn_log"` is stable at small `reg`. A solve that reaches `num_iter` keeps
  its last iterate and is counted in `n_unconverged_`, with one aggregated
  `ConvergenceWarning` per fit.
- **`batched=True`** solves every (histogram, center) pair of an assignment batch at once.
  The pairs share one cost matrix, so each Sinkhorn iteration is two matrix products. Each
  pair still stops on its own, so the costs, the labels and the `n_unconverged_` count
  match the default path to round-off. On 42-bin histograms a `distance` call is several
  hundred times faster. It is plain, not log-domain, Sinkhorn:
  - `method` then applies to the barycenter only;
  - `cost.max() / reg` must not exceed 500 (`sinkhorn` raises otherwise);
  - histograms with zero bins are accepted, which the per-row distance rejects.

  Pass a `batch_size` of a few hundred to a few thousand, and `backend="serial"` or
  `"threads"`. The default `batch_size=32` hides most of the gain, and `batch_size=None`
  is slower too, because its working arrays no longer fit in cache. BLAS already uses
  every core, so `"processes"` would oversubscribe them:

  ```python
  GeoLloyd(8, **sinkhorn(cost=C, reg=0.1, batched=True), batch_size=1024,
           backend="serial")
  ```

  Once the distance is batched, the barycenter is about half of the fit time.
  `method="sinkhorn"` runs it as plain Sinkhorn too, 2 to 2.5 times faster. On the
  6 × 7 grid, at `reg` 0.02 to 0.1, its centers matched the log-domain ones to about 1e-9
  in exact OT, far below `center_tol`. The log-domain barycenter stays the default
  because it is the stable one at small `reg`.

  On 20,000 synthetic 42-bin histograms with k = 8 and 8 BLAS threads
  (`bench/sinkhorn_batched.py`), the default path (8 processes, `batch_size=32`) took
  1,422 s. With `batched=True` and `batch_size=2048`, the fit took 25.2 s (56×) with the
  default barycenter and 22.9 s (62×) with `method="sinkhorn"`, each with the same labels
  and 22 iterations. Timings on this machine vary by up to about 1.7× between runs, so
  compare rows within one run.

#### Choosing a cost matrix

The ground cost `cost[i, j]` is the price of moving mass from bin i to bin j, and it is
**required**: there is no safe default. It has to describe the actual layout of the bins.

A 2-D histogram flattened into a vector is the common trap. On a 6 × 7 grid flattened to
42 bins, a 1-D cost on 42 bins treats the last bin of one row as the neighbour of the
first bin of the next, and the clusters it finds can be meaningless. Build the cost from
the grid instead:

```python
from geolloyd.geometries.cost import grid_cost_matrix

C = grid_cost_matrix((6, 7))                        # 2-D grid, squared Euclidean, max-normalised
C = grid_cost_matrix((40,), metric="euclidean")     # 1-D grid, W1-type cost
C = grid_cost_matrix((3, 4), spacing=[[0.0, 1.3, 3.6], 2.0])  # bin coordinates or widths per axis
```

`metric="sqeuclidean"` (the default) is the usual choice for barycenters (a W2-type cost);
`"euclidean"` gives a W1-type cost. Any nonnegative square matrix can be passed instead.
The notebook shows the 1-D/2-D difference on the same data.

### 1-D histograms under exact 1-Wasserstein: `wasserstein1(n_bins, spacing=None, normalize=True)`
Points are histograms over bins on a line: rows of `X` that are nonnegative with positive
total mass. Zero bins are fine. Each row is divided by its mass, so rows are compared as
probability distributions. On a line, exact optimal transport has closed forms for both
halves of the pair, so this geometry needs no solver and no POT:

- **Distance.** The exact 1-Wasserstein cost `W1(x, c) = Σⱼ Δⱼ |F(x)ⱼ − F(c)ⱼ|`, with
  F the cumulative distribution (CDF) of a histogram and Δⱼ the gap between bins j and
  j + 1. It equals `ot.emd2` under `grid_cost_matrix((n_bins,), metric="euclidean")`, and
  `d(x, x) = 0`.
- **Mean.** The exact W1 barycenter: the pointwise median of the members' CDFs (weighted,
  when `weights` are given), turned back into a histogram. When the members split evenly
  the median is an interval, and its midpoint is used, as in `np.median`. It minimises the
  summed distance globally, so the pair is exactly consistent and the inertia check stays
  on. Lloyd's algorithm here is k-medians on the CDFs.
- **`spacing`** places the bins, as one axis of `grid_cost_matrix` does: `None` for unit
  spacing, a bin width, or strictly increasing bin coordinates. With `normalize=True`
  (the default) the gaps are divided by the span of the bins, so W1 lies in [0, 1].
- **Stopping.** Center movement is the W1 distance itself, which is exact. The preset's
  `center_tol` is `1e-3 · min(Δ) / √2`, the Sinkhorn derivation with `c_min = min(Δ)`: a
  movement below it is a Euclidean movement below 1e-3.
- **1-D only.** On a 2-D grid, L1 between CDFs is not W1, and pointwise medians of 2-D
  CDFs need not be CDFs. Use `sinkhorn` for 2-D histograms.

This is the research code's 1-D cost, `grid_cost_matrix((20,), metric="euclidean")`,
without the entropic regularisation. `sqrt(W1)` is a metric, so `bounds="sqrt-metric"` is
valid, but an evaluation costs about as much as a Euclidean one, so the bounds rarely pay
off.

```python
GeoLloyd(8, **geometries.wasserstein1(20), batch_size=2048, backend="serial",
         max_iter=300).fit(H)  # H: (n, 20) histograms
```

On 20,000 synthetic 20-bin histograms with k = 8, that fit took 0.36 s and 51 iterations,
run serially. Like any k-medians fit at that size, it needs more than the default
`max_iter=20`.

### Histograms on a tree under exact 1-Wasserstein: `tree_wasserstein(embedding)`
Bins sit on the nodes of a weighted tree, for example categories in a hierarchy, and the ground
cost between two bins is the summed edge weight of the path between them. Under such a tree
metric exact OT has a closed form (Evans & Matsen 2012; Le et al. 2019):
`W1(x, c) = Σ_e w_e |x(e) − c(e)|`, with x(e) the mass of the unit-mass histogram x below
edge e. That is an L1 distance between linear embeddings of the histograms, so it needs no
solver and costs about as much as a Euclidean distance. A path is a tree, and on a path this
is `wasserstein1`.

```python
from geolloyd.geometries import TreeEmbedding, tree_wasserstein

# parents[i]: parent node of node i (-1 for the root); weights[i]: weight of that edge;
# bins: node of each histogram bin (default: the leaves)
emb = TreeEmbedding(parents, weights, bins=bins)
Y = emb(H)                         # H: (n, ..., n_bins) -> Y: (n, ..., n_edges)
model = GeoLloyd(8, **tree_wasserstein(emb), max_iter=300, batch_size=2048,
                 backend="threads", n_jobs=16).fit(Y)
```

- **Fit on the embedding.** `fit` takes `emb(H)`, not `H`. Each slice of the trailing
  dimensions is one histogram, and the loss sums W1 over the slices, so `H` of shape
  `(n, T, n_bins)` is a product geometry (for example one histogram per time step).
- **Mean.** The coordinate-wise median of the members' embeddings. It minimises the summed
  L1 loss over all of R^E, so the pair is exactly consistent (k-medians) and the inertia
  check stays on. The median need not be the embedding of a histogram, though, since the
  subtree masses of a histogram satisfy `x(parent) ≥ Σ x(children)`: centers are a
  relaxation. `emb.project(center)` returns the histogram whose embedding is closest in L1
  (one small linear program per slice). Distances between two points are always exact W1.
- **`emb.cost_matrix()`** gives the tree's ground cost between the bins, for checks against
  `ot.emd2` or for use with `sinkhorn`.
- **Speed.** With PyTorch installed, the distance and the median run in PyTorch on the
  CPU (see [CPU kernels](#cpu-kernels-pytorch-when-installed)). The benchmark,
  `bench/new_geometries.py`, uses 100,000 points of 8 histograms on a random 40-node tree (8 × 39 embedded
  coordinates) with k = 16. There, an iteration took 0.042 s serially and 0.040 s with
  `backend="threads", n_jobs=16`, against 0.124 s and 0.054 s with scipy/numpy only. Each
  is less than an iteration of Euclidean k-means on the same coordinates (0.21 s, 0.47 s
  without PyTorch). k-medians can need more iterations than k-means, so raise
  `max_iter`.

### SPD matrices: `spd_affine_invariant()`, `spd_log_euclidean()`
Points are symmetric positive definite matrices of shape `(n, d, d)`.
- **`spd_affine_invariant(max_iter=50, tol=1e-8)`** uses the squared affine-invariant
  distance `Σ log² eig(C^{-1/2} X C^{-1/2})`. Its mean is the Karcher mean, computed by a
  fixed-point iteration warm-started from the previous center (Pennec, Fillard & Ayache
  2006). This is the same geometry as pyRiemann's `Kmeans(metric="riemann")`. The preset
  sets `bounds="sqrt-metric"`, since the root of the loss is the geodesic distance.
- **`spd_log_euclidean()`** uses the squared log-Euclidean distance `‖log X − log C‖²_F`
  and the closed-form mean `exp(mean(log X))` (Arsigny et al. 2007).

### Subspaces: `subspace_chordal()`
Points are p-dimensional subspaces of Rᵈ, given as `d × p` matrices with orthonormal
columns, shape `(n, d, p)`, with the same p for all points.
- **Distance:** the squared chordal distance `p − ‖XᵀC‖²_F`.
- **Mean:** the flag mean, the first p left singular vectors of all member bases placed
  side by side (Draper et al. 2014).
- The preset sets `bounds="sqrt-metric"`: the root of the loss, `‖XXᵀ − CCᵀ‖_F / √2`, is a
  metric.

### Spheres: `sphere_geodesic()`, `sphere_chordal()`
Points are unit vectors in Rᵈ, shape `(n, d)` with d ≥ 2: normalised embeddings, text
vectors, directions, interpretability features compared by cosine similarity. The
validator asks for unit-norm rows; normalise with
`X = X / np.linalg.norm(X, axis=1, keepdims=True)`.
- **`sphere_chordal()`** is spherical k-means (Dhillon & Modha 2001). The loss is the
  squared chordal distance `2(1 − ⟨x, c⟩) = ‖x − c‖²`, one matrix product per batch, and
  the mean is the members' mean rescaled to unit length, in closed form. It raises an
  error if the members cancel out (antipodal points), where no direction is defined.
- **`sphere_geodesic(max_iter=50, tol=1e-8)`** is the intrinsic, Riemannian version.
  The loss is the squared great-circle distance, and the mean is the Karcher mean,
  computed by a fixed-point iteration warm-started from the previous center. It is unique
  when a cluster lies in an open hemisphere (Karcher 1977; Afsari 2011).
- Chordal is closed form and fast. Geodesic measures along the sphere and needs an
  iterative mean. The two agree when clusters are tight, since `2(1 − cos θ) ≈ θ²` for
  small angles θ.
- Both presets set `bounds="sqrt-metric"`: chordal distance and arc length are metrics.

```python
X = X / np.linalg.norm(X, axis=1, keepdims=True)
model = GeoLloyd(10, **geometries.sphere_chordal(), random_state=0).fit(X)
```

### Measures of any mass under unbalanced OT: `unbalanced_sinkhorn(cost, reg=0.05, reg_m=1.0)`
Needs PyTorch (`geolloyd[torch]`). Points are nonnegative measures on n fixed bins, of any
total mass and with zero bins allowed, shape `(n_bins,)`. With shape `(n, ..., n_bins)`
each point holds several measures and the loss sums over them, for example one measure
over time per variable of a multivariate series. All bins share one ground `cost`. Mass need not be conserved:
creating or destroying it costs `reg_m` times a generalised KL divergence on each marginal
(Chizat et al. 2018). This is the problem POT solves in
`ot.unbalanced.sinkhorn_unbalanced`.

```python
from geolloyd.geometries import unbalanced_sinkhorn
from geolloyd.geometries.cost import grid_cost_matrix

C = grid_cost_matrix((T,), metric="euclidean", normalize=False)   # |t - t'| in steps
model = GeoLloyd(8, **unbalanced_sinkhorn(C, reg=0.1, reg_m=2.0), batch_size=1024,
                 backend="serial").fit(X)                         # X: (n, S, T) masses
```

- **Distance.** The unregularised unbalanced cost
  `<P, C> + reg_m KL(P1 | a) + reg_m KL(Pᵀ1 | b)` at the plan P of the entropic problem
  (POT's `reg_type="entropy"`). It is POT's `total_cost` without the entropy term, so it
  tends to the exact unbalanced cost as `reg` shrinks. All (point, center, measure)
  problems of a batch are solved together, in the log domain, so empty bins and empty
  measures are safe. The tests check it against `ot.unbalanced.sinkhorn_unbalanced` and, at
  small `reg`, against the exact `ot.unbalanced.lbfgsb_unbalanced`.
- **Mean.** POT's `barycenter_unbalanced_sinkhorn` (fixed support), in the log domain and
  vectorised over the measures. It matches `ot.unbalanced.barycenter_unbalanced` in the
  tests. The pair is consistent only approximately, so the preset turns the inertia check
  off. Center movement is the L1 change of the bins: the entropic distance never reaches
  zero, so no tolerance on it could be met.
- **`reg_m`.** Destroying mass m and recreating it elsewhere costs at most about
  `2 reg_m m`, while moving it costs `m · cost`. Mass is therefore moved only across costs
  below about `2 reg_m`. On a time axis in unit steps, `reg_m` is roughly the largest shift
  still treated as "the same, earlier or later". Large values approach balanced OT
  (between measures of equal mass), but slow convergence: the scaling exponent
  `reg_m / (reg_m + reg)` tends to 1.
- **Speed.** In `bench/new_geometries.py`, on the CPU in float64 with `reg=0.1`, the points carry 20 step-like
  measures of 10 bins each. Distances from 1,024 such points to 16 centers took 16 s. A
  GPU (`device="cuda"`) is the intended setting. Fits slow down as `reg_m` grows. On
  2,000 points of 10 such measures with k = 8, a fit took 85 s at `reg_m=0.5` (72
  iterations) and 210 s at `reg_m=4` (27 iterations).
- **Why not `ot.unbalanced.uot_1d`.** POT's exact 1-D solver (Frank–Wolfe) is batched and
  fast. On 45 pairs of the step-like measures above, which mix near-empty and full bins,
  it converged slowly at `reg_m=0.5`. The error against the exact cost was still up to 3.0
  after 100 iterations and 0.69 after 500, for a median exact cost of 1.4. (In POT 0.9.7,
  `require_sort=False` also fails with an unbound local variable.)

### Point clouds under entropic optimal transport: `point_cloud_sinkhorn(reg=1.0, ...)`
Needs PyTorch (`geolloyd[torch]`). A point is a cloud of m points in Rᵈ with uniform weights,
an array of shape `(m, d)`; with shape `(n, ..., m, d)` each point holds several clouds and
the loss sums over them. The ground cost is the squared Euclidean distance between cloud
points. Unlike the histogram geometries, the support is free: every cloud has its own
locations.

A time series fits as the cloud of its `(α t, x_t)` points. α sets what one step in time
costs against a unit change in value. As α grows, OT can only match equal times and the loss
tends to the Euclidean `Σ_t ‖x_t − c_t‖² / m`; as α shrinks, time is ignored, and two series
that visit the same values in another order become close.

```python
from geolloyd.geometries import point_cloud_sinkhorn

t = alpha * np.arange(T)
X = np.concatenate([np.broadcast_to(t[None, :, None], (n, T, 1)), values], axis=-1)  # (n, T, 1 + d)
model = GeoLloyd(8, **point_cloud_sinkhorn(reg=1.0), batch_size=4096,
                 backend="serial").fit(X)
```

- **Distance.** The transport cost `<P, C>` of the entropic plan, from log-domain Sinkhorn,
  with all (point, center, cloud) problems of a batch solved together. As with `sinkhorn`, it
  is the transport cost, not the regularised objective, and `d(x, x) > 0` by an amount that
  shrinks with `reg`.
- **ε-scaling.** Before iterating at `reg`, the potentials are iterated at regularisations
  halving from the largest cost down to `reg`, ten steps each (`eps_scaling=(0.5, 10)`).
  This leaves the fixed point unchanged. In `bench/new_geometries.py`, on 2,000 pairs of 10-point clouds in
  8 dimensions (costs up to 700) with `reg=1`, it brought the transport cost within 0.3%
  of its converged value after 20 iterations, against 29% without. The cost converges much
  faster than the worst
  marginal, so the defaults (`num_iter=100`, `stop_thr=1e-3`) favour speed. A call with
  solves still open at `num_iter` warns once, naming how many; `n_unconverged_` counts those
  calls, not the solves.
- **Mean.** The free-support entropic barycenter with m support points (Cuturi & Doucet
  2014, Algorithm 2): `Y ← Σ_i w_i m P_i X_i`, with P_i the plan from Y to member i. It
  starts from the previous center, so the `bary_iter=5` steps per call accumulate over the
  fit. On 4,000 members, 20 steps per call took 4.8 s and 5 took 1.2 s. The pair is
  consistent only approximately, so the preset turns the inertia
  check off.
- **Stopping.** Center movement is the *exact* squared 2-Wasserstein distance. Between two
  uniform clouds of equal size the optimal plan is a permutation, so this is one
  `scipy.optimize.linear_sum_assignment` per cloud.
- **Scale and precision.** `reg` is in the units of the squared cost: scale the coordinates
  rather than `reg`, and keep it well below the cost differences that matter. In float32
  (the default), round-off grows with the ratio of the largest cost to the cost
  differences that matter. For time series, `(α T)²` can swamp the value costs. In `bench/new_geometries.py`,
  10 steps of 4 standard-normal values were tested. Against float64, the float32
  distances were off by 1e-6 (relative) at `(α T)² = 1e2`, 3e-4 at 1e6 and 2e-2 at 1e8.
  Use float64 when α must be large.
- **Speed.** On the CPU in float32, a fit of 5,000 clouds of 10 points in 4 dimensions with
  k = 8 took 79 s (33 iterations), much longer than Euclidean k-means on the same data. A
  GPU is the intended setting. `chunk` bounds how many cloud pairs are solved at once
  (memory: about `6 · chunk · m²` floats).

## PyTorch: GPUs and gradients

With `pip install "geolloyd[torch]"`, two pieces run in PyTorch. Both are dual-mode:

- **Called by `GeoLloyd`, with numpy arrays,** they compute on their `device` (default:
  CUDA if available, else CPU) without gradients and return float64 numpy.
- **Called with tensors,** they return tensors, and autograd flows through them, so the
  same objects can sit inside a model.

The pieces:

- **`sinkhorn_torch(cost, reg, ...)`** is `sinkhorn(cost, reg, batched=True)` in PyTorch:
  the same batched distance and the same vectorised log-domain barycenter, agreeing with it
  to round-off in float64. Gradients are exact: autograd differentiates through the
  Sinkhorn iterations, so they are gradients of the transport cost that `distance`
  returns. Memory then grows with iterations × problems, and a zero bin gets a
  near-infinite gradient.

  ```python
  import torch
  from geolloyd.geometries import sinkhorn_torch

  model = GeoLloyd(8, **sinkhorn_torch(C, reg=0.1), batch_size=2048,
                   backend="serial").fit(H)
  feats = torch.tensor(H[:64], requires_grad=True)     # e.g. a network's output
  D = model.distance(feats, model.cluster_centers_)     # (64, 8) tensor
  D.min(dim=1).values.sum().backward()                  # gradients reach feats
  ```

- **`torch_geometry(distance, mean)`** wraps your own PyTorch functions the same way:

  ```python
  from geolloyd import torch_geometry

  def sq_euclidean(X, C):
      return torch.cdist(X.flatten(1), C.flatten(1)) ** 2

  def mean(X, weights=None, init=None):
      return X.mean(dim=0)

  GeoLloyd(4, **torch_geometry(sq_euclidean, mean), backend="serial").fit(X)
  ```

Precision and devices:

- **float32** (`dtype="float32"`) is opt-in, with limits measured against float64
  (`geolloyd.geometries.sinkhorn_torch`):
  - `cost.max() / reg` must not exceed 60 (float64 allows 500). Beyond about 87,
    `exp(-cost / reg)` leaves float32's normal range.
  - Solves stop at a `stop_thr` of 1e-7 for the distance and 1e-6 for the barycenter.
    Below those, float32 solves stop converging, so a smaller `stop_thr` is refused.
  - On CUDA, TF32 matmuls must be off (`torch.set_float32_matmul_precision("highest")`).
    The geometry refuses to run with them on.
- **On CUDA**, use `backend="serial"` (or `"threads"`) and a large `batch_size`. Worker
  processes refuse CUDA, because each would open its own CUDA context.
- **Speed.** In the same run as the 20,000-histogram benchmark above (k = 8,
  `batch_size=2048`, `bench/sinkhorn_batched.py --torch`), `sinkhorn_torch` took 9.2 s on
  the CPU in float64, 10.5 s on an RTX 3050 laptop GPU in float64, and 1.5 s on that GPU
  in float32, against 25.2 s for `sinkhorn(batched=True)`. All three gave the default
  path's labels. Consumer GPUs run float64 at a small fraction of their float32 speed, so
  there only float32 gains.
- `import geolloyd` never imports PyTorch. POT imports it whenever it is installed, so
  `sinkhorn()` does too; set `POT_BACKEND_DISABLE_PYTORCH=1` to stop that.

### CPU kernels: PyTorch when installed

The L1 distance (`wasserstein1`, `tree_wasserstein`), the squared Euclidean distance
(`euclidean`) and the unweighted median (`wasserstein1`, `tree_wasserstein`) use PyTorch's
CPU kernels when PyTorch is installed, and scipy/numpy otherwise. Inputs and outputs stay
float64 numpy arrays, and the results do not depend on the path:
- **L1 and the median** are identical on both paths. `torch.cdist(p=1)` sums the same terms
  as scipy, and the median is `np.median`'s: `torch.median` for an odd count, and for an
  even count the midpoint of the two middle values from one sort, since `torch.median`
  returns the lower one.
- **Squared Euclidean** is summed directly per pair in PyTorch, while the fallback keeps
  the BLAS expansion `‖a‖² − 2a·b + ‖b‖²`. The two agree to round-off; the direct sum is
  the more accurate.

The gain comes from PyTorch's intra-op threads; on one thread its kernels are slower than
scipy's. In `bench/new_geometries.py` (100,000 points, 8 × 39 coordinates, k = 16), fits were 1.4 to 2.9 times
faster, with the same labels. PyTorch is imported on first use, so `import geolloyd` still
does not import it. Set `GEOLLOYD_DISABLE_TORCH=1` to use scipy/numpy anyway. The weighted
median (used when `mean` gets `weights`) stays in numpy.

## Parameters and diagnostics

| Parameter | What it controls |
|---|---|
| `init`, `n_init` | Starting centers: `"k-means++"` (D² sampling with your `distance`), `"random"` rows, an array, or a callable `init(X, k, rng)`. `n_init` restarts keep the lowest inertia. |
| `max_iter`, `center_tol`, `center_patience` | Stop after `center_patience` consecutive iterations whose largest center movement is below `center_tol`, or at `max_iter`. |
| `center_shift` | How center movement is measured: `center_shift(new, old) -> (k,)`. Defaults to `distance(new_j, old_j)` per cluster. |
| `reseed_empty`, `reseed_max_attempts`, `reseed_min_separation` | Restart an empty cluster at the mean of a badly fitted, distinct point. After `reseed_max_attempts` restarts, a cluster that empties again is retired. |
| `mean_subsample` | Compute each update from at most this many randomly chosen members. Reproducible under `random_state`. |
| `n_jobs`, `backend`, `batch_size` | Workers; `"processes"`, `"threads"` or `"serial"`; points per assignment task. Labels and centers don't depend on these. |
| `reuse` | Skip solves whose result is already known (default `True`). A cluster whose members didn't change keeps its center without calling `mean`, and each assignment pass re-evaluates `distance` only against centers that changed, starting from the columns k-means++ computed. Results are the same; only the solve counts drop. Assumes deterministic callables and a `mean` that depends only on the members (an iterative mean warm-started from `init`, like the Karcher mean, is reproduced to its own tolerance). |
| `bounds` | `"sqrt-metric"` declares that `sqrt(distance)` is a metric and prunes the assignment with Elkan's triangle-inequality bounds. Labels are the same; fewer `distance` evaluations, at some bookkeeping cost, so it pays off only when each evaluation is expensive. `fit` spot-checks the metric property and raises if it fails (it fails for Sinkhorn). |
| `validate` | A check run on `X` by `fit`, `predict` and `transform`. |
| `inertia_rtol` | Tolerance of the inertia-rise diagnostic. `None` turns it off. |
| `random_state` | An int, a `numpy.random.Generator`, or `None`. |

A fitted model carries:
- `labels_`, `cluster_centers_` and `inertia_`;
- `n_iter_` and `converged_` (`False` when `max_iter` stopped the fit);
- `inertia_history_` and `center_shift_history_`;
- `n_reseeds_`, `n_retired_clusters_`, `cluster_sizes_` and `empty_clusters_`;
- `n_solves_`, `n_distance_solves_`, `n_mean_solves_` and `n_unconverged_` (the solves
  actually made, so `reuse` and `bounds` lower them);
- `fit_time_seconds_` and `init_time_seconds_`.

`predict` returns nearest-center labels, and `transform` returns the full loss matrix.

The example notebook has a sweep plot for each parameter group above.

## Benchmarks

The benchmark harness lives in [`bench/`](bench/) in the repository; it isn't part of the
installed package. It needs the `[bench]` extra, installed from a clone with
`pip install -e ".[ot,bench]"`.

**What it compares:**
- **`run_bench.py`** runs four experiments (select some with `--only`):
  - `engine_vs_naive`: for every built-in geometry, the engine against
    [`naive.py`](bench/naive.py), a serial Lloyd loop with the same callables, the same
    initial centers and the same stopping rule. The comparison is about the engine, not
    about any geometry's maths.
  - `knobs`: `n_jobs`, `batch_size` and `mean_subsample` for the expensive means
    (Sinkhorn and SPD-AIRM), with the ARI of each fit against the full-update fit.
  - `scaling`: wall-clock against `n_samples`, `n_clusters` and point size.
  - `external`: reference points on matched geometries only. These are scikit-learn
    `KMeans` on Euclidean (a correctness check), pyRiemann `Kmeans(metric="riemann")` on
    SPD-AIRM, and a naive POT loop and an OTT-JAX Lloyd loop on CPU for Sinkhorn. OTT-JAX on
    GPU is not tested.
- **`speedups.py`** measures `reuse` and `bounds` against brute force (`reuse=False`), from
  the same k-means++ start, across several distance/mean pairs and datasets. It records
  distance and mean solves, wall time, iterations, and whether the labels match brute force
  exactly.
- **`sinkhorn_batched.py`** times the batched Sinkhorn distance against the per-row
  reference, for single `distance` calls and for full fits from the same initial centers.
  It reports how far each batched fit is from the reference (labels, centers, iterations,
  inertia) and splits the fit time into distance, barycenter and center shift. `--data`
  takes your own `(n, 42)` histograms.
- **`data.py`** generates the synthetic data in seconds: Gaussian-bump histograms on 1-D
  and 2-D grids, Wishart-perturbed SPD clusters, perturbed subspaces and Gaussian blobs.

**Methodology:**
- BLAS threads are pinned to 1, so all parallelism comes from `n_jobs`, and seeds are fixed.
- Initialisation is timed separately from the iterations, and the iteration count is
  recorded.
- Each run writes CSVs to `bench/results/`, plus a `<tag>_meta.json` with the machine, the
  thread settings and the library versions.
- `plot_bench.py` renders `docs/figures/<tag>_*.png` from those CSVs only, as medians with
  the interquartile range over repeats.

```bash
python bench/run_bench.py --smoke   # every code path at toy sizes, in under a minute
python bench/run_bench.py           # the full sweeps (slow)
python bench/plot_bench.py          # figures from the CSVs
python bench/speedups.py --smoke    # reuse/bounds at toy sizes; drop --smoke for the full matrix
```

Results and figures will be added here once the full runs are done.

## Related software

The idea of k-means with a pluggable distance and centroid is not new.
- **[flexclust](https://cran.r-project.org/package=flexclust)** (R; Leisch 2006) takes
  arbitrary distance and centroid functions in its k-centroids framework. geolloyd's design
  follows it. Use flexclust if you work in R.
- **[pyRiemann](https://pyriemann.readthedocs.io)** `Kmeans` clusters SPD/HPD matrices,
  and its `metric` parameter also takes a `{"mean": ..., "distance": ...}` dict, so a
  user-supplied pair works for matrices. Use it for SPD data within its ecosystem. Its
  `n_jobs` parallelises restarts rather than the assignment and update steps.
- **[geomstats](https://geomstats.github.io)** `RiemannianKMeans` works on any geomstats
  manifold, the hypersphere included, with its Fréchet mean. Use it when your space is a
  geomstats manifold. Note that its Grassmannian uses the geodesic distance, not the
  chordal/flag pair here.
- **[tslearn](https://tslearn.readthedocs.io)** `TimeSeriesKMeans` covers time series with
  Euclidean, DTW and soft-DTW metrics and their matched barycenters.
- **[POT](https://pythonot.github.io)** (Flamary et al. 2021) provides the optimal
  transport solvers and barycenters, exact, entropic and unbalanced, that the `sinkhorn`
  geometry calls. It doesn't cluster collections of histograms itself.
- **[OTT-JAX](https://github.com/ott-jax/ott)** (Cuturi et al. 2022) offers JAX Sinkhorn
  solvers and batched fixed-support barycenters, which can run on accelerators. Its
  `k_means` is Euclidean, but a Wasserstein k-means loop can be built on its barycenter
  solver if you want GPU or TPU execution.
- **[flexcluster](https://pypi.org/project/flexcluster/)** (PyPI, unmaintained) also takes
  a dissimilarity function and a centroid function.

What geolloyd adds is the engine around a pair. It takes any consistent pair you supply,
for any shape of point. It runs the assignment in batches across processes or threads,
prunes it with triangle-inequality bounds, skips updates whose members did not change and
warm-starts iterative means. It ships optimal-transport presets (entropic, unbalanced,
exact 1-D and tree Wasserstein, point clouds) and runs them on GPUs through PyTorch.

## Limitations

- **Local optima.** Lloyd's algorithm converges to a local optimum that depends on the
  starting centers. Use `n_init` restarts.
- **Subsampling is an approximation.** With `mean_subsample`, centers are noisy. Under the
  Sinkhorn preset's default `center_tol` such fits may never meet the stopping rule and run
  to `max_iter`. When subsampling, set a looser `center_tol` or a fixed `max_iter`.
- **Process start-up.** `backend="processes"` spawns its workers at the start of each
  `fit`, `predict` and `transform`. For small problems this costs more than it saves, so
  serial or threads may be the better choice.
- **GPU support covers the PyTorch geometries only.** `sinkhorn_torch`,
  `unbalanced_sinkhorn`, `point_cloud_sinkhorn` and `torch_geometry` wrappers run on a
  GPU. The other presets are numpy and run on the CPU.
- **Entropic blur.** Large `reg` blurs Sinkhorn barycenters and makes the distance
  positive between identical histograms.
- **Convergence is measured on center movement,** not on the objective.
- **Barycenter-based Wasserstein k-means can fail** on some distributions. Zhuang, Chen &
  Yang (NeurIPS 2022) analyse this and propose distance-based alternatives.
- **The consistency diagnostic is only a check.** It flags a rise in inertia, and doesn't
  prove that a user-supplied pair is consistent.

## References

- J.-D. Benamou, G. Carlier, M. Cuturi, L. Nenna, G. Peyré. Iterative Bregman projections
  for regularized transportation problems. *SIAM J. Sci. Comput.* 37(2), 2015.
- M. Cuturi. Sinkhorn distances: lightspeed computation of optimal transport. *NeurIPS*
  2013.
- M. Cuturi, A. Doucet. Fast computation of Wasserstein barycenters. *ICML* 2014.
- M. Cuturi et al. Optimal Transport Tools (OTT): a JAX toolbox for all things
  Wasserstein. arXiv:2201.12324, 2022.
- V. Arsigny, P. Fillard, X. Pennec, N. Ayache. Geometric means in a novel vector space
  structure on symmetric positive-definite matrices. *SIAM J. Matrix Anal. Appl.* 29(1),
  2007.
- B. Afsari. Riemannian Lp center of mass: existence, uniqueness, and convexity. *Proc.
  Amer. Math. Soc.* 139(2), 2011.
- I. S. Dhillon, D. S. Modha. Concept decompositions for large sparse text data using
  clustering. *Machine Learning* 42(1–2), 2001.
- B. Draper, M. Kirby, J. Marks, T. Marrinan, C. Peterson. A flag representation for
  finite collections of subspaces of mixed dimensions. *Linear Algebra Appl.* 451, 2014.
- R. Flamary et al. POT: Python Optimal Transport. *JMLR* 22(78), 2021.
- H. Karcher. Riemannian center of mass and mollifier smoothing. *Comm. Pure Appl. Math.*
  30(5), 1977.
- F. Leisch. A toolbox for K-centroids cluster analysis. *Comput. Stat. Data Anal.* 51(2),
  2006.
- X. Pennec, P. Fillard, N. Ayache. A Riemannian framework for tensor computing. *IJCV*
  66(1), 2006.
- Y. Zhuang, X. Chen, Y. Yang. Wasserstein K-means for clustering probability
  distributions. *NeurIPS* 2022.

## Contributing

New geometries are welcome. [`CONTRIBUTING.md`](CONTRIBUTING.md) says what one needs: a
consistent pair, a validator, tests and a row in the tables above.

## Citing

If you use geolloyd, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub's "Cite
this repository" button).

## Status

Version 0.x, under active development: the API may change between minor versions. The
package supports work in progress on clustering cloud regimes.

MIT licensed.
