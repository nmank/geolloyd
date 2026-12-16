# geolloyd: k-means for any geometry with a distance and a mean

*This is the long version of the [README](../README.md). It covers the method, the built-in
geometries, the measurements, and the full parameter reference.*

**Contents.**
[1 Introduction](#1-introduction) ·
[2 Method](#2-method) ·
[3 Geometries](#3-geometries) ·
[4 PyTorch](#4-pytorch) ·
[5 Experiments](#5-experiments) ·
[6 Limitations](#6-limitations) ·
[References](#references) ·
[Appendix](#appendix-parameters-and-fitted-attributes)

## 1 Introduction

Lloyd's $k$-means algorithm is a workhorse of data analysis, and it asks for very little. It
needs a way to score points against centers and a way to average the points in a cluster.
However, most implementations fix both choices to the squared Euclidean distance and the
arithmetic mean, even when the data are histograms, covariance matrices, subspaces, or
directions. In this work, we present `geolloyd`, a scikit-learn-compatible implementation in
which the user supplies the geometry as a `distance` and a `mean`.

Two uses motivated the package. In interpretability work, features and embeddings are
directions compared by cosine similarity, and the sphere presets cluster them as such. In
climate science, cloud regimes are found by clustering joint histograms of cloud-top pressure
and optical depth. There, optimal transport compares two histograms by how far mass has to
move between bins, rather than bin by bin.

In these geometries a single distance or mean can be expensive, so `geolloyd` concentrates on
the engine around the pair. It runs the assignment in batches across processes or threads,
prunes it with triangle-inequality bounds, skips updates whose members did not change, and
warm-starts iterative means. It also ships optimal-transport presets (entropic, unbalanced,
exact 1-D and tree Wasserstein, and point clouds) and runs them on GPUs through PyTorch.

First, we describe the algorithm and what makes a distance and a mean compatible (§2). Next, we
go through the built-in geometries (§3) and their PyTorch versions (§4). Then, we report
timings (§5). Finally, we discuss limitations (§6).

### Related software

The idea of $k$-means with a pluggable distance and centroid is not new.

- **[flexclust](https://cran.r-project.org/package=flexclust)** (R, Leisch 2006) takes arbitrary
  distance and centroid functions in its k-centroids framework, and our design follows it. Use
  flexclust if you work in R.
- **[pyRiemann](https://pyriemann.readthedocs.io)** `Kmeans` clusters SPD/HPD matrices. Its
  `metric` parameter also takes a `{"mean": ..., "distance": ...}` dict, so a user-supplied pair
  works for matrices. Use it for SPD data within its ecosystem. Its `n_jobs` parallelizes
  restarts rather than the assignment and update steps.
- **[geomstats](https://geomstats.github.io)** `RiemannianKMeans` works on any geomstats
  manifold, the hypersphere included, with its Fréchet mean. Use it when your space is a
  geomstats manifold. Notice that its Grassmannian uses the geodesic distance, not the
  chordal/flag pair used here.
- **[tslearn](https://tslearn.readthedocs.io)** `TimeSeriesKMeans` covers time series with
  Euclidean, DTW, and soft-DTW metrics and their matched barycenters.
- **[POT](https://pythonot.github.io)** (Flamary et al. 2021) provides the exact, entropic, and
  unbalanced solvers and barycenters that the `sinkhorn` geometry calls. It does not cluster
  collections of histograms itself.
- **[OTT-JAX](https://github.com/ott-jax/ott)** (Cuturi et al. 2022) offers JAX Sinkhorn solvers
  and batched fixed-support barycenters, which can run on accelerators. Its `k_means` is
  Euclidean, but a Wasserstein $k$-means loop can be built on its barycenter solver if you want
  GPU or TPU execution.
- **[flexcluster](https://pypi.org/project/flexcluster/)** (PyPI, unmaintained) also takes a
  dissimilarity function and a centroid function.

## 2 Method

### 2.1 Lloyd's algorithm with a pluggable pair

Let $x_1, \dots, x_n$ be data points, which can be arrays of any shape, and let $d(x, c)$ be the
loss of representing $x$ by a center $c$. We seek centers and labels with a small total loss,
also called the inertia,

```math
\min_{c_1, \dots, c_k} \; \sum_{i=1}^{n} \min_{j} \, d(x_i, c_j).
```

Lloyd's algorithm alternates two steps. First, it assigns each point to the center with the
lowest loss. Then, it replaces each center by the mean of its members.

In code, the two steps are two callables.

```python
distance(X_batch, centers) -> ndarray of shape (len(X_batch), len(centers))
mean(X_members, weights=None, init=None) -> one center
```

The distance is one-to-many on purpose. It receives a batch of points and all centers at once,
so a solver that handles several targets in one call can use that. The `init` argument of the
mean is the previous center of the cluster, which is useful for warm-starting iterative means.

### 2.2 Consistent pairs

The total loss can only decrease when the mean minimizes the summed distance over the cluster.

> **Definition (consistent pair).** A distance $d$ and a mean $m$ form a consistent pair if, for
> every cluster with members $x_1, \dots, x_N$, the center $m(x_1, \dots, x_N)$ minimizes
> $\sum_i d(x_i, c)$ over $c$.

For example, the arithmetic mean minimizes the sum of *squared* Euclidean distances, so it is
consistent with the squared distance and not with the distance itself. Returning a plain distance
with an arithmetic mean is the most common mistake. The median, on the other hand, is consistent
with the Manhattan distance.

The built-in pairs are consistent in the following sense.

| Preset | Distance (loss) | Mean | Consistency |
|---|---|---|---|
| `euclidean()` | squared Euclidean | arithmetic mean | exact |
| `sinkhorn(cost, reg)` | entropic OT cost (`ot.sinkhorn2`) | entropic barycenter (the iteration of `ot.barycenter`) | approximate |
| `wasserstein1(n_bins)` | exact $W_1$ on 1-D histograms | pointwise median of the CDFs | exact |
| `spd_affine_invariant()` | squared affine-invariant distance | Karcher mean (fixed-point iteration) | exact, up to the tolerance of the iteration |
| `spd_log_euclidean()` | squared log-Euclidean distance | `expm(mean(logm(X)))` | exact |
| `subspace_chordal()` | squared chordal distance | flag mean | exact for fixed dimension $p$ |
| `sphere_chordal()` | squared chordal distance | normalized mean | exact |
| `sphere_geodesic()` | squared arc length | Karcher mean (fixed-point iteration) | exact, up to the tolerance of the iteration |
| `tree_wasserstein(emb)` | exact $W_1$ under a tree metric | coordinate-wise median of the embeddings | exact, with relaxed centers (§3.4) |
| `unbalanced_sinkhorn(cost)` | unbalanced OT cost at the entropic plan | unbalanced entropic barycenter | approximate |
| `point_cloud_sinkhorn()` | entropic OT cost between uniform point clouds | free-support entropic barycenter | approximate |

`GeoLloyd` records the inertia of every assignment pass in `inertia_history_`. It warns once per
fit if the inertia rises by more than a relative `inertia_rtol` (default `1e-6`), which usually
means an inconsistent pair. For the Sinkhorn pair a rise is expected for two reasons. The
barycenter minimizes the *regularized* objective while the distance reports the transport cost,
and the entropic cost of a histogram with itself is positive. Therefore, the presets with
approximate pairs set `inertia_rtol=None`, which turns the check off. The check is also skipped
when `mean_subsample` is set, because subsampled updates are noisy by design.

### 2.3 Initialization, stopping, and empty clusters

**Initialization.** The default is k-means++, which samples by $D^2$ using the losses that
`distance` returns. Random rows, an array, or a callable also work, and `n_init` restarts keep
the run with the lowest inertia.

**Stopping.** Convergence is measured on how far the centers move, in the terms of the geometry.
By default the movement of center $j$ is the distance between its new and old positions, and a
geometry can supply its own `center_shift`. The fit stops after `center_patience` consecutive
iterations in which the largest movement is below `center_tol`, or at `max_iter`.

**Empty clusters.** A cluster that wins no points restarts at a badly fitted point that is
distinct from the other restarts. After `reseed_max_attempts` restarts, a cluster that empties
again is retired. Two restarts count as distinct when their half-L1 distance exceeds
`reseed_min_separation`. The default, `1e-3`, is in the units of `X` and suits unit-mass
histograms. On data whose rows differ by less, only one empty cluster per pass can restart and the
others are retired at once. `reseed_min_separation="auto"` sets the threshold to $10^{-3}$ times
the mean half-L1 distance of the rows from their coordinate-wise mean, so a rescaled `X` gives the
same fit, and an empty cluster that finds no restart point waits for the next pass instead of
being retired.

### 2.4 Doing less work

**Reuse.** With `reuse=True` (the default), a cluster whose members did not change keeps its
center without calling `mean`. Each assignment pass re-evaluates `distance` only against centers
that changed, starting from the columns that k-means++ computed. The results are the same and
only the solve counts drop. This assumes deterministic callables and a mean that depends only on
the members. An iterative mean warm-started from `init`, such as the Karcher mean, is reproduced
to its own tolerance.

**Bounds.** Setting `bounds="sqrt-metric"` declares that $\sqrt{d}$ is a metric and prunes the
assignment with triangle-inequality bounds (Elkan 2003). The labels are the same and fewer
distances are evaluated, at some bookkeeping cost, so it pays off only when each evaluation is
expensive. `fit` spot-checks the metric property and raises an error if it fails, as it does for
Sinkhorn.

**Subsampling.** With `mean_subsample`, each update uses at most that many randomly chosen
members, reproducibly under `random_state`.

### 2.5 Parallel backends

- **`"processes"`** (the default when `n_jobs > 1`) sends the callables to worker processes. They
  must therefore be picklable and importable, which means module-level functions or classes rather
  than lambdas, closures, or functions defined in a notebook. `GeoLloyd` checks this before
  fitting and says what to change. Workers start with `spawn`, which re-imports your script, so
  put the code of a script under `if __name__ == "__main__":`.
- **`"threads"`** needs no pickling. It runs in parallel only while the callables release the GIL,
  which numpy-heavy code usually does and Python loops do not.
- **`n_jobs=None`** (the default) runs everything serially in the calling process.

## 3 Geometries

All presets live in `geolloyd.geometries` and return a dict to unpack into `GeoLloyd`. Each one
includes a `validate` callable that rejects inputs the geometry cannot handle. They need only
numpy and scipy, except for `sinkhorn` (POT) and the presets marked as needing PyTorch.

To override a value that a preset sets, merge dicts, since passing the same keyword twice is a
`TypeError`.

```python
GeoLloyd(3, **{**geometries.sinkhorn(cost=C), "center_tol": 1e-4})
```

### 3.1 Euclidean vectors

`euclidean()` uses the squared Euclidean distance on the flattened points with the arithmetic
mean. From the same initial centers it reproduces the `KMeans` of scikit-learn, which the test
suite checks.

### 3.2 Histograms under entropic optimal transport

`sinkhorn(cost, reg=0.1, method="sinkhorn_log", num_iter=3000, stop_thr=1e-7, batched=False)`

Points are histograms, i.e., nonnegative rows that sum to 1. The validator checks the sum to
within `1e-5` and does not rescale, so normalize first with `X = X / X.sum(axis=1, keepdims=True)`.
Balanced OT between rows of unequal mass does not converge, and clusters would follow total mass
rather than shape. `num_iter` must be at least 1. Given a ground cost $C$
between bins, the entropic plan between histograms $a$ and $b$ is

```math
P^\star = \arg\min_{P \mathbf{1} = a, \; P^\top \mathbf{1} = b} \; \langle P, C \rangle - \varepsilon H(P),
\qquad d(a, b) = \langle P^\star, C \rangle,
```

where $H$ is the entropy and $\varepsilon$ is `reg`. In other words, we regularize the problem to
find the plan and then report what that plan costs to carry out.

**Distance.** Each histogram goes to the center with the lowest entropic transport cost, computed
with `ot.sinkhorn2` (Cuturi 2013) against all centers at once.

**Mean.** Each center becomes the entropic Wasserstein barycenter of its members (Cuturi & Doucet
2014, Benamou et al. 2015). With the default `method="sinkhorn_log"` we run the log-domain
iteration of `ot.barycenter`, vectorized over the members instead of looping over them in Python.
It stops on the same iteration as POT and matches it to round-off. Above `cost.max() / reg = 500`
it calls `ot.barycenter` itself.

**Stopping.** Center movement is measured with *exact* OT, `ot.emd2`, between each old and new
center, both renormalized to unit mass. Exact OT is zero when a center does not move, which the
entropic cost is not. The default `center_tol=9e-5` was derived for a max-normalized Euclidean
cost on a 6 × 7 grid, where an exact-OT movement below 9e-5 implies a Euclidean movement below
1e-3. For another cost, the analogous value is $10^{-3} c_{\min} / \sqrt{2}$, with $c_{\min}$ the
smallest off-diagonal cost (see `geolloyd.geometries.sinkhorn.CENTER_TOL`).

**Choosing `reg`.** Larger values make solves cheaper and better conditioned but blur the
barycenters. Smaller values need more solver iterations. A solve that reaches `num_iter` keeps its
last iterate and is counted in `n_unconverged_`, with one aggregated `ConvergenceWarning` per fit.

**Zero bins.** The default per-row distance takes the log of every bin, so `fit` rejects rows with
a zero bin. Either add a small floor and renormalize, or use `batched=True`, which accepts zero
bins.

```python
X = (X + 1e-6) / (X + 1e-6).sum(axis=1, keepdims=True)
```

**Batched solves.** With `batched=True`, every (histogram, center) pair of a batch is solved at
once. The pairs share one cost matrix, so each Sinkhorn iteration is two matrix products. Each
pair still stops on its own, so the costs, the labels, and the `n_unconverged_` count match the
default path to round-off. On 42-bin histograms a `distance` call is several hundred times faster.
Because this is plain rather than log-domain Sinkhorn, `method` then applies to the barycenter
only, and `cost.max() / reg` must not exceed 500 (`sinkhorn` raises otherwise).

```python
GeoLloyd(8, **geometries.sinkhorn(cost=C, reg=0.1, batched=True), batch_size=1024,
         backend="serial")
```

Use a `batch_size` of a few hundred to a few thousand with `backend="serial"` or `"threads"`. The
default `batch_size=32` hides most of the gain, and `batch_size=None` is slower too because its
working arrays no longer fit in cache. BLAS already uses every core, so `"processes"` would
oversubscribe them.

Once the distance is batched, the barycenter is about half of the fit time. Setting
`method="sinkhorn"` makes it plain Sinkhorn too, which is 2 to 2.5 times faster. On the 6 × 7 grid
with `reg` from 0.02 to 0.1, its centers matched the log-domain ones to about 1e-9 in exact OT,
far below `center_tol`. The log-domain barycenter stays the default because it is the stable one
at small `reg`.

#### Choosing a cost matrix

The ground cost `cost[i, j]` is the price of moving mass from bin $i$ to bin $j$. It is
**required** because there is no safe default, and it has to describe the actual layout of the
bins.

<p align="center">
  <img src="figures/cost_matrix.svg" alt="Two 6 by 7 grids shaded by the cost of moving mass from one marked bin at the end of a row. Under the 2-D cost the first bin of the next row costs 0.6066. Under a 1-D cost on the flattened bins it costs 0.0006." width="85%">
</p>

A 2-D histogram flattened into a vector is the common trap. On a 6 × 7 grid flattened to 42 bins, a
1-D cost treats the last bin of one row as the neighbor of the first bin of the next, and the
clusters it finds can be meaningless. Build the cost from the grid instead.

```python
from geolloyd.geometries.cost import grid_cost_matrix

C = grid_cost_matrix((6, 7))                        # 2-D grid, squared Euclidean, max-normalized
C = grid_cost_matrix((40,), metric="euclidean")     # 1-D grid, W1-type cost
C = grid_cost_matrix((3, 4), spacing=[[0.0, 1.3, 3.6], 2.0])  # bin coordinates or widths per axis
```

The default `metric="sqeuclidean"` is the usual choice for barycenters (a $W_2$-type cost), and
`"euclidean"` gives a $W_1$-type cost. Any nonnegative square matrix can be passed instead. The
[notebook](../examples/getting_started.ipynb) shows the effect on clusters of the same data.

### 3.3 Histograms on a line

`wasserstein1(n_bins, spacing=None, normalize=True)`

On a line, exact optimal transport has closed forms for both halves of the pair, so this geometry
needs no solver and no POT. Each row is divided by its mass, so rows are compared as probability
distributions, and zero bins are fine.

**Distance.** Let $F(x)$ be the cumulative distribution (CDF) of a histogram $x$ and $\Delta_j$ the
gap between bins $j$ and $j + 1$. The exact 1-Wasserstein distance is

```math
W_1(x, c) = \sum_j \Delta_j \, \lvert F(x)_j - F(c)_j \rvert .
```

It equals `ot.emd2` under `grid_cost_matrix((n_bins,), metric="euclidean")`, and $d(x, x) = 0$.

**Mean.** The sum above separates over $j$, so the exact barycenter is the pointwise median of the
CDFs of the members (weighted, when `weights` are given), turned back into a histogram. When the
members split evenly the median is an interval and we use its midpoint, as in `np.median`. The
median minimizes the summed distance globally, so the pair is exactly consistent and the inertia
check stays on. In other words, Lloyd's algorithm here is k-medians on the CDFs.

**Spacing.** `spacing` places the bins as one axis of `grid_cost_matrix` does, with `None` for unit
spacing, a bin width, or strictly increasing bin coordinates. With `normalize=True` the gaps are
divided by the span of the bins, so $W_1$ lies in $[0, 1]$.

**Stopping.** Center movement is the $W_1$ distance itself, which is exact. The preset sets
`center_tol` to $10^{-3} \min_j \Delta_j / \sqrt{2}$, so a movement below it is a Euclidean
movement below 1e-3.

**Practical notes.** The closed forms hold in 1-D only. On a 2-D grid, $L^1$ between CDFs is not
$W_1$ and pointwise medians of 2-D CDFs need not be CDFs, so use `sinkhorn` there. Since
$\sqrt{W_1}$ is a metric, `bounds="sqrt-metric"` is valid, but an evaluation costs about as much as
a Euclidean one and the bounds rarely pay off. Like any k-medians fit on many points, this one can
need more than the default `max_iter=20`.

```python
GeoLloyd(8, **geometries.wasserstein1(20), batch_size=2048, backend="serial",
         max_iter=300).fit(H)  # H: (n, 20) histograms
```

### 3.4 Histograms on a tree

`tree_wasserstein(embedding)`

Here the bins sit on the nodes of a weighted tree, for example categories in a hierarchy. The
ground cost between two bins is the summed edge weight of the path between them.

**Distance.** Under such a tree metric, exact OT again has a closed form (Evans & Matsen 2012, Le
et al. 2019),

```math
W_1(x, c) = \sum_e w_e \, \lvert x(e) - c(e) \rvert ,
```

where $w_e$ is the weight of edge $e$ and $x(e)$ is the mass of the unit-mass histogram $x$ below
it. This is an $L^1$ distance between linear embeddings of the histograms, so it needs no solver
and costs about as much as a Euclidean distance. For instance, a path is a tree, and on a path this
is `wasserstein1`.

```python
from geolloyd.geometries import TreeEmbedding, tree_wasserstein

# parents[i]: parent node of node i (-1 for the root)
# weights[i]: weight of that edge
# bins: node of each histogram bin (default: the leaves)
emb = TreeEmbedding(parents, weights, bins=bins)
Y = emb(H)                         # H: (n, ..., n_bins) -> Y: (n, ..., n_edges)
model = GeoLloyd(8, **tree_wasserstein(emb), max_iter=300, batch_size=2048,
                 backend="threads", n_jobs=16).fit(Y)
```

Notice that `fit` takes `emb(H)`, not `H`. Each slice of the trailing dimensions is one histogram,
and the loss sums $W_1$ over the slices. Therefore `H` of shape `(n, T, n_bins)` is a product
geometry, with for example one histogram per time step.

**Mean.** The mean is the coordinate-wise median of the embeddings of the members. It minimizes the
summed $L^1$ loss over all of $\mathbb{R}^E$, so the pair is exactly consistent (k-medians) and the
inertia check stays on. However, the median need not be the embedding of a histogram, since the
subtree masses of a histogram satisfy $x(\text{parent}) \geq \sum x(\text{children})$. Centers are
thus a relaxation, and `emb.project(center)` returns the histogram whose embedding is closest in
$L^1$ (one small linear program per slice). Distances between two points are always exact.

**Practical notes.** `emb.cost_matrix()` gives the ground cost of the tree between the bins, for
checks against `ot.emd2` or for use with `sinkhorn`. With PyTorch installed, the distance and the
median use its CPU kernels (§4.3). k-medians can need more iterations than k-means, so raise
`max_iter`.

### 3.5 SPD matrices

Points are symmetric positive definite matrices of shape `(n, d, d)`, such as covariances.

**Affine-invariant.** `spd_affine_invariant(max_iter=50, tol=1e-8)` uses the squared
affine-invariant distance

```math
d(X, C) = \sum_i \log^2 \lambda_i \left( C^{-1/2} X C^{-1/2} \right),
```

where $\lambda_i$ are the eigenvalues. Its mean is the Karcher mean, computed by a fixed-point
iteration warm-started from the previous center (Pennec, Fillard & Ayache 2006). This is the same
geometry as `Kmeans(metric="riemann")` in pyRiemann. The root of the loss is the geodesic distance,
so the preset sets `bounds="sqrt-metric"`.

**Log-Euclidean.** `spd_log_euclidean()` uses $\lVert \log X - \log C \rVert_F^2$ and the
closed-form mean $\exp(\text{mean}(\log X))$ (Arsigny et al. 2007).

**Conditioning.** Both presets reject matrices with a condition number above $10^{12}$
(`geolloyd.geometries.spd.MAX_CONDITION`). Beyond about $10^{14}$ the eigensolve in the
affine-invariant distance returns NaN, fails to converge, or gives $d(X, X) > 0$. The validator
refuses such matrices instead of repairing them, since shrinkage or a ridge is a modeling choice.

### 3.6 Subspaces

`subspace_chordal()`

Points are $p$-dimensional subspaces of $\mathbb{R}^d$, given as $d \times p$ matrices with
orthonormal columns. The data have shape `(n, d, p)`, with the same $p$ for all points. For
example, $p = 1$ gives lines through the origin.

The distance is the squared chordal distance $p - \lVert X^\top C \rVert_F^2$. The mean is the flag
mean, i.e., the first $p$ left singular vectors of all member bases placed side by side (Draper et
al. 2014). The root of the loss, $\lVert XX^\top - CC^\top \rVert_F / \sqrt{2}$, is a metric, so the
preset sets `bounds="sqrt-metric"`. The validator accepts bases with
$\lVert X^\top X - I \rVert \leq 10^{-8}$, and the distance and mean re-orthonormalize them with a
QR decomposition first. Without that step, $d(X, X) > 0$ and the root of the loss would not be a
metric.

### 3.7 Unit vectors on the sphere

Points are unit vectors in $\mathbb{R}^d$ of shape `(n, d)` with $d \geq 2$, such as normalized
embeddings, text vectors, or directions. The validator asks for rows of norm 1 to within `1e-6`.
The distances and means renormalize the rows first, so embeddings normalized in float32 (about
1e-7 off) behave like exactly unit rows.

```python
X = X / np.linalg.norm(X, axis=1, keepdims=True)
model = GeoLloyd(10, **geometries.sphere_chordal(), random_state=0).fit(X)
```

**Chordal.** `sphere_chordal()` is spherical k-means (Dhillon & Modha 2001). The loss is the squared
chordal distance $2(1 - \langle x, c \rangle) = \lVert x - c \rVert^2$, which is one matrix product
per batch. The mean is the mean of the members rescaled to unit length, in closed form. If the
members cancel out (antipodal points), where no direction is defined, the cluster keeps its previous
center and a warning is emitted.

**Geodesic.** `sphere_geodesic(max_iter=50, tol=1e-8)` is the intrinsic, Riemannian version. The
loss is the squared great-circle distance $\arccos(\langle x, c \rangle)^2$, and the mean is the
Karcher mean, computed by a fixed-point iteration warm-started from the previous center. It is
unique when a cluster lies in an open hemisphere (Karcher 1977, Afsari 2011).

The two agree when clusters are tight, since $2(1 - \cos \theta) \approx \theta^2$ for small angles
$\theta$. Chordal distance and arc length are both metrics, so both presets set
`bounds="sqrt-metric"`.

### 3.8 Measures of unequal mass

`unbalanced_sinkhorn(cost, reg=0.05, reg_m=1.0)` needs PyTorch (`geolloyd[torch]`).

Points are nonnegative measures on fixed bins, of any total mass and with zero bins allowed. With
shape `(n, ..., n_bins)` each point holds several measures and the loss sums over them, for example
one measure over time per variable of a multivariate series. All bins share one ground `cost`. Mass
need not be conserved. Instead, creating or destroying it costs `reg_m` times a generalized KL
divergence on each marginal (Chizat et al. 2018), as in `ot.unbalanced.sinkhorn_unbalanced`.

```python
from geolloyd.geometries import unbalanced_sinkhorn
from geolloyd.geometries.cost import grid_cost_matrix

C = grid_cost_matrix((T,), metric="euclidean", normalize=False)   # |t - t'| in steps
model = GeoLloyd(8, **unbalanced_sinkhorn(C, reg=0.1, reg_m=2.0), batch_size=1024,
                 backend="serial").fit(X)                         # X: (n, S, T) masses
```

**Distance.** With $P$ the plan of the entropic problem (`reg_type="entropy"` in POT) and $\rho$ the
penalty `reg_m`, we report the unregularized unbalanced cost

```math
d(a, b) = \langle P, C \rangle + \rho \, \mathrm{KL}(P \mathbf{1} \mid a) + \rho \, \mathrm{KL}(P^\top \mathbf{1} \mid b).
```

This is the `total_cost` of POT without the entropy term, so it tends to the exact unbalanced cost
as `reg` shrinks. All problems of a batch are solved together in the log domain, so empty bins and
empty measures are safe. The tests check it against `ot.unbalanced.sinkhorn_unbalanced` and, at
small `reg`, against the exact `ot.unbalanced.lbfgsb_unbalanced`.

**Mean.** We use the fixed-support `barycenter_unbalanced_sinkhorn` of POT, in the log domain and
vectorized over the measures. It matches `ot.unbalanced.barycenter_unbalanced` in the tests. The
pair is consistent only approximately, so the preset turns the inertia check off.

**Stopping.** Center movement is the $L^1$ change of the bins. The entropic distance never reaches
zero, so no tolerance on it could be met.

**Choosing `reg_m`.** Destroying mass $m$ and recreating it elsewhere costs at most about
$2 \rho m$, while moving it costs $m$ times the ground cost. Mass is therefore moved only across
costs below about $2\rho$. On a time axis in unit steps, `reg_m` is roughly the largest shift still
treated as "the same, earlier or later." Large values approach balanced OT between measures of equal
mass but slow convergence, because the scaling exponent $\rho / (\rho + \varepsilon)$ tends to 1.

**Why not `ot.unbalanced.uot_1d`?** The exact 1-D solver of POT (Frank–Wolfe) is batched and fast,
but it converged slowly on step-like measures that mix near-empty and full bins (§5.4). In POT
0.9.7, `require_sort=False` also fails with an unbound local variable.

### 3.9 Point clouds

`point_cloud_sinkhorn(reg=1.0, ...)` needs PyTorch (`geolloyd[torch]`).

A point is a cloud of $m$ points in $\mathbb{R}^d$ with uniform weights, an array of shape `(m, d)`.
With shape `(n, ..., m, d)` each point holds several clouds and the loss sums over them. The ground
cost is the squared Euclidean distance between cloud points. Unlike the histogram geometries, the
support is free and every cloud has its own locations.

For example, a time series fits as the cloud of its points $(\alpha t, x_t)$, where $\alpha$ sets
what one step in time costs against a unit change in value. As $\alpha$ grows, OT can only match
equal times and the loss tends to the Euclidean $\sum_t \lVert x_t - c_t \rVert^2 / m$. As $\alpha$
shrinks, time is ignored, and two series that visit the same values in another order become close.

```python
from geolloyd.geometries import point_cloud_sinkhorn

t = alpha * np.arange(T)
X = np.concatenate([np.broadcast_to(t[None, :, None], (n, T, 1)), values], axis=-1)  # (n, T, 1 + d)
model = GeoLloyd(8, **point_cloud_sinkhorn(reg=1.0), batch_size=4096,
                 backend="serial").fit(X)
```

**Distance.** The loss is the transport cost $\langle P, C \rangle$ of the entropic plan, from
log-domain Sinkhorn with all problems of a batch solved together. As with `sinkhorn`, it is the
transport cost and not the regularized objective, and $d(x, x) > 0$ by an amount that shrinks with
`reg`.

**ε-scaling.** Before iterating at `reg`, we iterate the potentials at regularizations that halve
from the largest cost down to `reg`, ten steps each (`eps_scaling=(0.5, 10)`). This leaves the fixed
point unchanged and reaches it much sooner (§5.3). The cost converges much faster than the worst
marginal, so the defaults (`num_iter=100`, `stop_thr=1e-3`) favor speed. A call with solves still
open at `num_iter` warns once and names how many. `n_unconverged_` counts those calls, not the
solves.

**Mean.** The mean is the free-support entropic barycenter with $m$ support points (Cuturi & Doucet
2014, Algorithm 2). It repeats $Y \leftarrow \sum_i w_i \operatorname{diag}(P_i \mathbf{1})^{-1} P_i X_i$,
with $P_i$ the plan from $Y$ to member $i$. Dividing by each row's mass, rather than multiplying by
$m$, keeps the barycenter exact under translation, since Sinkhorn meets the row marginal $1/m$ only
to `stop_thr`. It starts from the previous center, so the `bary_iter=5` steps per call accumulate over
the fit. The pair is consistent only approximately, so the preset turns the inertia check off.

**Stopping.** Center movement is the *exact* squared 2-Wasserstein distance. Between two uniform
clouds of equal size the optimal plan is a permutation, so this is one
`scipy.optimize.linear_sum_assignment` per cloud.

**Scale and precision.** `reg` is in the units of the squared cost. Scale the coordinates rather
than `reg`, and keep it well below the cost differences that matter. In float32 (the default),
round-off grows with the ratio of the largest cost to the cost differences that matter. For time
series $(\alpha T)^2$ can swamp the value costs, so use float64 when $\alpha$ must be large (§5.3).
`chunk` bounds how many cloud pairs are solved at once, with memory of about $6 \cdot$ `chunk`
$\cdot m^2$ floats.

## 4 PyTorch

With `pip install "geolloyd[torch]"`, `sinkhorn_torch` and `torch_geometry` run in PyTorch. Both are
dual-mode. Called by `GeoLloyd` with numpy arrays, they compute on their `device` (CUDA if
available, else CPU) without gradients and return float64 numpy. Called with tensors, they return
tensors and autograd flows through them, so the same objects can sit inside a model.

### 4.1 The two entry points

**`sinkhorn_torch(cost, reg, ...)`** is `sinkhorn(cost, reg, batched=True)` in PyTorch. It has the
same batched distance and the same vectorized log-domain barycenter, and agrees with them to
round-off in float64. Gradients are exact, in the sense that autograd differentiates through the
Sinkhorn iterations and gives gradients of the transport cost that `distance` returns. Memory then
grows with iterations × problems, and a zero bin gets a near-infinite gradient.

```python
import torch
from geolloyd.geometries import sinkhorn_torch

model = GeoLloyd(8, **sinkhorn_torch(C, reg=0.1), batch_size=2048,
                 backend="serial").fit(H)
feats = torch.tensor(H[:64], requires_grad=True)     # e.g. a network's output
D = model.distance(feats, model.cluster_centers_)     # (64, 8) tensor
D.min(dim=1).values.sum().backward()                  # gradients reach feats
```

**`torch_geometry(distance, mean)`** wraps your own PyTorch functions the same way.

```python
from geolloyd import torch_geometry

def sq_euclidean(X, C):
    return torch.cdist(X.flatten(1), C.flatten(1)) ** 2

def mean(X, weights=None, init=None):
    return X.mean(dim=0)

GeoLloyd(4, **torch_geometry(sq_euclidean, mean), backend="serial").fit(X)
```

### 4.2 Precision and devices

Single precision (`dtype="float32"`) is opt-in for `sinkhorn_torch`, with limits measured against
float64.

- `cost.max() / reg` must not exceed 60, where float64 allows 500. Beyond about 87, `exp(-cost / reg)`
  leaves the normal range of float32.
- Solves stop at a `stop_thr` of 1e-7 for the distance and 1e-6 for the barycenter. Below those,
  float32 solves stop converging, so a smaller `stop_thr` is refused.
- On CUDA, TF32 matmuls must be off (`torch.set_float32_matmul_precision("highest")`). The geometry
  refuses to run with them on.

On CUDA, use `backend="serial"` (or `"threads"`) and a large `batch_size`. Worker processes refuse
CUDA, because each would open its own CUDA context. Consumer GPUs run float64 at a small fraction of
their float32 speed, so there only float32 gains.

`import geolloyd` never imports PyTorch. POT imports it whenever it is installed, so `sinkhorn()`
does too. Set `POT_BACKEND_DISABLE_PYTORCH=1` to stop that.

### 4.3 CPU kernels

When PyTorch is installed, the $L^1$ distance and the unweighted median (`wasserstein1`,
`tree_wasserstein`) and the squared Euclidean distance (`euclidean`) use its CPU kernels. Otherwise
they use scipy/numpy. Inputs and outputs stay float64 numpy arrays, and the results do not depend on
the path.

- **L1 and the median** are identical on both paths. `torch.cdist(p=1)` sums the same terms as
  scipy. The median is that of `np.median`, from `torch.median` for an odd count. For an even count
  it is the midpoint of the two middle values from one sort, since `torch.median` returns the lower
  one.
- **Squared Euclidean** is summed directly per pair in PyTorch, while the fallback keeps the BLAS
  expansion $\lVert a \rVert^2 - 2 a \cdot b + \lVert b \rVert^2$. The two agree to round-off, and
  the direct sum is the more accurate.

The gain comes from the intra-op threads of PyTorch. On one thread its kernels are slower than those
of scipy. Set `GEOLLOYD_DISABLE_TORCH=1` to use scipy/numpy anyway. The weighted median (used when
`mean` gets `weights`) stays in numpy.

## 5 Experiments

These experiments measure how long fits take and whether the faster paths return the same answer.
All data are synthetic with fixed seeds. The scripts are in [`bench/`](../bench/README.md), and the
CSVs behind the tables are in `bench/results/`.

### 5.1 Batched and GPU Sinkhorn

We fit 20,000 histograms of 42 bins with $k = 8$, from the same initial centers, with 8 BLAS threads
(`bench/sinkhorn_batched.py --torch`). The baseline is the default path with 8 processes and
`batch_size=32`. The others use `batch_size=2048`.

<p align="center">
  <img src="figures/speed.svg" alt="Bar chart of seconds to fit 20,000 histograms. sinkhorn with 8 processes 1,422 s, batched sinkhorn on CPU 25.2 s, sinkhorn_torch on CPU 9.2 s, sinkhorn_torch in float32 on a laptop GPU 1.5 s." width="90%">
</p>

| Configuration | Fit time | Speedup |
|---|---:|---:|
| `sinkhorn`, 8 processes | 1,422 s | 1× |
| `sinkhorn(batched=True)` | 25.2 s | 57× |
| `sinkhorn(batched=True, method="sinkhorn")` | 22.9 s | 62× |
| `sinkhorn_torch`, CPU, float64 | 9.2 s | 155× |
| `sinkhorn_torch`, RTX 3050 laptop GPU, float64 | 10.5 s | 136× |
| `sinkhorn_torch`, RTX 3050 laptop GPU, float32 | 1.5 s | 939× |

Every configuration gave the same labels in 22 iterations. Timings on this machine vary by up to
about 1.7× between runs, so compare rows within one run.

### 5.2 Exact 1-D and tree Wasserstein

On 20,000 synthetic 20-bin histograms with $k = 8$, a serial `wasserstein1` fit took 0.36 s and 51
iterations.

For trees we use 100,000 points of 8 histograms on a random 40-node tree (8 × 39 embedded
coordinates) with $k = 16$ (`bench/new_geometries.py`). The table gives seconds per iteration.

| Geometry | With PyTorch | scipy/numpy only |
|---|---:|---:|
| `tree_wasserstein`, serial | 0.042 | 0.124 |
| `tree_wasserstein`, 16 threads | 0.040 | 0.054 |
| `euclidean` on the same coordinates, serial | 0.21 | 0.47 |

We find that an iteration of exact tree Wasserstein is cheaper than one of Euclidean k-means on the
same coordinates. Over whole fits, the PyTorch kernels were 1.4 to 2.9 times faster with the same
labels.

### 5.3 Point clouds

These measurements run on the CPU (`bench/new_geometries.py`). A GPU is the intended setting.

- **ε-scaling.** On 2,000 pairs of 10-point clouds in 8 dimensions (costs up to 700) with `reg=1`,
  ε-scaling brought the transport cost within 0.3% of its converged value after 20 iterations,
  against 29% without.
- **Barycenter steps.** On 4,000 members, 20 steps per call took 4.8 s and 5 took 1.2 s.
- **float32.** On 10 steps of 4 standard-normal values, the float32 distances were off from float64
  by 1e-6 (relative) at $(\alpha T)^2 =$ 1e2, 3e-4 at 1e6, and 2e-2 at 1e8.
- **Full fit.** In float32, 5,000 clouds of 10 points in 4 dimensions with $k = 8$ took 79 s (33
  iterations), much longer than Euclidean k-means on the same data.

### 5.4 Unbalanced transport

These measurements run on the CPU in float64 with `reg=0.1`, on step-like measures of 10 bins each
(`bench/new_geometries.py`). A GPU (`device="cuda"`) is the intended setting.

- **Distances.** From 1,024 points of 20 measures to 16 centers took 16 s.
- **Fits slow down as `reg_m` grows.** On 2,000 points of 10 measures with $k = 8$, a fit took 85 s
  at `reg_m=0.5` (72 iterations) and 210 s at `reg_m=4` (27 iterations).
- **`ot.unbalanced.uot_1d`.** On 45 pairs at `reg_m=0.5`, its error against the exact cost was still
  up to 3.0 after 100 iterations and 0.69 after 500, for a median exact cost of 1.4.

## 6 Limitations

- **Local optima.** Lloyd's algorithm converges to a local optimum that depends on the starting
  centers. Use `n_init` restarts.
- **Subsampling is an approximation.** With `mean_subsample`, centers are noisy. Under the default
  `center_tol` of the Sinkhorn preset such fits may never meet the stopping rule and run to
  `max_iter`. When subsampling, set a looser `center_tol` or a fixed `max_iter`.
- **Process start-up.** `backend="processes"` spawns its workers at the start of each `fit`,
  `predict`, and `transform`. For small problems this costs more than it saves, so serial or threads
  may be the better choice.
- **GPU support covers the PyTorch geometries only** (§3.8, §3.9, and §4). The other presets run on
  the CPU.
- **Convergence is measured on center movement,** not on the objective.
- **Barycenter-based Wasserstein k-means can fail** on some distributions. Zhuang, Chen & Yang
  (2022) analyze this and propose distance-based alternatives.
- **The consistency diagnostic is only a check.** It flags a rise in inertia and does not prove that
  a user-supplied pair is consistent.

## References

- B. Afsari. Riemannian Lp center of mass: existence, uniqueness, and convexity. *Proc. Amer. Math.
  Soc.* 139(2), 2011.
- V. Arsigny, P. Fillard, X. Pennec, N. Ayache. Geometric means in a novel vector space structure on
  symmetric positive-definite matrices. *SIAM J. Matrix Anal. Appl.* 29(1), 2007.
- J.-D. Benamou, G. Carlier, M. Cuturi, L. Nenna, G. Peyré. Iterative Bregman projections for
  regularized transportation problems. *SIAM J. Sci. Comput.* 37(2), 2015.
- L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard. Scaling algorithms for unbalanced optimal
  transport problems. *Math. Comp.* 87, 2018.
- M. Cuturi. Sinkhorn distances: lightspeed computation of optimal transport. *NeurIPS* 2013.
- M. Cuturi, A. Doucet. Fast computation of Wasserstein barycenters. *ICML* 2014.
- M. Cuturi et al. Optimal Transport Tools (OTT): a JAX toolbox for all things Wasserstein.
  arXiv:2201.12324, 2022.
- I. S. Dhillon, D. S. Modha. Concept decompositions for large sparse text data using clustering.
  *Machine Learning* 42(1–2), 2001.
- B. Draper, M. Kirby, J. Marks, T. Marrinan, C. Peterson. A flag representation for finite
  collections of subspaces of mixed dimensions. *Linear Algebra Appl.* 451, 2014.
- C. Elkan. Using the triangle inequality to accelerate k-means. *ICML* 2003.
- S. N. Evans, F. A. Matsen. The phylogenetic Kantorovich–Rubinstein metric for environmental
  sequence samples. *J. R. Stat. Soc. B* 74(3), 2012.
- R. Flamary et al. POT: Python Optimal Transport. *JMLR* 22(78), 2021.
- H. Karcher. Riemannian center of mass and mollifier smoothing. *Comm. Pure Appl. Math.* 30(5),
  1977.
- T. Le, M. Yamada, K. Fukumizu, M. Cuturi. Tree-sliced variants of Wasserstein distances. *NeurIPS*
  2019.
- F. Leisch. A toolbox for K-centroids cluster analysis. *Comput. Stat. Data Anal.* 51(2), 2006.
- X. Pennec, P. Fillard, N. Ayache. A Riemannian framework for tensor computing. *IJCV* 66(1), 2006.
- Y. Zhuang, X. Chen, Y. Yang. Wasserstein K-means for clustering probability distributions.
  *NeurIPS* 2022.

## Appendix: parameters and fitted attributes

| Parameter | What it controls |
|---|---|
| `init`, `n_init` | Starting centers, as `"k-means++"` ($D^2$ sampling with your `distance`), `"random"` rows, an array, or a callable `init(X, k, rng)`. `n_init` restarts keep the lowest inertia. |
| `max_iter`, `center_tol`, `center_patience` | Stop after `center_patience` consecutive iterations whose largest center movement is below `center_tol`, or at `max_iter`. |
| `center_shift` | How center movement is measured, as `center_shift(new, old) -> (k,)`. Defaults to `distance(new_j, old_j)` per cluster. |
| `reseed_empty`, `reseed_max_attempts`, `reseed_min_separation` | Restart an empty cluster at a badly fitted, distinct point, at most `reseed_max_attempts` times. `reseed_min_separation` is a half-L1 distance in the units of `X` (default `1e-3`), or `"auto"` to scale it with the data (§2.3). |
| `mean_subsample` | Compute each update from at most this many randomly chosen members. |
| `n_jobs`, `backend`, `batch_size` | Workers, then `"processes"`, `"threads"`, or `"serial"`, then points per assignment task. Labels and centers do not depend on these. |
| `reuse` | Skip solves whose result is already known (§2.4). Default `True`. |
| `bounds` | `"sqrt-metric"` prunes the assignment with triangle-inequality bounds (§2.4). |
| `validate` | A check run on `X` by `fit`, `predict`, and `transform`. |
| `inertia_rtol` | Tolerance of the inertia-rise diagnostic (§2.2). `None` turns it off. |
| `random_state` | An int, a `numpy.random.Generator`, or `None`. |

| Fitted attribute | Meaning |
|---|---|
| `labels_`, `cluster_centers_`, `inertia_` | The clustering and its total loss. |
| `n_iter_`, `converged_` | Iterations run. `converged_` is `False` when `max_iter` stopped the fit. |
| `inertia_history_`, `center_shift_history_` | One value per iteration, with center movement from the second iteration on. |
| `n_reseeds_`, `n_retired_clusters_`, `cluster_sizes_`, `empty_clusters_` | What happened to empty clusters. |
| `n_solves_`, `n_distance_solves_`, `n_mean_solves_`, `n_unconverged_` | Solves actually made, so `reuse` and `bounds` lower them. |
| `fit_time_seconds_`, `init_time_seconds_` | Wall time. |

`predict` returns nearest-center labels, and `transform` returns the full loss matrix.
