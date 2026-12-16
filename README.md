<h1 align="center">
  <img src="docs/figures/logo.svg" alt="geolloyd" height="90">
</h1>

<p align="center"><b>k-means for any geometry that has a distance and a mean.</b></p>

<p align="center">
  <a href="https://pypi.org/project/geolloyd/"><img alt="PyPI" src="https://img.shields.io/pypi/v/geolloyd"></a>
  <a href="https://pypi.org/project/geolloyd/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/geolloyd"></a>
  <a href="https://github.com/nmank/geolloyd/actions/workflows/test.yml"><img alt="tests" src="https://github.com/nmank/geolloyd/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/nmank/geolloyd/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p align="center">
  <img src="docs/figures/hero.svg" alt="One Lloyd loop over four geometries: vectors, histograms under optimal transport, covariance matrices and subspaces, plus spherical k-means converging on the sphere" width="100%">
</p>

`geolloyd` is Lloyd's k-means as a scikit-learn-compatible estimator, with the geometry left to
you. Pick a built-in one, or pass your own `distance` and `mean`. It is built for geometries
where those are expensive, such as optimal transport between histograms.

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
from sklearn.datasets import make_blobs
from geolloyd import GeoLloyd, geometries

X, _ = make_blobs(n_samples=300, centers=3, random_state=0)
model = GeoLloyd(3, **geometries.euclidean(), random_state=0).fit(X)
print(model.labels_[:10], model.inertia_)
```

To change the geometry, change the preset. Here are histograms on a 6 × 7 grid under optimal
transport (needs `geolloyd[ot]`):

```python
import numpy as np
from geolloyd.geometries.cost import grid_cost_matrix

rng = np.random.default_rng(0)
alphas = 0.1 + 20 * rng.random((3, 42)) ** 3
H = np.vstack([rng.dirichlet(a, size=40) for a in alphas])  # 120 histograms, 42 bins each
C = grid_cost_matrix((6, 7))                                # cost of moving mass between bins
model = GeoLloyd(3, **geometries.sinkhorn(cost=C, reg=0.1), random_state=0).fit(H)
```

The notebook [`examples/getting_started.ipynb`](examples/getting_started.ipynb) has plots for
each kind of data and shows what each parameter does.

## Which geometry?

<p align="center">
  <img src="docs/figures/which_geometry.svg" alt="Nine kinds of data and their presets: vectors, unit vectors, subspaces, covariances, histograms on any bins, on a line or on a tree, measures of unequal mass, and point clouds. The table below lists the same presets." width="100%">
</p>

| Preset | Compares by | Center | Needs |
|---|---|---|---|
| [`euclidean()`](docs/writeup.md#31-euclidean-vectors) | squared distance | mean | |
| [`sphere_chordal()`](docs/writeup.md#37-unit-vectors-on-the-sphere) | cosine similarity | normalized mean | |
| [`sphere_geodesic()`](docs/writeup.md#37-unit-vectors-on-the-sphere) | great-circle distance | Karcher mean | |
| [`subspace_chordal()`](docs/writeup.md#36-subspaces) | chordal distance | flag mean | |
| [`spd_affine_invariant()`](docs/writeup.md#35-spd-matrices) | affine-invariant distance | Karcher mean | |
| [`spd_log_euclidean()`](docs/writeup.md#35-spd-matrices) | log-Euclidean distance | log-Euclidean mean | |
| [`sinkhorn(cost)`](docs/writeup.md#32-histograms-under-entropic-optimal-transport) | entropic optimal transport | barycenter | `[ot]` |
| [`sinkhorn_torch(cost)`](docs/writeup.md#4-pytorch) | the same, with GPU and gradients | barycenter | `[torch]` |
| [`wasserstein1(n_bins)`](docs/writeup.md#33-histograms-on-a-line) | exact 1-Wasserstein, 1-D bins | median of CDFs | |
| [`tree_wasserstein(emb)`](docs/writeup.md#34-histograms-on-a-tree) | exact 1-Wasserstein on a tree | median | |
| [`unbalanced_sinkhorn(cost)`](docs/writeup.md#38-measures-of-unequal-mass) | unbalanced optimal transport | barycenter | `[torch]` |
| [`point_cloud_sinkhorn()`](docs/writeup.md#39-point-clouds) | entropic optimal transport | free-support barycenter | `[torch]` |

## Your own geometry

Pass two functions. `distance` scores a batch of points against all centers, and `mean` returns the
center of one cluster. If your distance takes one point and one center, `pairwise` adapts it. For
example, k-medians:

```python
import numpy as np
from geolloyd import GeoLloyd, pairwise

def manhattan(x, c):
    return np.abs(x - c).sum()

def median(X, weights=None, init=None):
    return np.median(X, axis=0)

model = GeoLloyd(3, pairwise(manhattan), median, random_state=0).fit(X)
```

### Consistent pairs

`distance` must return the loss that `mean` minimizes. The arithmetic mean goes with the *squared*
Euclidean distance, and the median goes with the Manhattan distance. With a mismatched pair the fit
may not improve from one iteration to the next, and `GeoLloyd` warns if the total loss rises.
[More in the writeup](docs/writeup.md#22-consistent-pairs).

## Going faster

<p align="center">
  <img src="docs/figures/speed.svg" alt="Bar chart of seconds to fit 20,000 histograms: sinkhorn with 8 processes 1,422 s, batched sinkhorn on CPU 25.2 s, sinkhorn_torch on CPU 9.2 s, sinkhorn_torch in float32 on a laptop GPU 1.5 s." width="90%">
</p>

- **Histograms:** use `sinkhorn(cost=C, batched=True)` or `sinkhorn_torch(C)`, with
  `backend="serial"` and `batch_size=2048`. All four fits above gave the same labels.
- **Your own slow distance or mean:** set `n_jobs=4`. In a script, put the code under
  `if __name__ == "__main__":`, because worker processes re-import it.
- **Small problems:** stay serial (the default), since starting processes costs more than it saves.

## Parameters to know

| Parameter | What it does |
|---|---|
| `n_init` | Restarts from new centers and keeps the best fit. k-means finds local optima, so this helps. |
| `max_iter`, `center_tol` | When to stop. Check `model.converged_` after fitting. |
| `n_jobs`, `backend` | Number of workers, and `"processes"`, `"threads"` or `"serial"`. |
| `batch_size` | Points per assignment task. Raise it for batched and GPU geometries. |
| `mean_subsample` | Updates each center from a random sample of its members. Faster, but noisier. |
| `random_state` | Seed. |

The [appendix](docs/writeup.md#appendix-parameters-and-fitted-attributes) lists every parameter and
fitted attribute.

## Learn more

- [Writeup](docs/writeup.md): the method, each geometry in detail, experiments,
  [related software](docs/writeup.md#related-software), [limitations](docs/writeup.md#6-limitations)
  and references.
- [Notebook](examples/getting_started.ipynb): a tour with plots.
- [Benchmarks](bench/README.md): how to rerun the timings.

## Contributing

New geometries are welcome. [`CONTRIBUTING.md`](CONTRIBUTING.md) says what one needs.

## Acknowledgements

Parts of geolloyd were written with AI coding assistants: GitHub Copilot's coding agent
and Claude (Anthropic) through Claude Code. Their commits carry their names or a
co-author line. They are acknowledged here rather than listed as authors in
`CITATION.cff`, since authors take responsibility for the work.

## Citing

If you use geolloyd, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub's "Cite
this repository" button).

## Status

Version 0.x, under active development: the API may change between minor versions.

MIT licensed.
