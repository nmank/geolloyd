# Benchmarks

These scripts produce most of the timings in the [writeup](../docs/writeup.md#5-experiments). They are not
part of the installed package. From a clone of the repository:

```bash
pip install -e ".[ot,bench]"        # add torch for new_geometries.py and --torch

python bench/run_bench.py --smoke   # every code path at toy sizes, in under a minute
python bench/run_bench.py           # the full sweeps (slow)
python bench/plot_bench.py          # figures from the CSVs
python bench/speedups.py --smoke    # reuse/bounds at toy sizes; drop --smoke for the full matrix
```

## Scripts

| Script | What it measures |
|---|---|
| `run_bench.py` | Four experiments, below. Select some with `--only`. |
| `speedups.py` | `reuse` and `bounds` against brute force (`reuse=False`), from the same k-means++ start, across several distance/mean pairs and datasets. Records distance and mean solves, wall time, iterations, and whether the labels match brute force exactly. |
| `sinkhorn_batched.py` | The batched Sinkhorn distance against the per-row reference, for single `distance` calls and for full fits from the same initial centers. Reports how far each fit is from the reference (labels, centers, iterations, inertia) and splits the fit time into distance, barycenter and center shift. `--data` takes your own `(n, 42)` histograms. `--torch` adds `sinkhorn_torch`. |
| `new_geometries.py` | `tree_wasserstein`, the PyTorch CPU kernels, `point_cloud_sinkhorn` and `unbalanced_sinkhorn`, on the CPU. |
| `data.py` | (module) Synthetic data in seconds: Gaussian-bump histograms on 1-D and 2-D grids, Wishart-perturbed SPD clusters, perturbed subspaces and Gaussian blobs. |

The experiments in `run_bench.py`:

- `engine_vs_naive`: for every built-in geometry, the engine against [`naive.py`](naive.py), a serial
  Lloyd loop with the same callables, initial centers and stopping rule. This compares the engine,
  not any geometry's maths.
- `knobs`: `n_jobs`, `batch_size` and `mean_subsample` for the expensive means (Sinkhorn and
  SPD-AIRM), with the ARI of each fit against the full-update fit.
- `scaling`: wall-clock against `n_samples`, `n_clusters` and point size.
- `external`: reference points on matched geometries only. These are scikit-learn `KMeans` on
  Euclidean (a correctness check), pyRiemann `Kmeans(metric="riemann")` on SPD-AIRM, and a naive POT
  loop and an OTT-JAX Lloyd loop on CPU for Sinkhorn. OTT-JAX on GPU is not tested.

## Methodology

This describes `run_bench.py`:

- BLAS threads are pinned to 1, so all parallelism comes from `n_jobs`, and seeds are fixed.
- Initialisation is timed separately from the iterations, and the iteration count is recorded.
- Each run writes CSVs to `bench/results/`, plus a `<tag>_meta.json` with the machine, the thread
  settings and the library versions.
- `plot_bench.py` renders `docs/figures/<tag>_*.png` from those CSVs only, as medians with the
  interquartile range over repeats.
