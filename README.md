# geolloyd

A scikit-learn-compatible Lloyd (k-means) engine for expensive, user-supplied distances and
means: Wasserstein barycenters, Karcher means, flag means, or anything else with a distance
and a mean. It parallelises assignment and per-cluster updates, and can subsample members
for the update.

**Status:** work in progress, not yet released. The API may change.

```bash
pip install -e ".[ot]"   # the [ot] extra adds the Sinkhorn geometry (POT)
```
