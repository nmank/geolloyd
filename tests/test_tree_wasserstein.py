"""Tree-W1 geometry: the closed form against POT's exact solver, the path-tree case against
wasserstein1, the median's consistency, the projection, the argument checks, and a fit.

Only the POT cross-check needs POT.
"""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from geolloyd import GeoLloyd, geometries
from geolloyd.geometries import TreeEmbedding, tree_wasserstein


def _random_tree(rng, n_nodes=15):
    parents = np.array([-1] + [int(rng.integers(0, i)) for i in range(1, n_nodes)])
    perm = rng.permutation(n_nodes)                      # nodes in arbitrary order
    inv = np.argsort(perm)
    parents = np.where(parents[perm] < 0, -1, inv[np.maximum(parents[perm], 0)])
    return parents, rng.uniform(0.1, 2.0, size=n_nodes)


def _histograms(rng, n, bins):
    H = rng.random((n, bins)) ** 3
    H[rng.random((n, bins)) < 0.3] = 0.0
    H[:, 0] += 0.01
    return H / H.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("seed", range(5))
def test_matches_exact_ot(seed):
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(seed)
    parents, w = _random_tree(rng)
    emb = TreeEmbedding(parents, w)
    H = _histograms(rng, 12, emb.n_bins)
    D = geometries.tree_wasserstein(emb)["distance"](emb(H), emb(H))
    C = emb.cost_matrix()
    ref = np.array([[ot.emd2(a, b, C) for b in H] for a in H])
    np.testing.assert_allclose(D, ref, atol=1e-9)
    assert np.allclose(np.diag(D), 0.0)


def test_bins_on_internal_nodes():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(7)
    parents, w = _random_tree(rng, 10)
    emb = TreeEmbedding(parents, w, bins=np.arange(10))       # every node carries mass
    H = _histograms(rng, 8, 10)
    D = geometries.tree_wasserstein(emb)["distance"](emb(H), emb(H))
    ref = np.array([[ot.emd2(a, b, emb.cost_matrix()) for b in H] for a in H])
    np.testing.assert_allclose(D, ref, atol=1e-9)


def test_path_tree_is_wasserstein1():
    rng = np.random.default_rng(1)
    n = 9
    z = np.cumsum(rng.uniform(0.2, 1.5, size=n))
    # path rooted at the last bin: node j's parent is j + 1, edge weight z[j+1] − z[j]
    parents = np.append(np.arange(1, n), -1)
    w = np.append(np.diff(z), 0.0)
    emb = TreeEmbedding(parents, w, bins=np.arange(n))
    H = _histograms(rng, 20, n)
    D = geometries.tree_wasserstein(emb)["distance"](emb(H), emb(H[:5]))
    ref = geometries.wasserstein1(n, spacing=z, normalize=False)["distance"](H, H[:5])
    np.testing.assert_allclose(D, ref, atol=1e-12)


def test_product_sums_slices():
    rng = np.random.default_rng(2)
    parents, w = _random_tree(rng)
    emb = TreeEmbedding(parents, w)
    H = _histograms(rng, 30, emb.n_bins).reshape(10, 3, emb.n_bins)
    dist = geometries.tree_wasserstein(emb)["distance"]
    D = dist(emb(H), emb(H[:4]))
    per = sum(dist(emb(H[:, s]), emb(H[:4, s])) for s in range(3))
    np.testing.assert_allclose(D, per, atol=1e-12)


def test_median_is_consistent():
    rng = np.random.default_rng(3)
    parents, w = _random_tree(rng)
    emb = TreeEmbedding(parents, w)
    geo = geometries.tree_wasserstein(emb)
    Y = emb(_histograms(rng, 41, emb.n_bins))
    weights = rng.random(41)
    for wt in (None, weights):
        m = geo["mean"](Y, weights=wt)
        obj = lambda c: float((np.ones(41) if wt is None else wt) @ geo["distance"](Y, c[None])[:, 0])
        base = obj(m)
        for _ in range(50):
            assert obj(m + rng.normal(scale=1e-3, size=m.shape)) >= base - 1e-12


def test_project():
    rng = np.random.default_rng(4)
    parents, w = _random_tree(rng)
    emb = TreeEmbedding(parents, w)
    H = _histograms(rng, 3, emb.n_bins)
    P = emb.project(emb(H))
    np.testing.assert_allclose(emb(P), emb(H), atol=1e-7)     # a histogram projects to itself
    m = geometries.tree_wasserstein(emb)["mean"](emb(_histograms(rng, 25, emb.n_bins)))
    b = emb.project(m)
    assert b.shape == (emb.n_bins,) and (b >= 0).all() and np.isclose(b.sum(), 1.0)


def test_argument_checks():
    with pytest.raises(ValueError, match="exactly one root"):
        TreeEmbedding([-1, -1, 0], [0, 1, 1])
    with pytest.raises(ValueError, match="cycle"):
        TreeEmbedding([-1, 2, 1], [0, 1, 1])
    with pytest.raises(ValueError, match="positive"):
        TreeEmbedding([-1, 0, 0], [0, 1, 0])
    emb = TreeEmbedding([-1, 0, 0], [0, 1, 1])
    with pytest.raises(ValueError, match="bins"):
        emb(np.ones((2, 3)))
    with pytest.raises(TypeError):
        tree_wasserstein("not a tree")
    with pytest.raises(ValueError, match="Embed them first"):
        GeoLloyd(2, **tree_wasserstein(emb)).fit(np.ones((5, 3)))


def test_fit_recovers_groups():
    rng = np.random.default_rng(5)
    # two subtrees; groups put their mass on different subtrees, noise moves it within one
    parents = [-1, 0, 0, 1, 1, 1, 2, 2, 2]
    emb = TreeEmbedding(parents, [0, 1, 1, .1, .1, .1, .1, .1, .1])
    y = np.repeat([0, 1], 60)
    H = rng.dirichlet(np.ones(3), size=120) * 0.9
    H = np.where(y[:, None] == 0, np.c_[H, np.full((120, 3), 0.1 / 3)], np.c_[np.full((120, 3), 0.1 / 3), H])
    model = GeoLloyd(2, **tree_wasserstein(emb), random_state=0, max_iter=100).fit(emb(H))
    assert adjusted_rand_score(y, model.labels_) == 1.0
    assert model.converged_
