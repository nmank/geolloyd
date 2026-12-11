"""Spherical k-means with geolloyd -> spherical CVT, rendered in orthographic projection as SVG polygons."""
import math
import numpy as np
from scipy.spatial import SphericalVoronoi
from shapely.geometry import Polygon, Point
from geolloyd import GeoLloyd, geometries

# Spherical k-means: loss 2(1 - <x, c>) = |x - c|^2 and the normalised mean.
SPHERE = geometries.sphere_chordal()


def spherical_cvt(k, seed=0, n=60000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    m = GeoLloyd(k, **SPHERE, max_iter=500, random_state=seed).fit(X)
    return m.cluster_centers_, m


def color_cells(sv, ncol):
    k = len(sv.points)
    nbr = [set() for _ in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            if len(set(sv.regions[i]) & set(sv.regions[j])) >= 2:
                nbr[i].add(j); nbr[j].add(i)
    order = sorted(range(k), key=lambda i: -len(nbr[i]))
    col = {}

    def bt(t):
        if t == k:
            return True
        i = order[t]
        for c in range(ncol):
            if all(col.get(j) != c for j in nbr[i]):
                col[i] = c
                if bt(t + 1):
                    return True
                del col[i]
        return False
    return col if bt(0) else None


def rotation(yaw, pitch, roll=0.0):
    a, b, c = map(math.radians, (yaw, pitch, roll))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return Ry @ Rx @ Rz


def slerp(p, q, n):
    w = math.acos(max(-1, min(1, float(p @ q))))
    if w < 1e-9:
        return [p]
    return [(math.sin((1 - t) * w) * p + math.sin(t * w) * q) / math.sin(w) for t in np.linspace(0, 1, n, endpoint=False)]


def cells3(C, n=60):
    """Spherical Voronoi cells of 3 generators: each is bounded by two half great circles from v+ to v-."""
    v = np.cross(C[1] - C[0], C[2] - C[0]); v /= np.linalg.norm(v)
    if v @ C.sum(0) < 0:
        v = -v                                     # v+: the vertex on the generators' side
    loops = []
    def half(i, j, k):
        nrm = C[i] - C[j]; nrm /= np.linalg.norm(nrm)
        m = np.cross(nrm, v); m /= np.linalg.norm(m)
        if m @ C[i] < m @ C[k]:
            m = -m
        return slerp(v, m, n) + slerp(m, -v, n)    # v+ -> m -> v-
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        a = half(i, j, k)
        b = half(i, k, j)
        loops.append(np.array(a + [-v] + b[::-1][:-1] + [v]))
    return loops


class _SV3:
    def __init__(self, C):
        self.points = C
        self.regions = [[0, 1], [0, 1], [0, 1]]   # every pair of cells is adjacent


def projected_cells(C, R, inset=0.0):
    """Visible part of each cell as a shapely polygon in the unit disc (view direction +z)."""
    if len(C) == 3:
        sv, loops = _SV3(C), cells3(C)
    else:
        sv = SphericalVoronoi(C, radius=1.0)
        sv.sort_vertices_of_regions()
        loops = []
        for reg in sv.regions:
            V = sv.vertices[reg]
            pts = []
            for a, b in zip(V, np.roll(V, -1, axis=0)):
                pts += slerp(a, b, 40)
            loops.append(pts)
    disc = Point(0, 0).buffer(1.0, quad_segs=128)
    polys = []
    for ci, pts in enumerate(loops):
        pts = [np.asarray(p) for p in pts]
        if inset > 0:                             # shrink the cell on the sphere: move each boundary
            g = C[ci]                             # point toward the generator by `inset` radians
            moved = []
            for p in pts:
                w = math.acos(max(-1, min(1, float(p @ g))))
                t = min(inset / w, 0.9)
                moved.append((math.sin((1 - t) * w) * p + math.sin(t * w) * g) / math.sin(w))
            pts = moved
        P = np.array(pts) @ R.T
        Q = []                                    # Sutherland-Hodgman clip against z >= 0
        for a, b in zip(P, np.roll(P, -1, axis=0)):
            ina, inb = a[2] >= 0, b[2] >= 0
            if ina:
                Q.append((a, False))
            if ina != inb:
                t = a[2] / (a[2] - b[2])
                Q.append(((a + t * (b - a)), True))
        if len(Q) < 3:
            polys.append(None)
            continue
        xy = []
        for (a, ea), (b, eb) in zip(Q, Q[1:] + Q[:1]):
            xy.append(a[:2] / (np.linalg.norm(a[:2]) if ea else 1.0))
            if ea and eb:                         # exit -> entry: follow the limb
                p, q = a[:2] / np.linalg.norm(a[:2]), b[:2] / np.linalg.norm(b[:2])
                for t in np.linspace(0, 1, 48)[1:-1]:
                    v = (1 - t) * p + t * q
                    xy.append(v / np.linalg.norm(v))
        poly = Polygon(xy).buffer(0).intersection(disc)
        polys.append(poly if poly.area > 1e-4 else None)
    return sv, polys


COLS4 = ["#0072B2", "#E69F00", "#009E73", "#56B4E9"]


def sphere_mark(cx, cy, R, gap, k=10, seed=1, view=(20, -25, 0), shade=True, uid="s", min_area=0.012,
                C=None, col=None, dot_scale=1.0):
    """SVG for the sphere mark centred at (cx, cy) with radius R (pixels)."""
    if C is None:
        C, col = logo_centers()
    Rm = rotation(*view)
    sv, polys = projected_cells(C, Rm, inset=gap / (2 * R))
    if col is None:
        col = color_cells(sv, 3) or color_cells(sv, 4)
    s = []
    if shade:
        s.append(f'<defs><radialGradient id="{uid}h" cx="0.36" cy="0.32" r="0.78">'
                 f'<stop offset="0" stop-color="#fff" stop-opacity="0.50"/>'
                 f'<stop offset="0.22" stop-color="#fff" stop-opacity="0.18"/>'
                 f'<stop offset="0.48" stop-color="#fff" stop-opacity="0"/>'
                 f'<stop offset="0.62" stop-color="#000" stop-opacity="0.04"/>'
                 f'<stop offset="1" stop-color="#000" stop-opacity="0.45"/></radialGradient>'
                 f'<clipPath id="{uid}c">')
    cells = []
    for i, p in enumerate(polys):
        if p is None or p.area < min_area:
            continue
        for gg in getattr(p, "geoms", [p]):
            if gg.is_empty or gg.area < min_area / 3:
                continue
            pts = " ".join(f"{cx + R * x:.2f},{cy - R * y:.2f}" for x, y in list(gg.exterior.coords)[:-1])
            cells.append((pts, COLS4[col[i]]))
    if shade:
        s += [f'<polygon points="{p}"/>' for p, _ in cells] + ["</clipPath></defs>"]
    s += [f'<polygon points="{p}" fill="{c}"/>' for p, c in cells]
    if shade:
        s.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#{uid}h)" clip-path="url(#{uid}c)"/>')
    rd = R * 0.075 * dot_scale
    for c in C @ Rm.T:
        if c[2] > 0.12:
            ang = math.degrees(math.atan2(-c[1], c[0]))
            s.append(f'<ellipse cx="{cx + R * c[0]:.2f}" cy="{cy - R * c[1]:.2f}" rx="{rd * c[2]:.2f}" ry="{rd:.2f}" '
                     f'transform="rotate({ang:.1f} {cx + R * c[0]:.2f} {cy - R * c[1]:.2f})" fill="#fff"/>')
    return "\n".join(s)


def clustered_data(k=10, seed=1, per=2500, kappa=40.0):
    """k von Mises-Fisher clusters on S^2 around well-spread directions (the uniform CVT centers)."""
    from scipy.stats import vonmises_fisher
    mus, _ = spherical_cvt(k, seed)
    rng = np.random.default_rng(11)
    X = np.concatenate([vonmises_fisher(mu, kappa).rvs(per, random_state=rng) for mu in mus])
    y = np.repeat(np.arange(k), per)
    return X, y, mus


def lloyd_trace(k=10, seed=1, init_seed=104, n=60000, data=None):
    """Spherical k-means from k random sample points: centers after each Lloyd step until geolloyd's
    own stopping rule fires. The whole trace is rotated so its last frame matches spherical_cvt(k, seed)."""
    import warnings
    from scipy.optimize import linear_sum_assignment
    if data is None:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 3))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    else:
        X = data
    C = X[np.random.default_rng(init_seed).choice(len(X), k, replace=False)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n_it = GeoLloyd(k, **SPHERE, init=C, max_iter=500).fit(X).n_iter_
        trace = [C]
        for _ in range(n_it):
            C = GeoLloyd(k, **SPHERE, init=C, max_iter=1).fit(X).cluster_centers_
            trace.append(C)
    ref, _ = spherical_cvt(k, seed)
    A = trace[-1]
    from scipy.spatial.transform import Rotation
    best = (np.inf, None)
    for Q0 in Rotation.random(300, random_state=0).as_matrix():
        Q = Q0
        for _ in range(30):                                   # ICP: match, then best rotation
            r, c = linear_sum_assignment(-((A @ Q) @ ref.T))
            U, _, Vt = np.linalg.svd(A[r].T @ ref[c])
            Q = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        err = np.linalg.norm(A[r] @ Q - ref[c], axis=1).max()
        if err < best[0]:
            best = (err, Q)
    Q = best[1]
    r, c = linear_sum_assignment(-((A @ Q) @ ref.T))
    p = np.empty(k, dtype=int)
    p[c] = r                                                  # trace index for each logo index
    trace = [T[p] @ Q for T in trace]
    lloyd_trace.err = best[0]
    return trace, n_it, Q


def sample_points(m=800, seed=1, n=60000, pick_seed=7):
    """A subset of the very points the logo's run was fitted on."""
    X = clustered_data3()[0]
    return X[np.random.default_rng(pick_seed).choice(len(X), m, replace=False)]


def sphere_points(cx, cy, R, X, C, col, Q_view=None, view=(200, -15, 20), gray=False, uid="p", rot=None):
    """Points on the sphere coloured by their nearest mean, plus the means as rings.

    X, C must already be in the same frame as the trace (rot: optional extra rotation applied to X)."""
    Rm = rotation(*view)
    lab = np.argmax(X @ C.T, axis=1)
    P = X @ Rm.T
    s = [f'<defs><radialGradient id="{uid}h" cx="0.36" cy="0.32" r="0.78">'
         f'<stop offset="0" stop-color="#fff" stop-opacity="0.55"/><stop offset="0.48" stop-color="#fff" stop-opacity="0"/>'
         f'<stop offset="0.62" stop-color="#000" stop-opacity="0.03"/><stop offset="1" stop-color="#000" stop-opacity="0.30"/>'
         f'</radialGradient></defs>',
         f'<circle class="sph" cx="{cx}" cy="{cy}" r="{R}"/>']
    order = np.argsort(P[:, 2])
    for i in order:
        x, y, z = P[i]
        if z <= 0.02:
            continue
        r = R * 0.034 * (0.45 + 0.55 * z)
        fill = 'class="pt"' if gray else f'fill="{COLS4[col[lab[i]]]}"'
        s.append(f'<circle cx="{cx + R * x:.1f}" cy="{cy - R * y:.1f}" r="{r:.2f}" {fill} fill-opacity="{0.55 + 0.4 * z:.2f}"/>')
    s.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#{uid}h)"/>')
    rd = R * 0.12
    for k, c in enumerate(C @ Rm.T):
        if c[2] > 0.12:
            ang = math.degrees(math.atan2(-c[1], c[0]))
            s.append(f'<ellipse cx="{cx + R * c[0]:.2f}" cy="{cy - R * c[1]:.2f}" rx="{rd * c[2]:.2f}" ry="{rd:.2f}" '
                     f'transform="rotate({ang:.1f} {cx + R * c[0]:.2f} {cy - R * c[1]:.2f})" fill="#fff" '
                     f'stroke="{COLS4[col[k]]}" stroke-width="{R * 0.055:.2f}"/>')
    return "\n".join(s)


_LOGO = {}


def logo_trace():
    """The run the logo comes from: spherical k-means (k=3) on 3 von Mises-Fisher clusters, started
    from 3 random data points that all fall in one cluster, fitted with geolloyd."""
    if "t" not in _LOGO:
        X, mus = clustered_data3()
        tr, n = trace3(302, X)
        _LOGO["t"] = (tr, n, np.eye(3))
        _LOGO["mus"] = mus
    return _LOGO["t"]


def logo_centers():
    tr, n, Q = logo_trace()
    lab = np.argmax(tr[-1] @ _LOGO["mus"].T, axis=1)          # blue, orange, green by cluster found
    return tr[-1], {i: int(lab[i]) for i in range(3)}



def clustered_data3(per=4000, kappa=30.0, spread=0.68, front=(0.08, 0.12, 1.0), seed=5):
    """3 von Mises-Fisher clusters around a front-facing direction, so their meeting point faces the viewer."""
    from scipy.stats import vonmises_fisher
    f = np.array(front, float); f /= np.linalg.norm(f)
    u = np.cross(f, [0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([1.0, 0, 0])
    u = np.cross([0, 1.0, 0], f); u /= np.linalg.norm(u)
    w = np.cross(f, u)
    mus = []
    for t in np.radians([100, 220, 335]):
        m = f + spread * (np.cos(t) * u + np.sin(t) * w)
        mus.append(m / np.linalg.norm(m))
    mus = np.array(mus)
    rng = np.random.default_rng(seed)
    X = np.concatenate([vonmises_fisher(mu, kappa).rvs(per, random_state=rng) for mu in mus])
    return X, mus


def trace3(init_seed, data):
    import warnings
    X = data
    C = X[np.random.default_rng(init_seed).choice(len(X), 3, replace=False)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n_it = GeoLloyd(3, **SPHERE, init=C, max_iter=500).fit(X).n_iter_
        trace = [C]
        for _ in range(n_it):
            C = GeoLloyd(3, **SPHERE, init=C, max_iter=1).fit(X).cluster_centers_
            trace.append(C)
    return trace, n_it
