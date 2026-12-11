"""geolloyd hero figure: one Lloyd loop, four geometries, from real fits.

Usage: python make_hero.py OUT_DIR. Writes hero.svg (light/dark aware).
"""
import sys
import numpy as np
from sklearn.datasets import make_blobs
from geolloyd import GeoLloyd, geometries
from geolloyd.geometries.cost import grid_cost_matrix
from textpath import text, width

OUT = sys.argv[1]
COLS = ["#0072B2", "#E69F00", "#009E73"]
W, H = 1600, 840
rng = np.random.default_rng(3)
f2 = lambda v: f"{v:.1f}"


def order(labels, key):
    """Relabel clusters so colours follow `key` (one value per cluster), ascending."""
    perm = np.argsort(np.argsort(key))
    return perm[labels], np.argsort(key)


# ---------------- fits ----------------
# 1. vectors
X, _ = make_blobs(n_samples=90, centers=[[-2, -1.2], [2.2, -0.6], [0.1, 2.2]], cluster_std=0.75,
                  random_state=4)
m1 = GeoLloyd(3, **geometries.euclidean(), random_state=0).fit(X)
lab1, o1 = order(m1.labels_, m1.cluster_centers_[:, 0])
C1 = m1.cluster_centers_[o1]

# 2. histograms on a 6 x 7 grid (think cloud-top pressure x optical depth)
gi, gj = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
modes = [(1.0, 5.0), (4.2, 1.2), (3.0, 4.2)]
H2 = []
for k, (a, b) in enumerate(modes):
    for _ in range(30):
        ca, cb = a + rng.normal(0, 0.45), b + rng.normal(0, 0.5)
        h = np.exp(-((gi - ca) ** 2 / (2 * rng.uniform(0.9, 1.8)) + (gj - cb) ** 2 / (2 * rng.uniform(1.0, 2.2))))
        h = h + rng.gamma(0.4, 0.06, h.shape)
        H2.append((h / h.sum()).ravel())
H2 = np.array(H2)
H2 = (H2 + 1e-6) / (H2 + 1e-6).sum(1, keepdims=True)
m2 = GeoLloyd(3, **geometries.sinkhorn(cost=grid_cost_matrix((6, 7)), reg=0.02), random_state=0).fit(H2)
bary_col = (m2.cluster_centers_.reshape(3, 6, 7) * gj).sum((1, 2))
lab2, o2 = order(m2.labels_, [-(m2.cluster_centers_.reshape(3, 6, 7) * gi).sum((1, 2))[k] * 0 + k for k in range(3)])
# colour by centroid position: left-to-right on the grid
ctr_j = (m2.cluster_centers_.reshape(3, 6, 7) * gi).sum((1, 2))
lab2, o2 = order(m2.labels_, ctr_j)
C2 = m2.cluster_centers_[o2].reshape(3, 6, 7)


# 3. SPD 2x2 matrices
def rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


bases = [(0.2, 2.6, 0.7), (1.3, 2.0, 0.85), (2.3, 2.4, 0.55)]  # angle, sd1, sd2
S3 = []
for t, a, b in bases:
    for _ in range(14):
        R = rot(t + rng.normal(0, 0.18))
        D = np.diag([(a * np.exp(rng.normal(0, 0.15))) ** 2, (b * np.exp(rng.normal(0, 0.15))) ** 2])
        S3.append(R @ D @ R.T)
S3 = np.array(S3)
m3 = GeoLloyd(3, **geometries.spd_affine_invariant(), random_state=0).fit(S3)
ang3 = [np.arctan2(*np.linalg.eigh(c)[1][::-1, -1]) % np.pi for c in m3.cluster_centers_]
lab3, o3 = order(m3.labels_, ang3)
C3 = m3.cluster_centers_[o3]

# 4. 1-D subspaces of R^2 (lines through the origin)
dirs = [0.35, 1.45, 2.45]
th = np.concatenate([d + rng.normal(0, 0.13, 16) for d in dirs])
U4 = np.stack([np.cos(th), np.sin(th)], 1)[:, :, None]
m4 = GeoLloyd(3, **geometries.subspace_chordal(), random_state=0).fit(U4)
cth = np.arctan2(m4.cluster_centers_[:, 1, 0], m4.cluster_centers_[:, 0, 0]) % np.pi
lab4, o4 = order(m4.labels_, cth)
C4 = cth[o4]
print("fits:", m1.n_iter_, m2.n_iter_, m3.n_iter_, m4.n_iter_)

# ---------------- drawing ----------------
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
       """<style>
.bg{fill:#FFFFFF} .card{fill:#F5F6F7} .ink{fill:#222} .mid{fill:#6B6F76} .faint{stroke:#C9CCD1}
.code{fill:#EEF0F2} .grid{stroke:#D5D8DC} .tile{fill:#FFFFFF} .sph{fill:#E6E9ED} .pt{fill:#9AA0A8}
@media (prefers-color-scheme: dark){
.bg{fill:#0D1117} .card{fill:#161B22} .ink{fill:#E6E6E6} .mid{fill:#9AA0A8} .faint{stroke:#3A414B}
.code{fill:#1F2630} .grid{stroke:#30363D} .tile{fill:#0D1117} .sph{fill:#1F2630} .pt{fill:#6B7280}}
</style>""",
       f'<rect class="bg" width="{W}" height="{H}"/>']
P = lambda d, cls: out.append(f'<path class="{cls}" d="{d}"/>')

# header
P(text("k-means for any geometry", "disp", 58, 64, 112), "ink")
P(text("Bring a distance and a mean. Batched, parallel, GPU-ready.",
       "reg", 25, 66, 160), "mid")
code = "GeoLloyd(k, **geometries.sinkhorn(cost=C)).fit(X)"
cw = width(code, "mono", 23)
out.append(f'<rect class="code" x="64" y="190" width="{cw + 40:.0f}" height="50" rx="10"/>')
P(text(code, "mono", 23, 84, 223), "ink")

# cards
cx0, cy0, ch_, gap = 64, 276, 500, 20
cw_ = (W - 2 * cx0 - 4 * gap) / 5
labels = [("Vectors", "euclidean()", "squared distance · mean"),
          ("Histograms", "sinkhorn(cost)", "optimal transport · barycenter"),
          ("Covariances", "spd_affine_invariant()", "geodesic · Karcher mean"),
          ("Subspaces", "subspace_chordal()", "chordal · flag mean"),
          ("Your geometry", "distance + mean", "contribute it to the repo")]
for c in range(5):
    x = cx0 + c * (cw_ + gap)
    if c < 4:
        out.append(f'<rect class="card" x="{x}" y="{cy0}" width="{cw_}" height="{ch_}" rx="18"/>')
    else:
        out.append(f'<rect class="faint" x="{x+1}" y="{cy0+1}" width="{cw_-2}" height="{ch_-2}" rx="18" '
                   f'fill="none" stroke-width="2" stroke-dasharray="9 7"/>')
    t, p, s = labels[c]
    P(text(t, "disp", 26, x + 24, cy0 + ch_ - 92), "ink")
    P(text(p, "mono", 15.5, x + 24, cy0 + ch_ - 58), "ink")
    P(text(s, "reg", 16, x + 24, cy0 + ch_ - 28), "mid")

# plot area per card: square-ish box
PA = lambda c: (cx0 + c * (cw_ + gap) + 18, cy0 + 22, cw_ - 36, 340)


def fit_box(pts, box, pad=0.08):
    x, y, w, h = box
    lo, hi = pts.min(0), pts.max(0)
    s = min(w, h) * (1 - 2 * pad) / (hi - lo).max()
    mid = (lo + hi) / 2
    return lambda p: (x + w / 2 + (p[0] - mid[0]) * s, y + h / 2 - (p[1] - mid[1]) * s)


# 1. vectors: points tethered to their centers
tf = fit_box(X, PA(0))
for p, l in zip(X, lab1):
    a, b = tf(p), tf(C1[l])
    out.append(f'<line x1="{f2(a[0])}" y1="{f2(a[1])}" x2="{f2(b[0])}" y2="{f2(b[1])}" '
               f'stroke="{COLS[l]}" stroke-opacity="0.28" stroke-width="1.4"/>')
for p, l in zip(X, lab1):
    a = tf(p)
    out.append(f'<circle cx="{f2(a[0])}" cy="{f2(a[1])}" r="5.2" fill="{COLS[l]}"/>')
for l, cc in enumerate(C1):
    a = tf(cc)
    out.append(f'<circle class="tile" cx="{f2(a[0])}" cy="{f2(a[1])}" r="11" stroke="{COLS[l]}" stroke-width="5"/>')


# 2. histograms: barycenter (big) above three members (small), per cluster
def heat(h, x, y, cell, col, stroke):
    v = h / h.max()
    for i in range(6):
        for j in range(7):
            out.append(f'<rect x="{f2(x + i * cell)}" y="{f2(y + (6 - j) * cell)}" width="{f2(cell)}" '
                       f'height="{f2(cell)}" fill="{col}" fill-opacity="{v[i, j] ** 0.9:.2f}"/>')
    out.append(f'<rect x="{f2(x)}" y="{f2(y)}" width="{f2(6 * cell)}" height="{f2(7 * cell)}" fill="none" '
               f'stroke="{stroke}" stroke-width="{2.5 if stroke != "none" else 0}" rx="2"/>')


bx, by, bw, bh = PA(1)
colw = bw / 3
for k in range(3):
    x = bx + k * colw
    big = 11.5
    gx = x + (colw - 6 * big) / 2
    out.append(f'<rect class="tile" x="{f2(gx)}" y="{by + 18}" width="{6*big}" height="{7*big}"/>')
    heat(C2[k], gx, by + 18, big, COLS[k], COLS[k])
    mem = np.where(lab2 == k)[0][:3]
    sm = 6.4
    for r_, idx in enumerate(mem):
        yy = by + 18 + 7 * big + 26 + r_ * (7 * sm + 10)
        xx = x + (colw - 6 * sm) / 2
        out.append(f'<rect class="tile" x="{f2(xx)}" y="{f2(yy)}" width="{f2(6*sm)}" height="{f2(7*sm)}"/>')
        heat(H2[idx].reshape(6, 7), xx, yy, sm, COLS[k], "none")
        out.append(f'<rect class="faint" x="{f2(xx)}" y="{f2(yy)}" width="{f2(6*sm)}" height="{f2(7*sm)}" '
                   f'fill="none" stroke-width="1"/>')
    # little "members -> barycenter" arrow
    ax = x + colw / 2 + 6 * big / 2 + 10
out.append("")


# 3. covariances: member ellipses (thin) and Karcher mean (bold), one group per cluster
def ell(S, c, scale, col, sw, op):
    w_, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    rx, ry = np.sqrt(w_[1]) * scale, np.sqrt(w_[0]) * scale
    out.append(f'<ellipse cx="{f2(c[0])}" cy="{f2(c[1])}" rx="{f2(rx)}" ry="{f2(ry)}" '
               f'transform="rotate({-ang:.1f} {f2(c[0])} {f2(c[1])})" fill="{col}" fill-opacity="{op}" '
               f'stroke="{col}" stroke-width="{sw}" stroke-opacity="{0.55 if sw < 2 else 1}"/>')


bx, by, bw, bh = PA(2)
centers3 = [(bx + bw * 0.27, by + bh * 0.70), (bx + bw * 0.73, by + bh * 0.70), (bx + bw * 0.5, by + bh * 0.28)]
for k in range(3):
    for S in S3[lab3 == k]:
        ell(S, centers3[k], 19, COLS[k], 1.2, 0)
    ell(C3[k], centers3[k], 19, COLS[k], 4, 0.18)

# 4. subspaces: lines through the origin
bx, by, bw, bh = PA(3)
o = (bx + bw / 2, by + bh / 2)
Rr = min(bw, bh) / 2 - 8
out.append(f'<circle class="faint" cx="{f2(o[0])}" cy="{f2(o[1])}" r="{f2(Rr)}" fill="none" stroke-width="1.5"/>')
for t, l in zip(th, lab4):
    dx, dy = np.cos(t) * Rr, -np.sin(t) * Rr
    out.append(f'<line x1="{f2(o[0]-dx)}" y1="{f2(o[1]-dy)}" x2="{f2(o[0]+dx)}" y2="{f2(o[1]+dy)}" '
               f'stroke="{COLS[l]}" stroke-opacity="0.38" stroke-width="1.6"/>')
for l, t in enumerate(C4):
    dx, dy = np.cos(t) * (Rr + 4), -np.sin(t) * (Rr + 4)
    out.append(f'<line x1="{f2(o[0]-dx)}" y1="{f2(o[1]-dy)}" x2="{f2(o[0]+dx)}" y2="{f2(o[1]+dy)}" '
               f'stroke="{COLS[l]}" stroke-width="5.5" stroke-linecap="round"/>')
out.append(f'<circle class="ink" cx="{f2(o[0])}" cy="{f2(o[1])}" r="4.5"/>')

# 5. your geometry: the two functions you write
bx, by, bw, bh = PA(4)
pc = (bx + bw / 2, by + 62)
out.append(f'<circle class="faint" cx="{f2(pc[0])}" cy="{f2(pc[1])}" r="30" fill="none" stroke-width="2"/>')
out.append(f'<path class="faint" d="M{f2(pc[0]-13)},{f2(pc[1])}H{f2(pc[0]+13)}M{f2(pc[0])},{f2(pc[1]-13)}V{f2(pc[1]+13)}" '
           f'stroke-width="3.5" stroke-linecap="round" fill="none"/>')
lines = [("def distance(X, C):", "ink"), ("    # -> (n, k) losses", "mid"), ("", ""),
         ("def mean(X, w, init):", "ink"), ("    # -> one center", "mid"), ("", ""),
         ("GeoLloyd(k, distance,", "ink"), ("         mean).fit(X)", "ink")]
yy = by + 140
for ln, cls in lines:
    if ln:
        P(text(ln, "mono", 14.5, bx + 6, yy), cls)
    yy += 23 if ln else 10

# convergence strip, top right: spherical k-means run by geolloyd; the last frame is the logo
import warnings
warnings.filterwarnings("ignore")
from sphere import lloyd_trace, sphere_mark, spherical_cvt, color_cells, SphericalVoronoi
from sphere import sample_points, sphere_points, logo_trace, logo_centers
trace, n_it, Q = logo_trace()
Xs = sample_points() @ Q                      # the fitted points, in the trace's frame
_, col = logo_centers()
steps = [(0, "start", "gray"), (1, "iteration 1", "points"), (2, "iteration 2", "cells"),
         (n_it, f"converged ({n_it})", "cells")]
Rs, sp, ys = 50, 150, 146
xs = [W - 64 - Rs - (len(steps) - 1 - j) * sp for j in range(len(steps))]
P(text("k-means on the sphere, run by geolloyd", "reg", 17, xs[0] - Rs, 70), "mid")
for j, ((t, lab, mode), x) in enumerate(zip(steps, xs)):
    if mode == "cells":
        out.append(sphere_mark(x, ys, Rs, 3.2, view=(0, 0, 0), C=trace[t], col=col, uid=f"it{j}", dot_scale=1.25))
    else:
        out.append(sphere_points(x, ys, Rs, Xs, trace[t], col, view=(0, 0, 0), gray=(mode == "gray"), uid=f"it{j}"))
    P(text(lab, "med" if t == n_it else "reg", 15, x, ys + Rs + 30, anchor="middle"), "ink" if t == n_it else "mid")
    if j:
        a, b = xs[j - 1] + Rs + 12, x - Rs - 12
        out.append(f'<path class="faint" d="M{f2(a)},{ys}H{f2(b)}M{f2(b-6)},{ys-5}L{f2(b)},{ys}L{f2(b-6)},{ys+5}" '
                   f'fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
out.append("</svg>")
open(f"{OUT}/hero.svg", "w").write("\n".join(out))
print("written")
