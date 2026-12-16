"""Figures for the README and docs/writeup.md, in the hero's style (light/dark aware).

Usage: python make_readme_figures.py OUT_DIR. Writes:
  which_geometry.svg  data type -> preset
  speed.svg           Sinkhorn fit times, read from bench/results/full_sinkhorn_batched.csv
  cost_matrix.svg     a 2-D against a 1-D ground cost on the same 6 x 7 grid
"""
import csv
import sys
from pathlib import Path

import numpy as np

from geolloyd.geometries.cost import grid_cost_matrix
from textpath import text, width

OUT = Path(sys.argv[1])
RESULTS = Path(__file__).resolve().parents[3] / "bench" / "results"
BLUE, ORANGE, GREEN = COLS = ["#0072B2", "#E69F00", "#009E73"]
STYLE = """<style>
.bg{fill:#FFFFFF} .card{fill:#F5F6F7} .ink{fill:#222} .mid{fill:#6B6F76} .faint{stroke:#C9CCD1}
.tile{fill:#FFFFFF} .pt{fill:#9AA0A8} .line{stroke:#6B6F76}
@media (prefers-color-scheme: dark){
.bg{fill:#0D1117} .card{fill:#161B22} .ink{fill:#E6E6E6} .mid{fill:#9AA0A8} .faint{stroke:#3A414B}
.tile{fill:#0D1117} .pt{fill:#6B7280} .line{stroke:#9AA0A8}}
</style>"""


class Svg:
    def __init__(self, w, h):
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
                    f'width="{w}" height="{h}">', STYLE, f'<rect class="bg" width="{w}" height="{h}"/>']

    def add(self, s):
        self.out.append(s)

    def text(self, s, font, size, x, y, cls="ink", anchor="start"):
        self.add(f'<path class="{cls}" d="{text(s, font, size, x, y, anchor=anchor)}"/>')

    def rect(self, x, y, w, h, attrs):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" {attrs}/>')

    def dot(self, x, y, r, attrs):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" {attrs}/>')

    def line(self, x1, y1, x2, y2, attrs):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {attrs}/>')

    def save(self, name):
        (OUT / name).write_text("\n".join(self.out + ["</svg>"]) + "\n")


# ---------------- which_geometry.svg ----------------
# Each glyph draws in a 110 x 110 box centred on (x, y).
def g_vectors(s, x, y):
    rng = np.random.default_rng(1)
    for (cx, cy), col in zip([(-26, 22), (28, 18), (2, -28)], COLS):
        for dx, dy in rng.normal(0, 13, (12, 2)):
            s.dot(x + cx + dx, y + cy + dy, 3.6, f'fill="{col}"')
        s.dot(x + cx, y + cy, 7, f'class="tile" stroke="{col}" stroke-width="3.5"')


def g_sphere(s, x, y):
    s.dot(x, y, 50, 'class="faint" fill="none" stroke-width="2"')
    s.add(f'<ellipse class="faint" cx="{x}" cy="{y}" rx="50" ry="16" fill="none" stroke-width="1.5"/>')
    for a, col in zip([0.45, 1.75, 3.6], COLS):
        for d in (-0.2, 0.2):
            s.line(x, y, x + 50 * np.cos(a + d), y - 50 * np.sin(a + d),
                   f'stroke="{col}" stroke-opacity="0.45" stroke-width="2"')
        px, py = x + 50 * np.cos(a), y - 50 * np.sin(a)
        s.line(x, y, px, py, f'stroke="{col}" stroke-width="4"')
        s.dot(px, py, 5.5, f'fill="{col}"')


def g_spd(s, x, y):
    for (cx, cy, rx, ry, ang), col in zip([(-24, 24, 28, 9, -10), (30, 20, 25, 12, -72),
                                           (0, -28, 30, 8, 42)], COLS):
        for d in (-14, 0, 14):
            bold = d == 0
            s.add(f'<ellipse cx="{x + cx}" cy="{y + cy}" rx="{rx}" ry="{ry}" '
                  f'transform="rotate({ang + d} {x + cx} {y + cy})" fill="{col}" '
                  f'fill-opacity="{0.18 if bold else 0}" stroke="{col}" '
                  f'stroke-width="{3 if bold else 1.2}" stroke-opacity="{1 if bold else 0.5}"/>')


def g_subspace(s, x, y):
    s.dot(x, y, 50, 'class="faint" fill="none" stroke-width="2"')
    for a, col in zip([0.35, 1.45, 2.45], COLS):
        for d in (-0.15, -0.07, 0, 0.09, 0.16):
            dx, dy = 50 * np.cos(a + d), 50 * np.sin(a + d)
            s.line(x - dx, y + dy, x + dx, y - dy, f'stroke="{col}" stroke-width="{4 if d == 0 else 1.3}" '
                   f'stroke-opacity="{1 if d == 0 else 0.5}"')


def g_grid(s, x, y):
    c = 14
    gx, gy = x - 3.5 * c, y - 3 * c
    s.rect(gx, gy, 7 * c, 6 * c, 'class="tile"')
    for i in range(6):
        for j in range(7):
            v = np.exp(-((i - 1.6) ** 2 + (j - 4.2) ** 2) / 3.2)
            s.rect(gx + j * c, gy + i * c, c, c, f'fill="{BLUE}" fill-opacity="{v:.2f}"')
    s.rect(gx, gy, 7 * c, 6 * c, f'fill="none" stroke="{BLUE}" stroke-width="2.5"')


def g_line(s, x, y):
    for k, (mode, col) in enumerate([(2.5, BLUE), (6.5, ORANGE)]):
        base = y - 4 + k * 52
        for j in range(10):
            h = 42 * np.exp(-((j - mode) ** 2) / 3.5)
            s.rect(x - 52 + j * 10.6, base - h, 8.8, h, f'fill="{col}"')
        s.line(x - 54, base, x + 54, base, 'class="faint" stroke-width="2"')


def g_tree(s, x, y):
    nodes = {0: (0, -44), 1: (-28, -4), 2: (28, -4), 3: (-46, 40), 4: (-16, 40), 5: (12, 40), 6: (44, 40)}
    for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        (ax, ay), (bx, by) = nodes[a], nodes[b]
        s.line(x + ax, y + ay, x + bx, y + by, 'class="line" stroke-width="2.5"')
    for n, r in [(0, 5), (1, 5), (2, 5)]:
        s.dot(x + nodes[n][0], y + nodes[n][1], r, 'class="pt"')
    for n, r in [(3, 12), (4, 7), (5, 5), (6, 9)]:
        s.dot(x + nodes[n][0], y + nodes[n][1], r, f'fill="{GREEN}"')


def g_unbalanced(s, x, y):
    for base, scale, mode, col in [(y - 4, 44, 3, BLUE), (y + 48, 22, 5.5, ORANGE)]:
        for j in range(10):
            h = scale * np.exp(-((j - mode) ** 2) / 5)
            s.rect(x - 52 + j * 10.6, base - h, 8.8, h, f'fill="{col}"')
        s.line(x - 54, base, x + 54, base, 'class="faint" stroke-width="2"')


def g_cloud(s, x, y):
    t = np.linspace(0, 1, 9)
    for off, col, ph in [(-18, BLUE, 0.0), (18, GREEN, 0.9)]:
        pts = np.stack([x - 48 + 96 * t, y + off + 17 * np.sin(5 * t + ph)], 1)
        for p in pts:
            s.dot(*p, 5, f'fill="{col}"')


CARDS = [
    (g_vectors, "Vectors", ["euclidean()"]),
    (g_sphere, "Unit vectors", ["sphere_chordal()", "sphere_geodesic()"]),
    (g_subspace, "Subspaces", ["subspace_chordal()"]),
    (g_spd, "Covariances", ["spd_affine_invariant()", "spd_log_euclidean()"]),
    (g_grid, "Histograms, any bins", ["sinkhorn(cost)", "sinkhorn_torch(cost)"]),
    (g_line, "Histograms on a line", ["wasserstein1(n_bins)"]),
    (g_tree, "Histograms on a tree", ["tree_wasserstein(emb)"]),
    (g_unbalanced, "Unequal total mass", ["unbalanced_sinkhorn(cost)"]),
    (g_cloud, "Point clouds", ["point_cloud_sinkhorn()"]),
]


def which_geometry():
    cw, ch, gap, m = 484, 164, 20, 24
    s = Svg(2 * m + 3 * cw + 2 * gap, 2 * m + 3 * ch + 2 * gap)
    for i, (glyph, title, presets) in enumerate(CARDS):
        x, y = m + (i % 3) * (cw + gap), m + (i // 3) * (ch + gap)
        s.rect(x, y, cw, ch, 'class="card" rx="18"')
        glyph(s, x + 82, y + ch / 2)
        ty = y + ch / 2 + (6 if len(presets) == 1 else -8) - 12
        s.text(title, "disp", 29, x + 162, ty)
        for k, p in enumerate(presets):
            s.text(p, "mono", 20, x + 162, ty + 36 + 29 * k, "mid")
    s.save("which_geometry.svg")


# ---------------- speed.svg ----------------
BARS = [  # config in the CSV, label, detail
    ("reference processes x8 batch_size=32", "sinkhorn", "8 processes"),
    ("batched serial batch_size=2048 method=sinkhorn_log", "sinkhorn, batched=True", "CPU"),
    ("torch cpu float64 serial batch_size=2048", "sinkhorn_torch", "CPU"),
    ("torch cuda float32 serial batch_size=2048", "sinkhorn_torch, float32", "laptop GPU"),
]


def speed():
    with open(RESULTS / "full_sinkhorn_batched.csv", newline="") as f:
        fits = {r["config"]: r for r in csv.DictReader(f) if r["kind"] == "fit"}
    ref = float(fits[BARS[0][0]]["seconds"])
    x0, full, rh, top = 470, 860, 74, 104
    s = Svg(1540, top + rh * len(BARS) + 16)
    s.text("Seconds to fit 20,000 histograms (42 bins, k = 8)", "disp", 30, 40, 54)
    for i, (key, label, detail) in enumerate(BARS):
        sec, y = float(fits[key]["seconds"]), top + i * rh
        s.text(label, "mono", 21, x0 - 24, y + 24, anchor="end")
        s.text(detail, "reg", 20, x0 - 24, y + 50, "mid", anchor="end")
        w = full * sec / ref
        s.rect(x0, y + 8, w, 40, 'class="pt"' if i == 0 else f'fill="{BLUE}"')
        val = f"{sec:,.0f} s" if sec >= 100 else f"{sec:.1f} s"
        s.text(val, "disp", 26, x0 + w + 16, y + 38)
        if i:
            s.text(f"{ref / sec:.0f}x faster", "reg", 24, x0 + w + 32 + width(val, "disp", 26), y + 38, "mid")
    s.line(x0, top, x0, top + rh * len(BARS) - 10, 'class="faint" stroke-width="2"')
    s.save("speed.svg")


# ---------------- cost_matrix.svg ----------------
def cost_matrix():
    shape, src, nxt = (6, 7), (2, 6), (3, 0)
    flat = lambda ij: ij[0] * shape[1] + ij[1]
    panels = [("2-D cost", "grid_cost_matrix((6, 7))", grid_cost_matrix(shape)),
              ("1-D cost on flattened bins", "grid_cost_matrix((42,))", grid_cost_matrix((42,)))]
    c, m, pw = 64, 60, 620
    s = Svg(2 * pw + 40, 600)
    for p, (title, code, C) in enumerate(panels):
        x, y = m + p * pw, 112
        s.text(title, "disp", 29, x, 50)
        s.text(code, "mono", 20, x, 84, "mid")
        s.rect(x, y, 7 * c, 6 * c, 'class="tile"')
        row = C[flat(src)].reshape(shape)
        for i in range(shape[0]):
            for j in range(shape[1]):
                s.rect(x + j * c, y + i * c, c, c,
                       f'class="faint" fill="{BLUE}" fill-opacity="{row[i, j] / C.max():.3f}" stroke-width="1"')
        s.dot(x + (src[1] + 0.5) * c, y + (src[0] + 0.5) * c, 13, f'fill="{ORANGE}"')
        s.rect(x + nxt[1] * c + 2, y + nxt[0] * c + 2, c - 4, c - 4,
               f'fill="none" stroke="{ORANGE}" stroke-width="5"')
        s.text(f"cost from dot to outlined bin: {row[nxt]:.4f}", "reg", 22, x, y + 6 * c + 42)
    s.text("Stronger blue: more expensive to reach from the dot.", "reg", 20, m, 582, "mid")
    s.save("cost_matrix.svg")


which_geometry()
speed()
cost_matrix()
