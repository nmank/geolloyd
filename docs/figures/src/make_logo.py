"""geolloyd logo: the converged frame of spherical k-means (k=3) fitted with geolloyd.

Usage: python make_logo.py OUT_DIR. Writes logo_mark.svg (square) and logo.svg (wordmark,
light/dark aware).
"""
import math
import sys
import numpy as np
from textpath import text, width, xheight

OUT = sys.argv[1]
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
INK, INK_DARK = "#2B2B2B", "#E6E6E6"


def mark(cx, cy, R, gap):
    """The mark: the converged frame of spherical k-means (k=3) fitted with geolloyd, i.e. a centroidal
    Voronoi tessellation of the sphere. Great-circle cuts; each dot is its cell's spherical centroid."""
    from sphere import sphere_mark
    return sphere_mark(cx, cy, R, gap, view=(0, 0, 0), uid=f"m{int(cx)}_{int(cy)}")


# --- square mark (avatar / favicon / PyPI) ---
S = 512
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">\n'
       f'{mark(S/2, S/2, S*0.47, S*0.028)}\n</svg>\n')
open(f"{OUT}/logo_mark.svg", "w").write(svg)

# --- wordmark: "ge" + mark-as-o + "lloyd" ---
size = 120
xh = xheight("disp", size)
base = 140
pad = 20
r = xh * 0.66                      # slightly larger than a lowercase o
w_ge = width("ge", "disp", size)
w_o = width("o", "disp", size)
x = pad
p1 = text("ge", "disp", size, x, base)
ocx = x + w_ge + w_o / 2
sp = 0.07 * size
ocx = x + w_ge + sp + r
x2 = ocx + r + sp - (2 * r - w_o) * 0.5
p2 = text("lloyd", "disp", size, x2 + (2 * r - w_o) * 0.5, base)
W = x2 + (2 * r - w_o) * 0.5 + width("lloyd", "disp", size) + pad
H = 180
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H}" width="{W:.0f}" height="{H}">
<style>.ink{{fill:{INK}}} @media (prefers-color-scheme: dark){{.ink{{fill:{INK_DARK}}}}}</style>
<path class="ink" d="{p1}"/>
<path class="ink" d="{p2}"/>
{mark(ocx, base - xh / 2, r, r * 0.06)}
</svg>
'''
open(f"{OUT}/logo.svg", "w").write(svg)
print("ok", W, H)
