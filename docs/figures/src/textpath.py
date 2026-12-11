"""Outline text into SVG path data, so the SVGs render identically everywhere (GitHub, PNG).

Fonts: Inter 4.0 (SIL OFL) and DejaVu Sans Mono. Set GEOLLOYD_FIGURE_FONTS to a directory
holding the files below; otherwise the usual system font directories are searched.
"""
import os
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONTS = {
    "disp": "InterDisplay-SemiBold.otf",
    "dispb": "InterDisplay-Bold.otf",
    "med": "Inter-Medium.otf",
    "reg": "Inter-Regular.otf",
    "mono": "DejaVuSansMono.ttf",
}
SEARCH = [
    "/usr/share/fonts/opentype/inter",      # Debian/Ubuntu fonts-inter
    "/usr/share/fonts/truetype/dejavu",     # Debian/Ubuntu fonts-dejavu
    "/usr/share/fonts/dejavu",              # Fedora/RHEL
    "~/.local/share/fonts",
    "~/Library/Fonts",
    "/Library/Fonts",
]
_cache = {}


def _path(name):
    dirs = [os.environ["GEOLLOYD_FIGURE_FONTS"]] if os.environ.get("GEOLLOYD_FIGURE_FONTS") else []
    for d in dirs + SEARCH:
        p = Path(d).expanduser() / FONTS[name]
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"{FONTS[name]} not found in {dirs + SEARCH}. Put Inter 4.0 "
        "(https://github.com/rsms/inter/releases/tag/v4.0, extras/otf/) and DejaVuSansMono.ttf "
        "in one directory and set GEOLLOYD_FIGURE_FONTS to it."
    )


def _font(name):
    if name not in _cache:
        f = TTFont(_path(name))
        _cache[name] = (f, f.getGlyphSet(), f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm)
    return _cache[name]


def width(s, font, size, track=0.0):
    f, gs, cmap, hmtx, upm = _font(font)
    return sum(hmtx[cmap[ord(ch)]][0] for ch in s) * size / upm + track * size * (len(s) - 1)


def text(s, font, size, x, y, anchor="start", track=0.0):
    """Path data for s with baseline at y. anchor: start|middle|end."""
    f, gs, cmap, hmtx, upm = _font(font)
    w = width(s, font, size, track)
    x0 = x - {"start": 0, "middle": w / 2, "end": w}[anchor]
    k = size / upm
    pen = SVGPathPen(gs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    cx = x0
    for ch in s:
        g = cmap[ord(ch)]
        gs[g].draw(TransformPen(pen, (k, 0, 0, -k, cx, y)))
        cx += hmtx[g][0] * k + track * size
    return pen.getCommands()


def xheight(font, size):
    f, gs, cmap, hmtx, upm = _font(font)
    bp = BoundsPen(gs)
    gs[cmap[ord("x")]].draw(bp)
    return bp.bounds[3] * size / upm
