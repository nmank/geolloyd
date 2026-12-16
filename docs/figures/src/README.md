# Figure sources

The scripts here make the logo and the figures of the README and the writeup in
`docs/figures/`. The logo and hero come from real geolloyd fits, so they double as a small
end-to-end example.

| Script | Writes | What it is |
|---|---|---|
| `make_logo.py OUT` | `logo.svg`, `logo_mark.svg` | The wordmark (the mark stands in for the "o") and the square mark. |
| `make_hero.py OUT` | `hero.svg` | One Lloyd loop over four geometries, plus the logo's own run as a strip of frames. |
| `make_readme_figures.py OUT` | `which_geometry.svg`, `speed.svg`, `cost_matrix.svg` | The data-to-preset chart, the Sinkhorn timings (read from `bench/results/`), and the 2-D against 1-D ground cost. |
| `sphere.py` | (module) | The logo's spherical k-means run, and the orthographic projection of spherical Voronoi cells. |
| `textpath.py` | (module) | Turns text into SVG outlines, so the SVGs need no fonts installed to display. |

## Running them

From the repository root:

```bash
pip install -e ".[figures]"          # shapely, fonttools, pillow, scipy>=1.11, POT
export GEOLLOYD_FIGURE_FONTS=/path/to/fonts
python docs/figures/src/make_logo.py docs/figures
python docs/figures/src/make_hero.py docs/figures
python docs/figures/src/make_readme_figures.py docs/figures
rsvg-convert -w 512  docs/figures/logo_mark.svg -o docs/figures/logo_mark.png
rsvg-convert -w 2400 docs/figures/hero.svg      -o docs/figures/hero.png
```

`rsvg-convert` comes with librsvg (`apt install librsvg2-bin`, `brew install librsvg`, or
`conda install -c conda-forge librsvg`).

**Fonts.** The text uses Inter and DejaVu Sans Mono, both under free licences (SIL OFL
and the Bitstream Vera licence). Put these five files in the directory that
`GEOLLOYD_FIGURE_FONTS` names:

- `InterDisplay-SemiBold.otf`, `InterDisplay-Bold.otf`, `Inter-Medium.otf` and
  `Inter-Regular.otf`, from `extras/otf/` in the
  [Inter 4.0 release](https://github.com/rsms/inter/releases/tag/v4.0);
- `DejaVuSansMono.ttf`.

Without the variable, `textpath.py` looks in the usual system font directories. Use Inter
4.0 itself: Inter 4.1 changes a few glyph outlines, so the hero would no longer match
byte for byte.

**Reproducibility.** With Inter 4.0, DejaVu Sans Mono 2.35 and librsvg 2.62.4, the scripts
reproduce the committed SVGs byte for byte and the PNGs pixel for pixel. The PNGs show
the light theme. The SVGs switch to a dark palette under `prefers-color-scheme: dark`,
which GitHub honours.

## How the logo is made

The logo is spherical k-means, fitted with geolloyd's `geometries.sphere_chordal()` on
three von Mises–Fisher clusters on S² (`sphere.clustered_data3()`, 4000 points each,
κ = 30).

- The run starts from three random data points (seed 302), all inside one cluster.
- It converges in 10 iterations under geolloyd's default stopping rule.
- The mark is the converged frame. The cell boundaries are great-circle arcs, which
  makes it the spherical Voronoi diagram of the three means, and each white dot is a
  cluster's mean.
- The strip at the top right of the hero shows the same run: the start, iterations 1
  and 2, and convergence.
