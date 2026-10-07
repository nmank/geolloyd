"""Render benchmark figures from the CSVs in bench/results/ (never from live runs).

    python bench/plot_bench.py [--tag full|smoke]

Writes ``docs/figures/<tag>_*.png``. Points are medians over repeats, with the
interquartile range as error bars.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
FIGURES = ROOT / "docs" / "figures"


def _summary(df, by, col="fit_seconds"):
    g = df.groupby(by)[col]
    out = g.median().to_frame("median")
    out["q1"], out["q3"] = g.quantile(0.25), g.quantile(0.75)
    return out.reset_index()


def _errorbar(ax, s, x, label):
    ax.errorbar(s[x], s["median"], yerr=[s["median"] - s["q1"], s["q3"] - s["median"]],
                marker="o", capsize=3, label=label)


def _footer(fig, meta):
    if meta:
        fig.text(0.01, 0.005, f"{meta.get('cpu', '')} | {meta.get('cpu_count')} cpus | "
                 f"threads {meta.get('threads', {}).get('OMP_NUM_THREADS')} | "
                 f"median, IQR over {meta['config']['repeats']} repeat(s)",
                 fontsize=7, color="0.4")


def plot_engine_vs_naive(df, meta, out):
    s = _summary(df, ["geometry", "method"])
    pivot = s.pivot(index="geometry", columns="method", values="median")
    fig, ax = plt.subplots(figsize=(7, 4))
    pivot.plot.bar(ax=ax, logy=True, rot=20)
    ax.set_ylabel("fit wall-clock (s)")
    ax.set_title("geolloyd vs a serial Lloyd loop on the same callables")
    _footer(fig, meta)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_knobs(df, meta, out):
    params = ["n_jobs", "batch_size", "mean_subsample"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, param in zip(axes, params):
        sub = df[df["param"] == param].copy()
        if param == "mean_subsample":
            sub["value"] = sub["value"].fillna(0)  # 0 = all members
            for geometry, g in sub.groupby("geometry"):
                s = _summary(g, ["value"])
                ari = g.groupby("value")["ari_vs_ref"].median().reindex(s["value"]).values
                ax.plot(s["median"], ari, marker="o", label=geometry)
                for t, a, v in zip(s["median"], ari, s["value"]):
                    ax.annotate(str(int(v)) if v else "all", (t, a), fontsize=7)
            ax.set_xlabel("fit wall-clock (s)")
            ax.set_ylabel("ARI vs full-update run")
            ax.set_title("mean_subsample: speed vs agreement")
        else:
            for geometry, g in sub.groupby("geometry"):
                _errorbar(ax, _summary(g, ["value"]), "value", geometry)
            ax.set_xscale("log", base=2)
            ax.set_xlabel(param)
            ax.set_ylabel("fit wall-clock (s)")
            ax.set_title(param)
        ax.legend(fontsize=8)
    _footer(fig, meta)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_scaling(df, meta, out):
    params = list(dict.fromkeys(df["param"]))
    fig, axes = plt.subplots(1, len(params), figsize=(4.5 * len(params), 4), squeeze=False)
    for ax, param in zip(axes[0], params):
        for geometry, g in df[df["param"] == param].groupby("geometry"):
            _errorbar(ax, _summary(g, ["value"]), "value", geometry)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(param)
        ax.set_ylabel("fit wall-clock (s)")
        ax.legend(fontsize=8)
    _footer(fig, meta)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_external(df, meta, out):
    s = _summary(df, ["geometry", "method"])
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [f"{g}\n{m}" for g, m in zip(s["geometry"], s["method"])]
    ax.bar(labels, s["median"], yerr=[s["median"] - s["q1"], s["q3"] - s["median"]],
           capsize=3)
    ax.set_yscale("log")
    ax.set_ylabel("fit wall-clock (s)")
    ax.set_title("Matched-geometry reference points (CPU)")
    ax.tick_params(axis="x", labelsize=7)
    _footer(fig, meta)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


PLOTS = {"engine_vs_naive": plot_engine_vs_naive, "knobs": plot_knobs,
         "scaling": plot_scaling, "external": plot_external}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="results tag (default: 'full' if present, else 'smoke')")
    args = parser.parse_args(argv)
    tag = args.tag or ("full" if (RESULTS / "full_meta.json").exists() else "smoke")
    meta_path = RESULTS / f"{tag}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    FIGURES.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, plot in PLOTS.items():
        path = RESULTS / f"{tag}_{name}.csv"
        if not path.exists():
            continue
        out = FIGURES / f"{tag}_{name}.png"
        plot(pd.read_csv(path), meta, out)
        print(f"wrote {out}")
        written += 1
    if not written:
        raise SystemExit(f"no {tag}_*.csv files in {RESULTS}")


if __name__ == "__main__":
    main()
