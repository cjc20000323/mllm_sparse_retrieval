"""Plot density histograms and overlaid KDE curves from prior-cache JSONs.

Usage:
    python plot_prior_bias.py cache_a.json cache_b.json --output-dir figures
    python plot_prior_bias.py cache_a.json cache_b.json --labels ModelA ModelB
    python plot_prior_bias.py cache_a.json --xlim -13 0

Each cache contributes one density histogram and one KDE curve of
-entries[].mean_nll (average log-likelihood), so bias distributions can be
compared across models or datasets in a single panel. One figure is saved as
PDF and PNG. By default, each figure's x-axis is inferred from all displayed
samples with a small margin so that the complete empirical distribution is
visible.
Requires NumPy, Matplotlib and SciPy; uses the noninteractive backend.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import gaussian_kde


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_SIZE_INCHES = (4.8, 3.0)
X_LABEL = "Average Log-likelihood"
Y_LABEL = "Density"
OUTPUT_STEM = "prior_bias_overlay"
HISTOGRAM_BINS = "fd"
HISTOGRAM_ALPHA = 0.38
AUTO_XLIM_MARGIN_FRACTION = 0.03
AUTO_XLIM_MIN_MARGIN = 0.05
COLORS = ("#f57c6e", "#f2b56f", "#84c3b7", "#71b7ed", "#b8aeeb", "#f2a7da",
          "#88d8db", "#2a6fbb", "#7fbf7f", "#a67c52")
PLOT_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 10.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
}


def _label_from_metadata(payload, fallback):
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return fallback
    model = metadata.get("model")
    model_name = None
    if isinstance(model, dict):
        model_name = model.get("path") or model.get("name")
    if not isinstance(model_name, str) or not model_name:
        model_name = "model"
    else:
        model_name = Path(model_name).name
    dataset = metadata.get("dataset")
    return f"{model_name} ({dataset})" if dataset else model_name


def load_log_likelihoods(cache_json):
    """Read every entry as an average log-likelihood observation."""
    with Path(cache_json).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("Prior cache must contain an 'entries' list.")
    if not payload["entries"]:
        raise ValueError("Prior cache entries must not be empty.")
    values = []
    for index, entry in enumerate(payload["entries"]):
        score = entry.get("mean_nll") if isinstance(entry, dict) else None
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or score < 0):
            raise ValueError(f"Entry {index + 1}: mean_nll must be a finite, nonnegative number.")
        values.append(-float(score))
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        raise ValueError("KDE requires at least two observations per cache.")
    if not values.std() or not math.isfinite(values.std()):
        raise ValueError("KDE requires a finite, nonzero sample variance.")
    return values, _label_from_metadata(payload, Path(cache_json).stem)


def infer_xlim(samples):
    """Return a padded range that contains every displayed observation."""
    if not samples:
        raise ValueError("At least one sample array is required to infer x limits.")
    lows, highs = [], []
    for values in samples:
        values = np.asarray(values, dtype=np.float64)
        if not values.size:
            raise ValueError("Cannot infer x limits from an empty sample array.")
        if not np.isfinite(values).all():
            raise ValueError("Cannot infer x limits from non-finite samples.")
        lows.append(float(values.min()))
        highs.append(float(values.max()))
    lower, upper = float(min(lows)), float(max(highs))
    padding = max(AUTO_XLIM_MARGIN_FRACTION * (upper - lower), AUTO_XLIM_MIN_MARGIN)
    return lower - padding, upper + padding


def plot_overlay(samples, labels, xlim=None, reference_lines=None):
    if xlim is None:
        xlim = infer_xlim(samples)
    else:
        xlim = tuple(float(value) for value in xlim)
        if len(xlim) != 2 or not math.isfinite(xlim[0]) or not math.isfinite(xlim[1]):
            raise ValueError("x limits must contain two finite values.")
        if not xlim[0] < xlim[1]:
            raise ValueError("x limit minimum must be smaller than its maximum.")
    with matplotlib.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_INCHES)
        try:
            grid = np.linspace(*xlim, 1024)
            for index, values in enumerate(samples):
                color = COLORS[index % len(COLORS)]
                bin_edges = np.histogram_bin_edges(values, bins=HISTOGRAM_BINS)
                ax.hist(
                    values,
                    bins=bin_edges,
                    density=True,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    alpha=HISTOGRAM_ALPHA,
                    zorder=1,
                )
                kde = gaussian_kde(values, bw_method="scott")
                density = kde(grid)
                ax.plot(
                    grid,
                    density,
                    color=color,
                    linewidth=1.7,
                    label=labels[index],
                    zorder=3,
                )
            for value, color, label in reference_lines or ():
                ax.axvline(
                    value,
                    color=color,
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.9,
                    label=label,
                    zorder=2,
                )
            ax.set_xlim(xlim)
            ax.set_xlabel(X_LABEL)
            ax.set_ylabel(Y_LABEL)
            ax.grid(axis="y", color="#d8d8d8", linestyle="--", linewidth=0.5)
            ax.set_axisbelow(True)
            if len(samples) == 1:
                color = COLORS[0]
                reference_handles = [
                    Line2D((0, 1), (0, 0), color=line_color, linewidth=1.1,
                           linestyle="--", label=label)
                    for _, line_color, label in reference_lines or ()
                ]
                ax.legend(
                    handles=(
                        Patch(facecolor=color, edgecolor="white", alpha=HISTOGRAM_ALPHA,
                              label="Histogram"),
                        Line2D((0, 1), (0, 0), color=color, linewidth=1.7,
                               label="KDE"),
                        *reference_handles,
                    ),
                    loc="upper left",
                    frameon=False,
                    ncol=2 if reference_handles else 1,
                )
            elif len(samples) > 1:
                ax.legend(loc="best", frameon=False)
            fig.tight_layout(pad=0.7)
        except Exception:
            plt.close(fig)
            raise
    return fig, ax


def save_figure(fig, output_dir=SCRIPT_DIR, output_stem=OUTPUT_STEM):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        with matplotlib.rc_context(PLOT_STYLE):
            for extension in ("pdf", "png"):
                path = output_dir / f"{output_stem}.{extension}"
                kwargs = {"dpi": 300} if extension == "png" else {}
                fig.savefig(path, format=extension, bbox_inches="tight", pad_inches=0.08, **kwargs)
                paths.append(path)
    finally:
        plt.close(fig)
    return tuple(paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_json", type=Path, nargs="+",
                        help="One or more prior-cache JSON files containing entries[].mean_nll.")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "figures")
    parser.add_argument("--output-stem", default=OUTPUT_STEM,
                        help="Output filename without extension (default: prior_bias_overlay).")
    parser.add_argument("--labels", nargs="+",
                        help="Curve labels; must match the number of cache JSONs.")
    parser.add_argument("--xlim", nargs=2, type=float, default=None,
                        metavar=("MIN", "MAX"),
                        help="Optional displayed x-axis limits; by default infer them "
                             "from all samples with a small margin.")
    args = parser.parse_args(argv)
    if args.labels is not None and len(args.labels) != len(args.cache_json):
        parser.error("--labels must provide exactly one label per cache JSON.")
    if args.xlim is not None and not args.xlim[0] < args.xlim[1]:
        parser.error("--xlim MIN must be smaller than MAX.")
    if not args.output_stem or Path(args.output_stem).name != args.output_stem:
        parser.error("--output-stem must be a non-empty filename without path separators.")

    samples, labels = [], []
    try:
        for path in args.cache_json:
            values, label = load_log_likelihoods(path)
            samples.append(values)
            labels.append(args.labels[len(labels)] if args.labels else label)
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))

    xlim = infer_xlim(samples) if args.xlim is None else tuple(args.xlim)
    fig, _ = plot_overlay(samples, labels, xlim)
    paths = save_figure(fig, args.output_dir, args.output_stem)
    for label, values in zip(labels, samples):
        print(f"{label}: observations={values.size}, "
              f"mean={values.mean():.8f}, std={values.std():.8f}, "
              f"min={values.min():.8f}, max={values.max():.8f}, "
              f"xlim=[{xlim[0]:.8f}, {xlim[1]:.8f}]")
    for path in paths:
        print(f"Saved: {path.resolve()}")


if __name__ == "__main__":
    main()
