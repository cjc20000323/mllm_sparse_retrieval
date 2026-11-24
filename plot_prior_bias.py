"""Plot a single overlay figure of prior mean log-likelihood KDEs from prior-cache JSONs.

Usage:
    python plot_prior_bias.py cache_a.json cache_b.json --output-dir figures
    python plot_prior_bias.py cache_a.json cache_b.json --labels ModelA ModelB --xlim -10 -2

Each cache contributes one KDE curve of -entries[].mean_nll (average
log-likelihood) so bias distributions can be compared across models or
datasets in a single panel. One figure is saved as PDF and PNG.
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
import numpy as np
from scipy.stats import gaussian_kde


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_SIZE_INCHES = (4.8, 3.0)
X_LABEL = "Average Log-likelihood"
X_LIMITS = (-10.0, -2.0)
Y_LABEL = "Density"
OUTPUT_STEM = "prior_bias_overlay"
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


def plot_overlay(samples, labels, xlim=X_LIMITS):
    with matplotlib.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE_INCHES)
        try:
            grid = np.linspace(*xlim, 1024)
            for index, values in enumerate(samples):
                kde = gaussian_kde(values, bw_method="scott")
                density = kde(grid)
                color = COLORS[index % len(COLORS)]
                ax.plot(grid, density, color=color, linewidth=1.7, label=labels[index])
                ax.fill_between(grid, density, color=color, alpha=0.12)
            ax.set_xlim(xlim)
            ax.set_xlabel(X_LABEL)
            ax.set_ylabel(Y_LABEL)
            ax.grid(axis="y", color="#d8d8d8", linestyle="--", linewidth=0.5)
            ax.set_axisbelow(True)
            if len(samples) > 1:
                ax.legend(loc="best", frameon=False)
            fig.tight_layout(pad=0.7)
        except Exception:
            plt.close(fig)
            raise
    return fig, ax


def save_figure(fig, output_dir=SCRIPT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        with matplotlib.rc_context(PLOT_STYLE):
            for extension in ("pdf", "png"):
                path = output_dir / f"{OUTPUT_STEM}.{extension}"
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
    parser.add_argument("--labels", nargs="+",
                        help="Curve labels; must match the number of cache JSONs.")
    parser.add_argument("--xlim", nargs=2, type=float, default=list(X_LIMITS),
                        metavar=("MIN", "MAX"), help="Displayed x-axis limits.")
    args = parser.parse_args(argv)
    if args.labels is not None and len(args.labels) != len(args.cache_json):
        parser.error("--labels must provide exactly one label per cache JSON.")
    if not args.xlim[0] < args.xlim[1]:
        parser.error("--xlim MIN must be smaller than MAX.")

    samples, labels = [], []
    try:
        for path in args.cache_json:
            values, label = load_log_likelihoods(path)
            samples.append(values)
            labels.append(args.labels[len(labels)] if args.labels else label)
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))

    fig, _ = plot_overlay(samples, labels, tuple(args.xlim))
    paths = save_figure(fig, args.output_dir)
    for label, values in zip(labels, samples):
        print(f"{label}: observations={values.size}, "
              f"mean={values.mean():.8f}, std={values.std():.8f}")
    for path in paths:
        print(f"Saved: {path.resolve()}")


if __name__ == "__main__":
    main()
