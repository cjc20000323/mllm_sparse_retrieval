#!/usr/bin/env python3
"""Plot recall versus the number of averaged SDXL generated-image prior examples."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_generated_image_prior_sdxl_sweep_20261226.csv"
)
DEFAULT_TEXT_ONLY_INPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_generated_image_prior_sdxl_sweep_text_only_stage3.csv"
)
DEFAULT_R1_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_generated_image_prior_sdxl_sweep_r1.png"
)
DEFAULT_R5_R10_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_generated_image_prior_sdxl_sweep_r5_r10.png"
)
PANEL_ORDER = ("flickr", "llava")
PANEL_LABELS = {
    "flickr": "Flickr/test",
    "llava": "LLaVA/test",
}
METRIC_STYLES = {
    1: {"color": "#C0392B", "marker": "o"},
    5: {"color": "#D68910", "marker": "s"},
    10: {"color": "#2E86C1", "marker": "^"},
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    header = rows[0]
    result = []
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(
                f"CSV row {line_number} has {len(row)} columns; expected {len(header)}"
            )
        result.append(dict(zip(header, row)))
    return result


def collect_sweep(
    rows: list[dict[str, str]],
    *,
    metrics: list[int],
) -> tuple[
    dict[str, dict[int, dict[int, float]]],
    dict[str, dict[int, float]],
]:
    curves: dict[str, dict[int, dict[int, float]]] = {}
    baselines: dict[str, dict[int, float]] = {}
    for row in rows:
        if row.get("rerank_prior_mode") != "generated_image_precomputed":
            continue
        dataset = row["dataset"]
        if dataset not in PANEL_ORDER:
            continue
        if row.get("model_family") != "llava_mistral":
            continue
        stage = row.get("stage")
        if stage not in {"stage1", "stage2"}:
            continue
        values = {}
        for rank in metrics:
            column = f"R@{rank}"
            if not row.get(column):
                raise ValueError(f"Missing {column} for {dataset}/{stage}")
            values[rank] = float(row[column])
        if stage == "stage1":
            existing = baselines.get(dataset)
            if existing is not None and existing != values:
                raise ValueError(f"Inconsistent Stage-1 rows for {dataset}")
            baselines[dataset] = values
            continue
        count = int(row["prior_average_examples"])
        bucket = curves.setdefault(dataset, {}).setdefault(count, {})
        if bucket:
            raise ValueError(f"Duplicate Stage-2 row for {dataset}, n={count}")
        bucket.update(values)
    missing = sorted(set(curves) - set(baselines))
    if missing:
        raise ValueError(f"Missing Stage-1 rows for datasets: {missing}")
    return curves, baselines


def collect_text_only(
    rows: list[dict[str, str]],
    *,
    metrics: list[int],
) -> dict[str, dict[int, float]]:
    result: dict[str, dict[int, float]] = {}
    for row in rows:
        if row.get("dataset") not in PANEL_ORDER:
            continue
        if row.get("model_family") != "llava_mistral":
            continue
        if row.get("rerank_mode") != "text_only" or row.get("stage") != "stage3":
            continue
        dataset = row["dataset"]
        if dataset in result:
            raise ValueError(f"Duplicate text_only row for {dataset}")
        values = {}
        for rank in metrics:
            column = f"R@{rank}"
            if not row.get(column):
                raise ValueError(f"Missing {column} for text_only {dataset}")
            values[rank] = float(row[column])
        result[dataset] = values
    return result


def recall_range(values: list[float], *, full_y_axis: bool) -> tuple[float, float]:
    if full_y_axis:
        return 0.0, 1.005
    minimum = min(values)
    maximum = max(values)
    padding = max((maximum - minimum) * 0.12, 0.005)
    lower = max(0.0, int((minimum - padding) * 100) / 100)
    upper = min(1.005, (int((maximum + padding) * 100) + 1) / 100)
    if upper - lower < 0.04:
        upper = min(1.005, lower + 0.04)
    return lower, upper


def plot_metric_group(
    curves: dict[str, dict[int, dict[int, float]]],
    baselines: dict[str, dict[int, float]],
    text_only: dict[str, dict[int, float]],
    *,
    metrics: list[int],
    output: Path,
    title: str,
    full_y_axis: bool,
) -> None:
    panels = [dataset for dataset in PANEL_ORDER if dataset in curves]
    if not panels:
        raise ValueError("No SDXL generated-image prior datasets are available")

    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(6.6 * len(panels), 5.9),
    )
    if len(panels) == 1:
        axes = [axes]
    else:
        axes = list(axes)

    first_panel_handles = {}
    for panel_index, (axis, dataset) in enumerate(zip(axes, panels)):
        dataset_values = curves[dataset]
        x_values = sorted(dataset_values)
        panel_handles = {}
        for metric_index, rank in enumerate(metrics):
            style = METRIC_STYLES.get(
                rank,
                {"color": plt.cm.tab10(metric_index % 10), "marker": "o"},
            )
            handle, = axis.plot(
                x_values,
                [dataset_values[count][rank] for count in x_values],
                color=style["color"],
                marker=style["marker"],
                linewidth=2.3,
                markersize=6.5,
                label=f"R@{rank}",
            )
            panel_handles[rank] = handle
            axis.axhline(
                baselines[dataset][rank],
                color=style["color"],
                linestyle=(0, (5, 4)),
                linewidth=1.45,
                alpha=0.75,
                zorder=0,
            )
            axis.axhline(
                text_only[dataset][rank],
                color=style["color"],
                linestyle=(0, (7, 3, 2, 3)),
                linewidth=1.65,
                alpha=0.88,
                zorder=0.2,
            )
        if panel_index == 0:
            first_panel_handles = panel_handles

        axis.set_title(PANEL_LABELS.get(dataset, dataset), fontsize=12, pad=10)
        axis.set_xlabel("Number of generated SDXL images averaged")
        axis.set_xticks(x_values)
        axis.set_xlim(min(x_values) - 1.5, max(x_values) + 1.5)
        axis.grid(axis="y", color="#D5D8DC", linewidth=0.8, alpha=0.75)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.set_ylabel(" / ".join(f"Recall@{rank}" for rank in metrics))

    observed_values = [
        value
        for rank in metrics
        for dataset in panels
        for value in (
            [baselines[dataset][rank], text_only[dataset][rank]]
            + [
                curves[dataset][count][rank]
                for count in curves[dataset]
            ]
        )
    ]
    lower, upper = recall_range(observed_values, full_y_axis=full_y_axis)
    span = upper - lower
    tick_step = 0.1 if full_y_axis else (0.01 if span <= 0.15 else 0.02)
    for axis in axes:
        axis.set_ylim(lower, upper)
        axis.yaxis.set_major_locator(MultipleLocator(tick_step))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    handles = [first_panel_handles[rank] for rank in metrics]
    labels = [f"R@{rank}" for rank in metrics]
    handles.append(
        Line2D([0], [0], color="#566573", linestyle=(0, (5, 4)), linewidth=1.4)
    )
    labels.append("Stage 1 retrieval baseline")
    handles.append(
        Line2D(
            [0],
            [0],
            color="#566573",
            linestyle=(0, (7, 3, 2, 3)),
            linewidth=1.6,
        )
    )
    labels.append("text_only Stage 3 rerank")
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.048),
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        columnspacing=1.8,
        handlelength=3.0,
    )

    figure.suptitle(title, fontsize=15, fontweight="bold", y=0.98)
    figure.text(
        0.5,
        0.012,
        "LLaVA-v1.6-Mistral-7B; SDXL base 1.0, 1024x1024, 35 steps, guidance 6.0. "
        "Solid: Stage 3 with SDXL image_prior. Dashed: Stage 1. "
        "Dash-dot: text_only Stage 3."
        + (
            " The y-axis uses a zero-based scale."
            if full_y_axis
            else " The y-axis is zoomed to the observed range."
        ),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#566573",
    )
    figure.tight_layout(rect=(0, 0.11, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--text-only-input",
        type=Path,
        default=DEFAULT_TEXT_ONLY_INPUT,
    )
    parser.add_argument("--output-r1", type=Path, default=DEFAULT_R1_OUTPUT)
    parser.add_argument(
        "--output-r5-r10",
        type=Path,
        default=DEFAULT_R5_R10_OUTPUT,
    )
    parser.add_argument("--full-y", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    metrics = [1, 5, 10]
    curves, baselines = collect_sweep(read_csv_rows(args.input), metrics=metrics)
    text_only = collect_text_only(
        read_csv_rows(args.text_only_input),
        metrics=metrics,
    )
    panels = [dataset for dataset in PANEL_ORDER if dataset in curves]
    missing_baselines = sorted(set(panels) - set(baselines))
    missing_text_only = sorted(set(panels) - set(text_only))
    if missing_baselines or missing_text_only:
        raise ValueError(
            f"Missing references: Stage1={missing_baselines}, "
            f"text_only={missing_text_only}"
        )

    plot_metric_group(
        curves,
        baselines,
        text_only,
        metrics=[1],
        output=args.output_r1,
        title="R@1 versus SDXL image_prior sample count",
        full_y_axis=args.full_y,
    )
    plot_metric_group(
        curves,
        baselines,
        text_only,
        metrics=[5, 10],
        output=args.output_r5_r10,
        title="R@5 and R@10 versus SDXL image_prior sample count",
        full_y_axis=args.full_y,
    )
    print(f"Saved R@1 plot: {args.output_r1.resolve()}")
    print(f"Saved R@5/R@10 plot: {args.output_r5_r10.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
