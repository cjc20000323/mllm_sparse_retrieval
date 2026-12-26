#!/usr/bin/env python3
"""Plot Stage-3 recall versus the number of averaged LAION prior examples."""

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
    / "three_stage_multiview_image_prior_laion_flickr_sweep_20261226.csv"
)
DEFAULT_R1_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_image_prior_laion_flickr_sweep_r1.png"
)
DEFAULT_R5_R10_OUTPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_image_prior_laion_flickr_sweep_r5_r10.png"
)
DEFAULT_TEXT_ONLY_INPUT = (
    PROJECT_ROOT
    / "reports"
    / "three_stage_multiview_image_prior_laion_flickr_text_only_stage3.csv"
)
MODEL_ORDER = ("llava_llama", "llava_mistral")
MODEL_LABELS = {
    "llava_llama": "LLaVA-Llama3-NeXT-8B",
    "llava_mistral": "LLaVA-v1.6-Mistral-7B",
}
METRIC_STYLES = {
    1: {"color": "#C0392B", "marker": "o"},
    5: {"color": "#D68910", "marker": "s"},
    10: {"color": "#2E86C1", "marker": "^"},
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read the report while skipping the blank separator rows."""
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


def collect_recall(
    rows: list[dict[str, str]],
    *,
    dataset: str,
    split: str,
    metrics: list[int],
) -> tuple[
    dict[str, dict[int, dict[int, float]]],
    dict[str, dict[int, float]],
]:
    selected: dict[str, dict[int, dict[int, float]]] = {}
    baselines: dict[str, dict[int, float]] = {}
    for row in rows:
        if row.get("stage") not in {"stage1", "stage2"}:
            continue
        if row.get("dataset") != dataset or row.get("split") != split:
            continue
        if row.get("rerank_prior_mode") != "dataset_image_precomputed":
            continue
        if row.get("rerank_prior_source", "").casefold() != "laion":
            continue

        model = row["model_family"]
        values = {}
        for rank in metrics:
            column = f"R@{rank}"
            if column not in row or not row[column]:
                raise ValueError(
                    f"Missing {column} for model={model}, stage={row.get('stage')}"
                )
            values[rank] = float(row[column])
        if row["stage"] == "stage1":
            existing = baselines.get(model)
            if existing is not None and existing != values:
                raise ValueError(f"Inconsistent Stage-1 rows for model={model}")
            baselines[model] = values
            continue

        count = int(row["prior_average_examples"])
        bucket = selected.setdefault(model, {}).setdefault(count, {})
        if bucket:
            raise ValueError(
                f"Duplicate Stage-2 row for model={model}, examples={count}"
            )
        bucket.update(values)
    if not selected:
        raise ValueError(
            f"No Stage-2 LAION sweep rows found for dataset={dataset}, split={split}"
        )
    missing_baseline = sorted(set(selected) - set(baselines))
    if missing_baseline:
        raise ValueError(f"Missing Stage-1 rows for models: {missing_baseline}")
    return selected, baselines


def collect_text_only(
    rows: list[dict[str, str]],
    *,
    dataset: str,
    split: str,
    metrics: list[int],
) -> dict[str, dict[int, float]]:
    selected: dict[str, dict[int, float]] = {}
    for row in rows:
        if row.get("dataset") != dataset or row.get("split") != split:
            continue
        if row.get("rerank_mode") != "text_only" or row.get("stage") != "stage3":
            continue
        model = row["model_family"]
        if model in selected:
            raise ValueError(f"Duplicate text_only Stage-3 row for model={model}")
        values = {}
        for rank in metrics:
            column = f"R@{rank}"
            if column not in row or not row[column]:
                raise ValueError(f"Missing {column} for text_only model={model}")
            values[rank] = float(row[column])
        selected[model] = values
    return selected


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
    recall: dict[str, dict[int, dict[int, float]]],
    baselines: dict[str, dict[int, float]],
    text_only: dict[str, dict[int, float]],
    *,
    metrics: list[int],
    output: Path,
    title: str,
    full_y_axis: bool,
) -> None:
    models = [model for model in MODEL_ORDER if model in recall]
    models.extend(sorted(model for model in recall if model not in models))
    if not models:
        raise ValueError("No model families are available to plot")

    figure, axes = plt.subplots(
        1,
        len(models),
        figsize=(6.2 * len(models), 5.7),
    )
    if len(models) == 1:
        axes = [axes]
    else:
        axes = list(axes)

    first_panel_handles = {}
    for axis_index, (axis, model) in enumerate(zip(axes, models)):
        model_values = recall[model]
        x_values = sorted(model_values)
        panel_handles = {}

        for metric_index, rank in enumerate(metrics):
            style = METRIC_STYLES.get(
                rank,
                {
                    "color": plt.cm.tab10(metric_index % 10),
                    "marker": "o",
                },
            )
            y_values = [model_values[count][rank] for count in x_values]
            handle, = axis.plot(
                x_values,
                y_values,
                color=style["color"],
                marker=style["marker"],
                linewidth=2.3,
                markersize=6.5,
                label=f"R@{rank}",
            )
            panel_handles[rank] = handle
            axis.axhline(
                baselines[model][rank],
                color=style["color"],
                linestyle=(0, (5, 4)),
                linewidth=1.45,
                alpha=0.75,
                zorder=0,
            )
            axis.axhline(
                text_only[model][rank],
                color=style["color"],
                linestyle=(0, (7, 3, 2, 3)),
                linewidth=1.65,
                alpha=0.88,
                zorder=0.2,
            )

        if axis_index == 0:
            first_panel_handles = panel_handles

        axis.set_title(MODEL_LABELS.get(model, model), fontsize=12, pad=10)
        axis.set_xlabel("Number of fixed LAION examples averaged")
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
        for model in models
        for value in (
            [baselines[model][rank]]
            + [text_only[model][rank]]
            + [
                recall[model][count][rank]
                for count in recall[model]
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

    ordered_handles = [first_panel_handles[rank] for rank in metrics]
    ordered_labels = [f"R@{rank}" for rank in metrics]
    baseline_proxy = Line2D(
        [0],
        [0],
        color="#566573",
        linestyle=(0, (5, 4)),
        linewidth=1.4,
    )
    ordered_handles.append(baseline_proxy)
    ordered_labels.append("Stage 1 retrieval baseline")
    text_only_proxy = Line2D(
        [0],
        [0],
        color="#566573",
        linestyle=(0, (7, 3, 2, 3)),
        linewidth=1.6,
    )
    ordered_handles.append(text_only_proxy)
    ordered_labels.append("text_only Stage 3 rerank")
    figure.legend(
        ordered_handles,
        ordered_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.048),
        ncol=len(ordered_labels),
        frameon=False,
        fontsize=9,
        columnspacing=1.8,
        handlelength=3.0,
    )

    figure.suptitle(title, fontsize=15, fontweight="bold", y=0.98)
    figure.text(
        0.5,
        0.018,
        "Solid lines: Stage 3 after image_prior reranking. Dashed lines: Stage 1 "
        "retrieval. Dash-dot lines: text_only Stage 3 reranking. "
        "All runs use the same ordered 40 LAION examples, seed=42. "
        + (
            "The y-axis uses a zero-based scale."
            if full_y_axis
            else "The y-axis is zoomed to the observed range to make changes visible."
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
    parser.add_argument("--dataset", default="flickr")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--title",
        default="image_prior sample count (Flickr)",
    )
    parser.add_argument(
        "--full-y",
        action="store_true",
        help="Use zero-based scales on both axes instead of zooming to the observed ranges",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    metrics = [1, 5, 10]
    rows = read_csv_rows(args.input)
    text_only_rows = read_csv_rows(args.text_only_input)
    recall, baselines = collect_recall(
        rows,
        dataset=args.dataset,
        split=args.split,
        metrics=metrics,
    )
    text_only = collect_text_only(
        text_only_rows,
        dataset=args.dataset,
        split=args.split,
        metrics=metrics,
    )
    missing_text_only = sorted(set(recall) - set(text_only))
    if missing_text_only:
        raise ValueError(
            f"Missing text_only Stage-3 rows for models: {missing_text_only}"
        )
    plot_metric_group(
        recall,
        baselines,
        text_only,
        metrics=[1],
        output=args.output_r1,
        title=f"R@1 versus {args.title}",
        full_y_axis=args.full_y,
    )
    plot_metric_group(
        recall,
        baselines,
        text_only,
        metrics=[5, 10],
        output=args.output_r5_r10,
        title=f"R@5 and R@10 versus {args.title}",
        full_y_axis=args.full_y,
    )
    print(f"Saved R@1 plot: {args.output_r1.resolve()}")
    print(f"Saved R@5/R@10 plot: {args.output_r5_r10.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
