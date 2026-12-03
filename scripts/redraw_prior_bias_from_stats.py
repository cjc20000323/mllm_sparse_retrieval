"""Redraw prior-bias histograms directly from per-candidate statistics CSVs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
plotting = importlib.import_module("plot_prior_bias")

DATASETS = ("coco", "flickr", "llava", "remuq")
MODEL_SLUGS = (
    "Qwen-Qwen2-VL-7B-Instruct",
    "Qwen-Qwen2.5-VL-7B-Instruct",
    "Qwen-Qwen3-VL-8B-Instruct",
    "llava-hf-llama3-llava-next-8b-hf",
    "llava-hf-llava-v1.6-mistral-7b-hf",
)
EXPECTED_COUNTS = {
    "coco": 25_010,
    "flickr": 5_000,
    "llava": 5_994,
    "remuq": 138_794,
}
DISPLAY_XLIM = (-8.0, -1.0)
MEAN_LINE_COLOR = "#b33a2f"
MEDIAN_LINE_COLOR = "#2f5f8f"
CSV_FIELDS = {"candidate_key", "mean_nll", "mean_log_likelihood"}
FINGERPRINT_SUFFIX = re.compile(r"^(?P<model>.+)_(?P<fingerprint>[0-9a-f]{16})$")


def _finite_float(value: Any, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: expected a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context}: expected a finite number, got {value!r}")
    return number


def dispersion_metrics(values: np.ndarray) -> dict[str, float]:
    """Compute full-sample dispersion metrics for plotting and the manifest."""
    sample = np.asarray(values, dtype=np.float64)
    if sample.ndim != 1 or sample.size < 2 or not np.isfinite(sample).all():
        raise ValueError("Dispersion metrics require at least two finite observations")
    p05, p25, p75, p95 = np.percentile(sample, (5, 25, 75, 95))
    return {
        "range": float(sample.max() - sample.min()),
        "std": float(sample.std(ddof=0)),
        "iqr": float(p75 - p25),
        "p05": float(p05),
        "p95": float(p95),
        "p5_p95_width": float(p95 - p05),
    }


def format_dispersion(metrics: dict[str, float]) -> str:
    return (
        f"Range={metrics['range']:.3f} | Std={metrics['std']:.3f}\n"
        f"IQR={metrics['iqr']:.3f} | P5-P95 width={metrics['p5_p95_width']:.3f}"
    )


def location_metrics(values: np.ndarray) -> dict[str, float]:
    sample = np.asarray(values, dtype=np.float64)
    if sample.ndim != 1 or sample.size < 1 or not np.isfinite(sample).all():
        raise ValueError("Location metrics require finite observations")
    return {
        "mean": float(sample.mean()),
        "median": float(np.median(sample)),
    }


def format_summary(dispersion: dict[str, float], location: dict[str, float]) -> str:
    return (
        f"{format_dispersion(dispersion)}\n"
        f"Mean={location['mean']:.3f} | Median={location['median']:.3f}"
    )


def load_stats_csv(path: Path, expected_count: int) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Validate one sidecar CSV and return every per-candidate log-likelihood."""
    path = Path(path)
    values: list[float] = []
    keys: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = CSV_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV fields: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            key = (row.get("candidate_key") or "").strip()
            if not key:
                raise ValueError(f"{path}:{line}: candidate_key must not be empty")
            if key in keys:
                raise ValueError(f"{path}:{line}: duplicate candidate_key {key!r}")
            keys.add(key)
            nll = _finite_float(row.get("mean_nll"), f"{path}:{line}: mean_nll")
            log_likelihood = _finite_float(
                row.get("mean_log_likelihood"), f"{path}:{line}: mean_log_likelihood",
            )
            if nll < 0:
                raise ValueError(f"{path}:{line}: mean_nll must be nonnegative")
            if not math.isclose(log_likelihood, -nll, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(
                    f"{path}:{line}: mean_log_likelihood differs from -mean_nll",
                )
            values.append(log_likelihood)

    if len(values) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} rows, found {len(values)}")
    sample = np.asarray(values, dtype=np.float64)
    if sample.size < 2 or not np.isfinite(sample).all():
        raise ValueError(f"{path}: at least two finite observations are required")
    if not sample.std():
        raise ValueError(f"{path}: observations must have nonzero variance")

    summary_path = path.with_suffix(".summary.json")
    with summary_path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if not isinstance(summary, dict):
        raise ValueError(f"{summary_path}: summary root must be an object")
    if summary.get("candidate_count") != len(values):
        raise ValueError(
            f"{summary_path}: candidate_count does not match the CSV row count",
        )
    if not all(isinstance(summary.get(name), str) and summary[name]
               for name in ("model", "dataset", "split", "fingerprint")):
        raise ValueError(f"{summary_path}: incomplete model/dataset/split/fingerprint metadata")
    return sample, hashlib.sha256(path.read_bytes()).hexdigest(), summary


def discover_inputs(stats_dir: Path) -> list[tuple[Path, str, str, int]]:
    """Find the exact twenty expected dataset/model CSV files."""
    inputs: list[tuple[Path, str, str, int]] = []
    for dataset in DATASETS:
        directory = stats_dir / dataset / "test"
        for model_slug in MODEL_SLUGS:
            matches = sorted(directory.glob(f"{model_slug}_*.csv"))
            if len(matches) != 1:
                raise ValueError(
                    f"{directory}: expected one CSV for {model_slug}, found {len(matches)}",
                )
            path = matches[0]
            match = FINGERPRINT_SUFFIX.fullmatch(path.stem)
            if match is None or match.group("model") != model_slug:
                raise ValueError(f"{path}: unexpected statistics filename")
            inputs.append((path, dataset, model_slug, EXPECTED_COUNTS[dataset]))
    return inputs


def _summary_record(
    path: Path,
    dataset: str,
    model_slug: str,
    values: np.ndarray,
    digest: str,
    metadata: dict[str, Any],
    output_stem: str,
    dispersion: dict[str, float],
    location: dict[str, float],
) -> dict[str, Any]:
    bin_edges = np.histogram_bin_edges(values, bins=plotting.HISTOGRAM_BINS)
    return {
        "source_csv": str(path.resolve()),
        "source_sha256": digest,
        "model": metadata["model"],
        "model_slug": model_slug,
        "dataset": dataset,
        "split": metadata["split"],
        "fingerprint": metadata["fingerprint"],
        "observations": int(values.size),
        "mean_log_likelihood": location["mean"],
        "median_log_likelihood": location["median"],
        "std_log_likelihood": dispersion["std"],
        "min_log_likelihood": float(values.min()),
        "max_log_likelihood": float(values.max()),
        "range_log_likelihood": dispersion["range"],
        "iqr_log_likelihood": dispersion["iqr"],
        "p05_log_likelihood": dispersion["p05"],
        "p95_log_likelihood": dispersion["p95"],
        "p5_p95_width": dispersion["p5_p95_width"],
        "histogram_bins": int(bin_edges.size - 1),
        "output_stem": output_stem,
    }


def redraw(stats_dir: Path, output_dir: Path) -> dict[str, Any]:
    stats_dir = stats_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    inputs = discover_inputs(stats_dir)
    if len(inputs) != len(DATASETS) * len(MODEL_SLUGS):
        raise ValueError(f"Expected exactly 20 input CSV files, found {len(inputs)}")

    records: list[dict[str, Any]] = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prior-bias-figures-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for index, (path, dataset, model_slug, expected_count) in enumerate(inputs, start=1):
            values, digest, metadata = load_stats_csv(path, expected_count)
            if metadata["dataset"] != dataset or metadata["split"] != "test":
                raise ValueError(f"{path}: summary dataset/split does not match its location")
            output_stem = f"{dataset}__{model_slug}__prior_bias"
            dispersion = dispersion_metrics(values)
            location = location_metrics(values)
            figure, _ = plotting.plot_overlay(
                [values], [f"{dataset} / {model_slug}"], DISPLAY_XLIM,
                reference_lines=(
                    (location["mean"], MEAN_LINE_COLOR, "Mean"),
                    (location["median"], MEDIAN_LINE_COLOR, "Median"),
                ),
            )
            figure.axes[0].set_title(
                format_summary(dispersion, location), fontsize=7.2, pad=7,
            )
            figure.tight_layout(pad=0.7)
            plotting.save_figure(figure, staging, output_stem)
            records.append(_summary_record(
                path, dataset, model_slug, values, digest, metadata,
                output_stem, dispersion, location,
            ))
            print(
                f"[{index:02d}/{len(inputs)}] {dataset}/{model_slug}: "
                f"observations={values.size} bins={records[-1]['histogram_bins']}",
                flush=True,
            )

        expected_paths = {
            staging / f"{record['output_stem']}.{extension}"
            for record in records
            for extension in ("png", "pdf")
        }
        actual_paths = set(staging.glob("*"))
        if actual_paths != expected_paths or len(actual_paths) != 40:
            raise RuntimeError("Staged figure set is incomplete")

        output_dir.mkdir(parents=True, exist_ok=True)
        for record in records:
            for extension in ("png", "pdf"):
                name = f"{record['output_stem']}.{extension}"
                os.replace(staging / name, output_dir / name)

        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "stats_dir": str(stats_dir),
            "output_dir": str(output_dir),
            "csv_count": len(records),
            "figure_count": len(records) * 2,
            "observation_count": sum(record["observations"] for record in records),
            "display_xlim": list(DISPLAY_XLIM),
            "records": records,
        }
        manifest_path = staging / "prior_bias_redraw_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(manifest_path, output_dir / manifest_path.name)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", type=Path, default=REPO_ROOT / "reports" / "prior_bias_stats")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "reports" / "prior_bias_figures",
    )
    args = parser.parse_args(argv)
    args.stats_dir = args.stats_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = redraw(args.stats_dir, args.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[prior-bias-redraw] {exc}", file=sys.stderr)
        return 1
    print(
        f"[prior-bias-redraw] csv={manifest['csv_count']} "
        f"figures={manifest['figure_count']} observations={manifest['observation_count']} "
        f"output={manifest['output_dir']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
