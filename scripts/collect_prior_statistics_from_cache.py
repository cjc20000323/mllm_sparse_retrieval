"""Collect prior-statistics sidecars from existing prior-cache JSON files.

This command intentionally does not load a model, a dataset, or perform GPU
scoring. It validates every cache first, stages all derived files in a temporary
directory, and only replaces the existing statistics after the full collection
has succeeded.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any


MODEL_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class CacheAnalysis:
    cache_path: Path
    model_path: str
    dataset: str
    split: str
    fingerprint: str
    model_slug: str
    entries: tuple[tuple[str, float], ...]

    @property
    def stem(self) -> str:
        return f"{self.model_slug}_{self.fingerprint[:16]}"

    @property
    def log_likelihoods(self) -> tuple[float, ...]:
        return tuple(-nll for _, nll in self.entries)


def _model_slug(model_path: str) -> str:
    slug = MODEL_SLUG_PATTERN.sub("_", Path(model_path).name).strip("._")
    return slug or "model"


def _require_string(mapping: dict[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: '{key}' must be a non-empty string.")
    return value


def load_cache(path: Path) -> CacheAnalysis:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{path}: cache root must be an object.")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: missing metadata object.")
    model = metadata.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{path}: missing metadata.model object.")

    model_path = _require_string(model, "path", str(path))
    dataset = _require_string(metadata, "dataset", str(path))
    split = _require_string(metadata, "split", str(path))
    fingerprint = _require_string(payload, "fingerprint", str(path))
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: 'entries' must be a non-empty list.")

    parsed_entries: list[tuple[str, float]] = []
    seen_keys: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {index} must be an object.")
        key = _require_string(entry, "key", f"{path}: entry {index}")
        if key in seen_keys:
            raise ValueError(f"{path}: duplicate candidate key at entry {index}: {key!r}")
        seen_keys.add(key)
        nll = entry.get("mean_nll")
        if (isinstance(nll, bool) or not isinstance(nll, (int, float))
                or not math.isfinite(nll) or nll < 0):
            raise ValueError(
                f"{path}: entry {index} mean_nll must be a finite, nonnegative number.")
        parsed_entries.append((key, float(nll)))

    declared_count = metadata.get("candidate_count")
    if declared_count is not None and declared_count != len(parsed_entries):
        raise ValueError(
            f"{path}: metadata.candidate_count={declared_count} but entries={len(parsed_entries)}.")
    if len(parsed_entries) < 2:
        raise ValueError(f"{path}: at least two entries are required for KDE plotting.")

    log_likelihoods = [-nll for _, nll in parsed_entries]
    mean = sum(log_likelihoods) / len(log_likelihoods)
    variance = sum((value - mean) ** 2 for value in log_likelihoods) / len(log_likelihoods)
    if not variance or not math.isfinite(variance):
        raise ValueError(f"{path}: log-likelihood variance must be finite and nonzero.")

    return CacheAnalysis(
        cache_path=path,
        model_path=model_path,
        dataset=dataset,
        split=split,
        fingerprint=fingerprint,
        model_slug=_model_slug(model_path),
        entries=tuple(parsed_entries),
    )


def _write_csv(path: Path, analysis: CacheAnalysis) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("candidate_key", "mean_nll", "mean_log_likelihood"))
        for key, nll in analysis.entries:
            writer.writerow((key, nll, -nll))


def _summary(analysis: CacheAnalysis) -> dict[str, Any]:
    values = analysis.log_likelihoods
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "model": analysis.model_path,
        "dataset": analysis.dataset,
        "split": analysis.split,
        "fingerprint": analysis.fingerprint,
        "cache_path": str(analysis.cache_path),
        "candidate_count": len(analysis.entries),
        "mean_log_likelihood": mean,
        "std_log_likelihood": math.sqrt(variance),
        "min_log_likelihood": min(values),
        "max_log_likelihood": max(values),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def collect(cache_dir: Path, stats_dir: Path) -> dict[str, Any]:
    cache_paths = sorted(cache_dir.rglob("*.json"))
    if not cache_paths:
        raise ValueError(f"No prior-cache JSON files found under {cache_dir}.")

    analyses = [load_cache(path) for path in cache_paths]
    stems: set[tuple[str, str, str]] = set()
    for analysis in analyses:
        identity = (analysis.dataset, analysis.split, analysis.stem)
        if identity in stems:
            raise ValueError(f"Duplicate statistics target for {identity}.")
        stems.add(identity)

    stats_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".prior-stats-staging-", dir=stats_dir.parent))
    manifest_entries: list[dict[str, Any]] = []
    staged_outputs: list[tuple[Path, Path]] = []
    try:
        for analysis in analyses:
            relative_dir = Path(analysis.dataset) / analysis.split
            csv_relative = relative_dir / f"{analysis.stem}.csv"
            summary_relative = relative_dir / f"{analysis.stem}.summary.json"
            staged_csv = staging_dir / csv_relative
            staged_summary = staging_dir / summary_relative
            _write_csv(staged_csv, analysis)
            summary = _summary(analysis)
            _write_json(staged_summary, summary)
            staged_outputs.extend((
                (staged_csv, stats_dir / csv_relative),
                (staged_summary, stats_dir / summary_relative),
            ))
            manifest_entries.append({
                "cache_path": str(analysis.cache_path),
                "model": analysis.model_path,
                "dataset": analysis.dataset,
                "split": analysis.split,
                "fingerprint": analysis.fingerprint,
                "candidate_count": len(analysis.entries),
                "csv": str(stats_dir / csv_relative),
                "summary": str(stats_dir / summary_relative),
            })

        for staged_path, target_path in staged_outputs:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_path, target_path)

        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "cache_dir": str(cache_dir),
            "stats_dir": str(stats_dir),
            "cache_count": len(analyses),
            "candidate_count": sum(len(item.entries) for item in analyses),
            "caches": sorted(
                manifest_entries,
                key=lambda item: (item["dataset"], item["model"], item["fingerprint"]),
            ),
        }
        _write_json(stats_dir / "collection_manifest.json", manifest)
        return manifest
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--stats-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.stats_dir = args.stats_dir.expanduser().resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = collect(args.cache_dir, args.stats_dir)
    except (OSError, ValueError) as exc:
        print(f"[prior-statistics] {exc}", file=sys.stderr)
        return 1
    print(
        f"[prior-statistics] caches={manifest['cache_count']} "
        f"candidates={manifest['candidate_count']} stats={manifest['stats_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
