#!/usr/bin/env python
"""Summarize candidate frequencies in saved ReMUQ multiview run files."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
from typing import Any, Mapping, Sequence
import uuid


SCHEMA_VERSION = 1
STAGE_FILES = {
    "stage1": "stage1_run.json",
    "stage2": "stage2_run.json",
}


class AnalysisError(ValueError):
    """The run inputs cannot be analyzed safely."""


def _normalise_id(value: Any, label: str) -> str:
    if value is None:
        raise AnalysisError(f"Missing {label}")
    identifier = str(value).strip()
    if not identifier:
        raise AnalysisError(f"Empty {label}")
    return identifier


def _candidate_ids_from_scores(value: Any, *, query_id: str) -> list[str]:
    if isinstance(value, Mapping):
        if "docs" in value:
            value = value["docs"]
        if isinstance(value, Mapping):
            return [
                _normalise_id(candidate_id, "candidate ID")
                for candidate_id in value
            ]
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        candidates = []
        for row in value:
            if isinstance(row, Mapping):
                candidate_id = row.get(
                    "docid",
                    row.get(
                        "doc_id",
                        row.get("corpus_id", row.get("corpus-id")),
                    ),
                )
            else:
                candidate_id = row
            candidates.append(
                _normalise_id(candidate_id, f"candidate ID for query {query_id}")
            )
        return candidates
    raise AnalysisError(
        f"Query {query_id!r} must map to candidate IDs or score records"
    )


def parse_run_payload(payload: Any) -> dict[str, list[str]]:
    if isinstance(payload, Mapping) and "run" in payload:
        payload = payload["run"]
    if isinstance(payload, Mapping):
        run: dict[str, list[str]] = {}
        for raw_query_id, value in payload.items():
            query_id = _normalise_id(raw_query_id, "query ID")
            if query_id in run:
                raise AnalysisError(f"Duplicate query ID: {query_id}")
            run[query_id] = _candidate_ids_from_scores(
                value,
                query_id=query_id,
            )
        return run
    if isinstance(payload, Sequence) and not isinstance(
        payload,
        (str, bytes, bytearray),
    ):
        run: dict[str, list[str]] = {}
        for row in payload:
            if not isinstance(row, Mapping):
                raise AnalysisError("Run record-list entries must be objects")
            query_id = _normalise_id(
                row.get("qid", row.get("query_id", row.get("query-id"))),
                "query ID",
            )
            candidate_id = _normalise_id(
                row.get(
                    "docid",
                    row.get(
                        "doc_id",
                        row.get("corpus_id", row.get("corpus-id")),
                    ),
                ),
                "candidate ID",
            )
            run.setdefault(query_id, []).append(candidate_id)
        return run
    raise AnalysisError(
        "Run JSON must be a query mapping, a {'run': ...} wrapper, "
        "or a record list"
    )


def read_run(path: Path) -> dict[str, list[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"Invalid JSON in {path}: {exc}") from exc
    run = parse_run_payload(payload)
    if not run:
        raise AnalysisError(f"Run contains no queries: {path}")
    for query_id, candidates in run.items():
        seen: set[str] = set()
        duplicates: set[str] = set()
        for candidate_id in candidates:
            if candidate_id in seen:
                duplicates.add(candidate_id)
            seen.add(candidate_id)
        if duplicates:
            examples = ", ".join(sorted(duplicates)[:5])
            raise AnalysisError(
                f"Query {query_id} contains duplicate candidates: {examples}"
            )
    return run


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float_summary(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {
            "min": 0,
            "median": 0.0,
            "mean": 0.0,
            "max": 0,
        }
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "mean": sum(values) / len(values),
        "max": max(values),
    }


def analyze_run(
    run: dict[str, list[str]],
    *,
    path: Path,
    stage: str,
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, int]]]:
    counts: Counter[str] = Counter()
    query_depths = []
    for candidates in run.values():
        query_depths.append(len(candidates))
        counts.update(candidates)
    total_occurrences = sum(counts.values())
    distinct_candidates = len(counts)
    average_occurrences = (
        total_occurrences / distinct_candidates
        if distinct_candidates
        else 0.0
    )
    average_candidates_per_query = (
        total_occurrences / len(run) if run else 0.0
    )
    frequencies = list(counts.values())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "source": {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "sha256": file_sha256(path),
        },
        "pipeline": {
            key: metadata.get(key)
            for key in (
                "dataset",
                "split",
                "stage1_depth",
                "stage2_depth",
                "retrieval_order",
                "stage2_scorer",
            )
            if key in metadata
        },
        "query_count": len(run),
        "total_candidate_occurrences": total_occurrences,
        "distinct_candidate_count": distinct_candidates,
        "average_occurrences_per_observed_candidate": average_occurrences,
        "average_candidates_per_query": average_candidates_per_query,
        "candidates_seen_in_one_query": sum(
            1 for value in frequencies if value == 1
        ),
        "query_depth": _float_summary(query_depths),
        "candidate_occurrences": _float_summary(frequencies),
        "count_definition": (
            "A candidate occurrence means the candidate ID appears in one "
            "query's candidate mapping; duplicates within a query are rejected."
        ),
        "average_definition": (
            "average_occurrences_per_observed_candidate = "
            "total_candidate_occurrences / distinct_candidate_count"
        ),
    }
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return summary, ranked


def write_candidate_counts(
    path: Path,
    ranked: list[tuple[str, int]],
    query_count: int,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ("rank", "candidate_id", "occurrence_count", "query_fraction")
        )
        for rank, (candidate_id, count) in enumerate(ranked, 1):
            writer.writerow(
                (
                    rank,
                    candidate_id,
                    count,
                    f"{count / query_count:.12g}",
                )
            )


def write_frequency_histogram(
    path: Path,
    ranked: list[tuple[str, int]],
) -> None:
    histogram = Counter(count for _, count in ranked)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "occurrence_count",
                "number_of_candidates",
                "reference_occurrences",
            )
        )
        for occurrence_count in sorted(histogram):
            number_of_candidates = histogram[occurrence_count]
            writer.writerow(
                (
                    occurrence_count,
                    number_of_candidates,
                    occurrence_count * number_of_candidates,
                )
            )


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def compare_stages(
    stage_runs: dict[str, dict[str, list[str]]],
) -> dict[str, Any] | None:
    if set(stage_runs) != {"stage1", "stage2"}:
        return None
    stage1 = {
        candidate
        for candidates in stage_runs["stage1"].values()
        for candidate in candidates
    }
    stage2 = {
        candidate
        for candidates in stage_runs["stage2"].values()
        for candidate in candidates
    }
    union = stage1 | stage2
    intersection = stage1 & stage2
    return {
        "schema_version": SCHEMA_VERSION,
        "stage1_distinct_candidate_count": len(stage1),
        "stage2_distinct_candidate_count": len(stage2),
        "intersection_count": len(intersection),
        "stage1_only_count": len(stage1 - stage2),
        "stage2_only_count": len(stage2 - stage1),
        "union_count": len(union),
        "jaccard_similarity": (
            len(intersection) / len(union) if union else 0.0
        ),
    }


def write_combined_counts(
    path: Path,
    stage_runs: dict[str, dict[str, list[str]]],
) -> None:
    counters = {}
    for stage, run in stage_runs.items():
        counter: Counter[str] = Counter()
        for candidates in run.values():
            counter.update(candidates)
        counters[stage] = counter
    all_candidates = set().union(
        *(set(counter) for counter in counters.values())
    )
    rows = [
        (
            candidate_id,
            counters["stage1"][candidate_id],
            counters["stage2"][candidate_id],
        )
        for candidate_id in all_candidates
    ]
    rows.sort(
        key=lambda row: (-(row[1] + row[2]), -(row[1]), row[0])
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "candidate_id",
                "stage1_count",
                "stage2_count",
                "combined_count",
            )
        )
        for candidate_id, stage1_count, stage2_count in rows:
            writer.writerow(
                (
                    candidate_id,
                    stage1_count,
                    stage2_count,
                    stage1_count + stage2_count,
                )
            )


def normalise_stages(values: list[str]) -> list[str]:
    if "both" in values:
        if len(values) != 1:
            raise AnalysisError("'--stages both' cannot be combined with stage names")
        return ["stage1", "stage2"]
    result = []
    for stage in values:
        if stage not in STAGE_FILES:
            raise AnalysisError(f"Unsupported stage: {stage}")
        if stage not in result:
            result.append(stage)
    return result


def write_outputs(
    result_dir: Path,
    output_dir: Path,
    stages: list[str],
    metadata: dict[str, Any],
    *,
    overwrite: bool,
) -> dict[str, Any]:
    result_resolved = result_dir.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved == result_resolved:
        raise AnalysisError("Output directory cannot be the run result directory")
    if output_resolved.exists() and not overwrite:
        raise AnalysisError(
            f"Output directory already exists: {output_resolved}; "
            "use --overwrite to replace it"
        )
    if output_resolved.exists() and not output_resolved.is_dir():
        raise AnalysisError(f"Output path is not a directory: {output_resolved}")
    if (
        output_resolved.exists()
        and overwrite
        and not (output_resolved / "analysis_manifest.json").is_file()
    ):
        raise AnalysisError(
            "Refusing to overwrite a directory that is not a previous "
            f"candidate-frequency output: {output_resolved}"
        )

    staging = output_resolved.with_name(
        output_resolved.name + f".staging-{uuid.uuid4().hex}"
    )
    staging.mkdir(parents=True)
    stage_runs: dict[str, dict[str, list[str]]] = {}
    summaries: dict[str, Any] = {}
    try:
        for stage in stages:
            path = result_dir / STAGE_FILES[stage]
            if not path.is_file():
                raise AnalysisError(f"Missing {stage} run file: {path}")
            run = read_run(path)
            summary, ranked = analyze_run(
                run,
                path=path,
                stage=stage,
                metadata=metadata,
            )
            stage_runs[stage] = run
            summaries[stage] = summary
            write_candidate_counts(
                staging / f"{stage}_candidate_counts.csv",
                ranked,
                summary["query_count"],
            )
            write_frequency_histogram(
                staging / f"{stage}_frequency_histogram.csv",
                ranked,
            )
            write_json(staging / f"{stage}_summary.json", summary)

        comparison = compare_stages(stage_runs)
        if comparison is not None:
            write_json(staging / "stage_comparison.json", comparison)
            write_combined_counts(
                staging / "combined_candidate_counts.csv",
                stage_runs,
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "result_dir": str(result_resolved),
            "stages": stages,
            "stage_summaries": summaries,
            "stage_comparison": comparison,
        }
        write_json(staging / "analysis_manifest.json", manifest)
        if output_resolved.exists():
            shutil.rmtree(output_resolved)
        os.replace(staging, output_resolved)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("stage1", "stage2", "both"),
        default=("both",),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.stages = normalise_stages(list(args.stages))
    except AnalysisError as exc:
        parser.error(str(exc))
    args.result_dir = args.result_dir.expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = (
            args.result_dir / "candidate_frequency_analysis"
        )
    else:
        args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata_path = args.result_dir / "pipeline_metadata.json"
    metadata = {}
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Invalid pipeline metadata: {exc}", flush=True)
            return 2
        if metadata.get("dataset") != "remuq":
            print(
                f"Expected a remuq result, found dataset={metadata.get('dataset')!r}",
                flush=True,
            )
            return 2
    try:
        manifest = write_outputs(
            args.result_dir,
            args.output_dir,
            args.stages,
            metadata,
            overwrite=args.overwrite,
        )
    except (OSError, AnalysisError) as exc:
        print(f"Candidate-frequency analysis failed: {exc}", flush=True)
        return 2
    for stage, summary in manifest["stage_summaries"].items():
        print(
            f"[{stage}] queries={summary['query_count']} "
            f"occurrences={summary['total_candidate_occurrences']} "
            f"distinct={summary['distinct_candidate_count']} "
            f"avg_per_distinct={summary['average_occurrences_per_observed_candidate']:.6f}"
        )
    print(f"Results: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
