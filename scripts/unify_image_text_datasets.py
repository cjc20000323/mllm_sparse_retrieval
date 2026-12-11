#!/usr/bin/env python
"""Unify validated DataComp and LAION image-text subsets."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid
from typing import Any
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError


SCHEMA_VERSION = "image_text_pair_v1"
TOOL_VERSION = "1.0"
IMAGE_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tiff",
}
SAFE_IDENTIFIER = re.compile(r"[^A-Za-z0-9_.-]+")


class UnificationError(ValueError):
    """A source record or output layout is invalid."""


@dataclass(frozen=True)
class SourceSpec:
    name: str
    variant: str
    prefix: str
    root: Path


@dataclass(frozen=True)
class UnifiedCandidate:
    record: dict[str, Any]
    source_image: Path
    output_name: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            json.dump(record, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise UnificationError(
                    f"Corrupt JSONL record at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise UnificationError(
                    f"JSONL record at {path}:{line_number} is not an object"
                )
            records.append(value)
    return records


def fully_unescape(value: str) -> str:
    for _ in range(5):
        decoded = html.unescape(value)
        if decoded == value:
            return decoded
        value = decoded
    return value


def safe_identifier(value: str) -> str:
    result = SAFE_IDENTIFIER.sub("_", value).strip("._")
    if not result:
        raise UnificationError("Source UID cannot be converted to a safe filename")
    return result


def resolve_source_image(root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise UnificationError("image_path is missing or empty")
    image_path = Path(raw_path).expanduser().resolve()
    images_root = (root / "images").resolve()
    if not image_path.is_relative_to(images_root):
        raise UnificationError(
            f"Image path escapes source images directory: {image_path}"
        )
    if not image_path.is_file():
        raise UnificationError(f"Source image does not exist: {image_path}")
    return image_path


def normalize_url(record: dict[str, Any]) -> str:
    raw = record.get("image_url") or record.get("source_url")
    if not isinstance(raw, str) or not raw.strip():
        raise UnificationError("Image URL is missing or empty")
    value = fully_unescape(raw).strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise UnificationError(f"Image URL is not HTTP(S): {value}")
    return value


def validate_source_record(
    source: SourceSpec,
    source_record: dict[str, Any],
    *,
    manifest_index: int,
    global_index: int,
) -> UnifiedCandidate:
    caption = source_record.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        raise UnificationError(
            f"{source.name} record {manifest_index} has an empty caption"
        )
    source_id = source_record.get("uid")
    if not isinstance(source_id, str) or not source_id.strip():
        raise UnificationError(
            f"{source.name} record {manifest_index} has no UID"
        )
    source_id = source_id.strip()
    source_image = resolve_source_image(
        source.root,
        source_record.get("image_path"),
    )
    expected_sha256 = source_record.get("sha256")
    if (
        not isinstance(expected_sha256, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None
    ):
        raise UnificationError(
            f"{source.name} record {manifest_index} has invalid SHA-256"
        )
    actual_sha256 = file_sha256(source_image)
    if actual_sha256 != expected_sha256.lower():
        raise UnificationError(
            f"{source.name} record {manifest_index} image hash mismatch: "
            f"expected={expected_sha256.lower()}, actual={actual_sha256}"
        )
    expected_bytes = source_record.get("bytes")
    actual_bytes = source_image.stat().st_size
    if type(expected_bytes) is not int or expected_bytes != actual_bytes:
        raise UnificationError(
            f"{source.name} record {manifest_index} byte count mismatch"
        )
    try:
        with Image.open(source_image) as image:
            image.verify()
        with Image.open(source_image) as image:
            image_format = str(image.format or "").upper()
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnificationError(
            f"{source.name} record {manifest_index} image is unreadable: {exc}"
        ) from exc
    if image_format not in IMAGE_EXTENSIONS:
        raise UnificationError(
            f"{source.name} record {manifest_index} has unsupported "
            f"image format {image_format}"
        )
    recorded_format = source_record.get("format")
    if (
        not isinstance(recorded_format, str)
        or recorded_format.lower() != image_format.lower()
    ):
        raise UnificationError(
            f"{source.name} record {manifest_index} format mismatch"
        )
    if source_record.get("width") != width or source_record.get("height") != height:
        raise UnificationError(
            f"{source.name} record {manifest_index} dimensions mismatch"
        )
    image_url = normalize_url(source_record)
    output_name = (
        f"{source.prefix}_{safe_identifier(source_id)}"
        f"{IMAGE_EXTENSIONS[image_format]}"
    )
    unified_id = f"{source.prefix}:{source_id}"
    return UnifiedCandidate(
        record={
            "schema_version": SCHEMA_VERSION,
            "global_index": global_index,
            "id": unified_id,
            "source_dataset": source.name,
            "source_variant": source.variant,
            "source_id": source_id,
            "caption": caption.strip(),
            "image": f"images/{output_name}",
            "image_sha256": actual_sha256,
            "image_size_bytes": actual_bytes,
            "width": width,
            "height": height,
            "image_format": image_format.lower(),
            "image_url": image_url,
            "provenance": {
                "manifest": str((source.root / "pairs.jsonl").resolve()),
                "manifest_index": manifest_index,
                "original_image_path": str(source_image),
                "source_record": source_record,
            },
        },
        source_image=source_image,
        output_name=output_name,
    )


def directory_fingerprint(root: Path) -> dict[str, Any]:
    files = sorted(
        path for path in root.rglob("*") if path.is_file()
    )
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for path in files:
        size = path.stat().st_size
        total_bytes += size
        entries.append({
            "path": path.relative_to(root).as_posix(),
            "size": size,
            "sha256": file_sha256(path),
        })
    payload = json.dumps(
        entries,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "fingerprint": hashlib.sha256(payload).hexdigest(),
    }


def load_source(source: SourceSpec) -> tuple[list[UnifiedCandidate], dict[str, Any]]:
    if not source.root.is_dir():
        raise UnificationError(f"Source directory does not exist: {source.root}")
    pairs_path = source.root / "pairs.jsonl"
    summary_path = source.root / "summary.json"
    images_root = source.root / "images"
    for path in (pairs_path, summary_path, images_root):
        if not path.exists():
            raise UnificationError(f"Missing source artifact: {path}")
    records = read_jsonl(pairs_path)
    if not records:
        raise UnificationError(f"Source manifest is empty: {pairs_path}")
    source_ids: set[str] = set()
    candidates = [
        validate_source_record(
            source,
            record,
            manifest_index=index,
            global_index=0,
        )
        for index, record in enumerate(records)
    ]
    for candidate in candidates:
        source_id = str(candidate.record["source_id"])
        if source_id in source_ids:
            raise UnificationError(
                f"Duplicate source UID in {source.name}: {source_id}"
            )
        source_ids.add(source_id)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return candidates, {
        "name": source.name,
        "variant": source.variant,
        "root": str(source.root),
        "records": len(candidates),
        "pairs_sha256": file_sha256(pairs_path),
        "summary": summary,
    }


def duplicate_report(
    candidates: list[UnifiedCandidate],
    sources: list[SourceSpec],
) -> dict[str, Any]:
    by_source: dict[str, list[UnifiedCandidate]] = {
        source.name: [] for source in sources
    }
    for candidate in candidates:
        by_source[str(candidate.record["source_dataset"])].append(candidate)
    result: dict[str, Any] = {}
    for name, items in by_source.items():
        hashes = [str(item.record["image_sha256"]) for item in items]
        captions = [str(item.record["caption"]) for item in items]
        hash_duplicates = sum(count - 1 for count in Counter(hashes).values())
        caption_duplicates = sum(
            count - 1 for count in Counter(captions).values()
        )
        result[name] = {
            "duplicate_image_hash_records": hash_duplicates,
            "duplicate_caption_records": caption_duplicates,
        }
    first, second = sources
    first_hashes = {
        str(item.record["image_sha256"])
        for item in by_source[first.name]
    }
    second_hashes = {
        str(item.record["image_sha256"])
        for item in by_source[second.name]
    }
    first_captions = {
        str(item.record["caption"])
        for item in by_source[first.name]
    }
    second_captions = {
        str(item.record["caption"])
        for item in by_source[second.name]
    }
    result["cross_source"] = {
        "image_hash_overlap": len(first_hashes & second_hashes),
        "caption_overlap": len(first_captions & second_captions),
        "records_deduplicated": 0,
    }
    return result


def copy_candidate(candidate: UnifiedCandidate, images_dir: Path) -> None:
    destination = images_dir / candidate.output_name
    if destination.exists():
        raise UnificationError(f"Duplicate output image: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".copy-",
        suffix=".part",
        dir=images_dir,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(candidate.source_image, temporary)
        copied_sha256 = file_sha256(temporary)
        if copied_sha256 != candidate.record["image_sha256"]:
            raise UnificationError(
                f"Copied image hash mismatch for {candidate.source_image}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_readme(path: Path, *, source_results: list[dict[str, Any]]) -> None:
    source_lines = "\n".join(
        f"- `{item['name']}` / `{item['variant']}`: {item['records']} records"
        for item in source_results
    )
    content = f"""# Unified Image-Text Dataset

This directory contains {sum(item['records'] for item in source_results)} image-text pairs
from the following preserved source datasets:

{source_lines}

## Files

- `data.jsonl`: one UTF-8 JSON object per image-text pair.
- `images/`: original image bytes copied from the source subset.
- `metadata.json`: provenance, counts, duplicate report, and source fingerprints.
- `checksums.sha256`: integrity hashes for all delivered data files.

## Record schema

Schema version: `{SCHEMA_VERSION}`.

- `id`: globally unique ID prefixed by source.
- `source_dataset` and `source_variant`: source identity.
- `source_id`: original source UID.
- `caption`: text used for retrieval or training.
- `image`: image path relative to this directory.
- `image_sha256`, `image_size_bytes`, `width`, `height`, `image_format`:
  verified image properties.
- `image_url`: normalized HTTP(S) source URL.
- `provenance`: source manifest, original image path, and the complete original
  manifest record.

## Loading example

```python
import json
from pathlib import Path
from PIL import Image

root = Path(__file__).parent
records = [json.loads(line) for line in (root / "data.jsonl").read_text(
    encoding="utf-8"
).splitlines() if line]

for record in records:
    with Image.open(root / record["image"]) as image:
        pixels = image.convert("RGB")
    caption = record["caption"]
```
"""
    path.write_text(content, encoding="utf-8", newline="\n")


def write_checksums(
    root: Path,
    *,
    image_names: list[str],
    extra_files: list[str],
) -> Path:
    path = root / "checksums.sha256"
    relative_files = sorted(extra_files + [
        f"images/{name}" for name in image_names
    ])
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for relative in relative_files:
            handle.write(f"{file_sha256(root / relative)}  {relative}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return path


def verify_unified_output(
    root: Path,
    *,
    expected_count: int,
) -> dict[str, Any]:
    records = read_jsonl(root / "data.jsonl")
    if len(records) != expected_count:
        raise UnificationError(
            f"Unified manifest has {len(records)} records; expected {expected_count}"
        )
    ids = [record.get("id") for record in records]
    if len(set(ids)) != len(ids):
        raise UnificationError("Unified IDs are not globally unique")
    expected_images: set[Path] = set()
    total_bytes = 0
    for record in records:
        relative = record.get("image")
        if not isinstance(relative, str):
            raise UnificationError("Unified record has invalid image path")
        image_path = (root / relative).resolve()
        images_root = (root / "images").resolve()
        if not image_path.is_relative_to(images_root) or not image_path.is_file():
            raise UnificationError(f"Unified image is missing: {image_path}")
        expected_images.add(image_path)
        if file_sha256(image_path) != record.get("image_sha256"):
            raise UnificationError(f"Unified image hash mismatch: {image_path}")
        if image_path.stat().st_size != record.get("image_size_bytes"):
            raise UnificationError(f"Unified image size mismatch: {image_path}")
        with Image.open(image_path) as image:
            image.verify()
        total_bytes += image_path.stat().st_size
    actual_images = {
        path.resolve()
        for path in (root / "images").iterdir()
        if path.is_file()
    }
    if actual_images != expected_images:
        raise UnificationError("Unified images contain unlisted or missing files")
    return {
        "record_count": len(records),
        "image_count": len(actual_images),
        "image_total_bytes": total_bytes,
    }


def source_specs(args: argparse.Namespace) -> list[SourceSpec]:
    return [
        SourceSpec(
            name="datacomp_12m",
            variant="1000_original",
            prefix="datacomp",
            root=args.datacomp_root.expanduser().resolve(),
        ),
        SourceSpec(
            name="laion_115m",
            variant="1000_filtered_web_caption",
            prefix="laion",
            root=args.laion_root.expanduser().resolve(),
        ),
    ]


def ensure_safe_layout(
    sources: list[SourceSpec],
    output: Path,
) -> None:
    resolved_output = output.expanduser().resolve()
    if resolved_output.exists():
        raise UnificationError(f"Output directory already exists: {resolved_output}")
    for source in sources:
        if resolved_output.is_relative_to(source.root):
            raise UnificationError(
                f"Output must not be inside source directory {source.root}"
            )
        if source.root.is_relative_to(resolved_output):
            raise UnificationError(
                f"Source directory {source.root} must not be inside output"
            )


def run_unification(args: argparse.Namespace) -> dict[str, Any]:
    sources = source_specs(args)
    output = args.output_dir.expanduser().resolve()
    ensure_safe_layout(sources, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(
        output.name + f".staging-{uuid.uuid4().hex}"
    )
    if staging.exists():
        raise UnificationError(f"Staging path already exists: {staging}")

    before = {
        source.name: directory_fingerprint(source.root)
        for source in sources
    }
    candidates: list[UnifiedCandidate] = []
    source_results: list[dict[str, Any]] = []
    for source in sources:
        source_candidates, source_result = load_source(source)
        candidates.extend(source_candidates)
        source_result["fingerprint_before"] = before[source.name]
        source_results.append(source_result)

    seen_ids: set[str] = set()
    seen_outputs: set[str] = set()
    for global_index, candidate in enumerate(candidates, 1):
        local_index = int(candidate.record["global_index"])
        if local_index != 0:
            raise UnificationError("Internal global index initialization error")
        candidate.record["global_index"] = global_index
        unified_id = str(candidate.record["id"])
        if unified_id in seen_ids:
            raise UnificationError(f"Duplicate unified ID: {unified_id}")
        if candidate.output_name in seen_outputs:
            raise UnificationError(
                f"Duplicate output filename: {candidate.output_name}"
            )
        seen_ids.add(unified_id)
        seen_outputs.add(candidate.output_name)

    staging.mkdir(parents=True)
    images_dir = staging / "images"
    images_dir.mkdir()
    try:
        for index, candidate in enumerate(candidates, 1):
            copy_candidate(candidate, images_dir)
            if index % 250 == 0 or index == len(candidates):
                print(
                    f"[copy] {index}/{len(candidates)} images",
                    flush=True,
                )

        unified_records = [candidate.record for candidate in candidates]
        atomic_write_jsonl(staging / "data.jsonl", unified_records)
        write_readme(staging / "README.md", source_results=source_results)
        preliminary = verify_unified_output(
            staging,
            expected_count=len(candidates),
        )

        after = {
            source.name: directory_fingerprint(source.root)
            for source in sources
        }
        for source_result in source_results:
            source_result["fingerprint_after"] = after[str(source_result["name"])]
            if (
                source_result["fingerprint_before"]
                != source_result["fingerprint_after"]
            ):
                raise UnificationError(
                    f"Source directory changed during unification: "
                    f"{source_result['root']}"
                )

        data_jsonl_sha256 = file_sha256(staging / "data.jsonl")
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "tool_version": TOOL_VERSION,
            "created_at": utc_now(),
            "record_count": len(candidates),
            "image_count": preliminary["image_count"],
            "image_total_bytes": preliminary["image_total_bytes"],
            "data_jsonl_sha256": data_jsonl_sha256,
            "checksums": "checksums.sha256",
            "sources": source_results,
            "duplicates": duplicate_report(candidates, sources),
        }
        atomic_write_json(staging / "metadata.json", metadata)
        write_checksums(
            staging,
            image_names=[candidate.output_name for candidate in candidates],
            extra_files=["data.jsonl", "metadata.json", "README.md"],
        )
        final_verification = verify_unified_output(
            staging,
            expected_count=len(candidates),
        )
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    result = {
        "output_dir": str(output),
        "record_count": len(candidates),
        "image_count": final_verification["image_count"],
        "image_total_bytes": final_verification["image_total_bytes"],
        "sources": [
            {
                "name": item["name"],
                "variant": item["variant"],
                "records": item["records"],
                "fingerprint_unchanged": (
                    item["fingerprint_before"] == item["fingerprint_after"]
                ),
            }
            for item in source_results
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unify DataComp and LAION image-text subsets."
    )
    parser.add_argument("--datacomp-root", type=Path, required=True)
    parser.add_argument("--laion-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_unification(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
