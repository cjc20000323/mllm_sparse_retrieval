"""Load independent open-domain examples for dataset-image rerank priors."""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path, PureWindowsPath
import re
from typing import Any


PRIOR_SOURCE_EVALUATION = "evaluation"
PRIOR_SOURCE_AUTO = "auto"
PRIOR_SOURCE_LAION = "laion"
PRIOR_SOURCE_DATACOMP = "datacomp"
PRIOR_SOURCE_UNIFIED = "unified"
PRIOR_SOURCE_INFOSEEK = "infoseek"
OPEN_DOMAIN_PRIOR_SOURCES = (
    PRIOR_SOURCE_LAION,
    PRIOR_SOURCE_DATACOMP,
    PRIOR_SOURCE_UNIFIED,
    PRIOR_SOURCE_INFOSEEK,
)
PRIOR_SOURCE_CHOICES = (
    PRIOR_SOURCE_EVALUATION,
    PRIOR_SOURCE_AUTO,
    *OPEN_DOMAIN_PRIOR_SOURCES,
)

SOURCE_DISPLAY_NAMES = {
    PRIOR_SOURCE_LAION: "LAION-115M",
    PRIOR_SOURCE_DATACOMP: "DataComp-12M",
    PRIOR_SOURCE_UNIFIED: "Unified-ImageText-2000",
    PRIOR_SOURCE_INFOSEEK: "InfoSeek-MBEIR-test-1000",
}

SOURCE_DIRECTORY_NAMES = {
    PRIOR_SOURCE_LAION: "LAION-115M",
    PRIOR_SOURCE_DATACOMP: "DataComp-12M",
    PRIOR_SOURCE_UNIFIED: "Unified-ImageText-2000",
    PRIOR_SOURCE_INFOSEEK: "InfoSeek_MBEIR_test_1000",
}

SOURCE_MANIFEST_NAMES = {
    PRIOR_SOURCE_LAION: "pairs.jsonl",
    PRIOR_SOURCE_DATACOMP: "pairs.jsonl",
    PRIOR_SOURCE_UNIFIED: "data.jsonl",
    PRIOR_SOURCE_INFOSEEK: "queries.jsonl",
}


def allowed_open_domain_sources(
    task_type: str,
    query_type: str,
) -> tuple[str, ...]:
    if task_type == "ir" and query_type == "image":
        return (
            PRIOR_SOURCE_LAION,
            PRIOR_SOURCE_DATACOMP,
            PRIOR_SOURCE_UNIFIED,
        )
    if task_type == "it2t":
        return (PRIOR_SOURCE_INFOSEEK,)
    return ()


def resolve_prior_source(
    source: str,
    *,
    task_type: str,
    query_type: str,
) -> str:
    source = source.lower()
    if source == PRIOR_SOURCE_EVALUATION:
        return source
    allowed = allowed_open_domain_sources(task_type, query_type)
    if not allowed:
        raise ValueError(
            "Open-domain image priors support only Flickr/COCO image-to-text "
            "and ReMUQ/LLaVA image-text-to-text retrieval"
        )
    if source == PRIOR_SOURCE_AUTO:
        return (
            PRIOR_SOURCE_UNIFIED
            if task_type == "ir"
            else PRIOR_SOURCE_INFOSEEK
        )
    if source not in OPEN_DOMAIN_PRIOR_SOURCES:
        raise ValueError(f"Unsupported rerank prior source: {source!r}")
    if source not in allowed:
        raise ValueError(
            f"Rerank prior source {source!r} is incompatible with "
            f"{task_type}/{query_type}; allowed sources: {', '.join(allowed)}"
        )
    return source


def default_prior_source_root(
    source: str,
    data_root: str | Path,
) -> Path:
    if source == PRIOR_SOURCE_EVALUATION:
        raise ValueError("Evaluation prior source has no separate data root")
    if source not in OPEN_DOMAIN_PRIOR_SOURCES:
        raise ValueError(f"Unsupported rerank prior source: {source!r}")
    return (
        Path(data_root).expanduser().resolve()
        / "data"
        / SOURCE_DIRECTORY_NAMES[source]
    )


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "source"


def source_path_label(
    source: str,
    root: str | Path,
    limit: int,
) -> str:
    normalized = str(Path(root).expanduser().resolve())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return (
        f"prior-{_safe_component(source)}-n{limit}-{digest}"
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_manifest(source: str, root: Path) -> Path:
    if root.is_file():
        return root.resolve()
    if not root.is_dir():
        raise ValueError(f"Rerank prior source root does not exist: {root}")
    name = SOURCE_MANIFEST_NAMES[source]
    candidates = sorted(
        (path for path in root.rglob(name) if path.is_file()),
        key=lambda path: (len(path.parts), path.as_posix()),
    )
    if not candidates:
        raise ValueError(
            f"Could not find {name!r} under rerank prior source root {root}"
        )
    if len(candidates) > 1:
        listed = ", ".join(str(path) for path in candidates[:5])
        raise ValueError(
            f"Found multiple {name!r} manifests under {root}: {listed}; "
            "set --rerank-prior-source-root to the intended dataset directory"
        )
    return candidates[0].resolve()


def _basename(value: str) -> str:
    return (
        PureWindowsPath(value).name
        if "\\" in value
        else Path(value).name
    )


def _resolve_image(
    raw_value: str,
    *,
    root: Path,
    manifest: Path,
) -> Path:
    raw = Path(raw_value).expanduser()
    bases = (manifest.parent, root)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(base / raw for base in bases)
    basename = _basename(raw_value)
    if basename:
        candidates.extend(
            (
                manifest.parent / "images" / basename,
                root / "images" / basename,
            )
        )
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(
        f"Prior source image does not exist: {raw_value!r} "
        f"(manifest={manifest}, root={root})"
    )


def _record_fields(
    row: dict[str, Any],
    *,
    source: str,
    require_text: bool,
) -> tuple[str, str, str | None] | None:
    identifier = row.get("qid") or row.get("id") or row.get("uid") or row.get(
        "source_id"
    )
    image_value = None
    if source == PRIOR_SOURCE_INFOSEEK:
        image_value = row.get("query_image_file") or row.get("query_img_path")
    elif source == PRIOR_SOURCE_UNIFIED:
        image_value = row.get("image")
    else:
        image_value = row.get("image_path") or row.get("image")
    text_value = row.get("query_txt") or row.get("caption") or row.get("text")
    if identifier is None or not str(identifier).strip():
        return None
    if not isinstance(image_value, str) or not image_value.strip():
        return None
    if require_text and (
        not isinstance(text_value, str) or not text_value.strip()
    ):
        return None
    return (
        str(identifier).strip(),
        image_value.strip(),
        text_value.strip() if isinstance(text_value, str) else None,
    )


def load_open_domain_prior_source(
    *,
    source: str,
    root: str | Path,
    limit: int,
    seed: int,
    task_type: str,
    query_type: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = resolve_prior_source(
        source,
        task_type=task_type,
        query_type=query_type,
    )
    if source == PRIOR_SOURCE_EVALUATION:
        raise ValueError("Evaluation source must use the existing dataset loader")
    if type(limit) is not int or limit < 1:
        raise ValueError("Rerank prior source limit must be a positive integer")
    if type(seed) is not int:
        raise ValueError("Rerank prior source seed must be an integer")
    if root is None:
        raise ValueError("Rerank prior source root must be provided")
    root = Path(root).expanduser().resolve()
    manifest = _find_manifest(source, root)
    require_text = task_type == "it2t"
    available_count = 0
    invalid_records = 0
    seen_ids: set[str] = set()
    selected_heap: list[
        tuple[bytes, str, str, str, str | None]
    ] = []

    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid prior source JSON at {manifest}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Prior source row at {manifest}:{line_number} is not an object"
                )
            fields = _record_fields(
                row,
                source=source,
                require_text=require_text,
            )
            if fields is None:
                invalid_records += 1
                continue
            identifier, image_value, text = fields
            if identifier in seen_ids:
                continue
            seen_ids.add(identifier)
            available_count += 1
            rank = hashlib.sha256(
                f"{seed}\0{identifier}".encode("utf-8")
            ).digest()
            entry = (rank, identifier, image_value, text or "", str(line_number))
            if len(selected_heap) < limit:
                heapq.heappush(selected_heap, entry)
            elif entry[:2] < selected_heap[0][:2]:
                heapq.heapreplace(selected_heap, entry)

    if available_count < limit:
        raise ValueError(
            f"Rerank prior source {source!r} has only {available_count} valid "
            f"records under {root}; requested {limit}"
        )

    selected = sorted(selected_heap, key=lambda item: (item[0], item[1]))
    pool: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []
    image_hashes: set[str] = set()
    for _, identifier, image_value, text, line_number in selected:
        image_path = _resolve_image(
            image_value,
            root=root,
            manifest=manifest,
        )
        image_sha256 = _file_sha256(image_path)
        image_hashes.add(image_sha256)
        record = {
            "id": f"{source}:{identifier}",
            "native_id": identifier,
            "image": str(image_path),
            "text": text if require_text else None,
        }
        pool.append(record)
        manifest_record = {
            "id": record["id"],
            "source_line": int(line_number),
            "source_image": image_value,
            "local_image": str(image_path),
            "image_sha256": image_sha256,
        }
        if require_text:
            manifest_record["text_sha256"] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()
        manifest_records.append(manifest_record)

    manifest_sha256 = _file_sha256(manifest)
    selected_ids_sha256 = hashlib.sha256(
        "\n".join(record["id"] for record in pool).encode("utf-8")
    ).hexdigest()
    report = {
        "mode": "open_domain",
        "source": source,
        "display_name": SOURCE_DISPLAY_NAMES[source],
        "root": str(root),
        "manifest": {
            "path": str(manifest),
            "size": manifest.stat().st_size,
            "sha256": manifest_sha256,
        },
        "requested_count": limit,
        "available_count": available_count,
        "selected_count": len(pool),
        "invalid_records": invalid_records,
        "sampling": {
            "method": "sha256_seed_rank_without_replacement_v1",
            "seed": seed,
            "scope": "source_record_id",
            "selected_ids_sha256": selected_ids_sha256,
        },
        "unique_image_count": len(image_hashes),
        "duplicate_image_record_count": len(pool) - len(image_hashes),
        "records": manifest_records,
    }
    return pool, report


def evaluation_source_report(
    *,
    dataset: str,
    task_type: str,
    query_type: str,
) -> dict[str, Any]:
    return {
        "mode": "evaluation",
        "source": PRIOR_SOURCE_EVALUATION,
        "dataset": dataset,
        "task_type": task_type,
        "query_type": query_type,
    }
