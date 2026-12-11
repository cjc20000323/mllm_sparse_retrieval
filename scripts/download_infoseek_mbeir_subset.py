#!/usr/bin/env python
"""Download an image-enabled InfoSeek task 6 test subset from M-BEIR."""
from __future__ import annotations

import argparse
import bisect
import codecs
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from typing import Any, Callable, Iterable, Iterator
import uuid

from PIL import Image, UnidentifiedImageError
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


MBEIR_REVISION = "023f7cc5425e15e3c93f6146f7295c28eae767dc"
INFOSEEK_MIRROR_REVISION = "4510aa3b456b23f39564694e053e70492cc1de9f"
OVEN_MIRROR_REVISION = "88994735625f4ebf646eaf42096f7ba204880ac2"

MBEIR_BASE = (
    "https://huggingface.co/datasets/TIGER-Lab/M-BEIR/resolve/"
    f"{MBEIR_REVISION}"
)
INFOSEEK_MIRROR_BASE = (
    "https://huggingface.co/datasets/mteb/mbeir_infoseek_task6/resolve/"
    f"{INFOSEEK_MIRROR_REVISION}"
)
OVEN_MIRROR_BASE = (
    "https://huggingface.co/datasets/mteb/mbeir_oven_task6/resolve/"
    f"{OVEN_MIRROR_REVISION}"
)

QUERY_URL = (
    f"{MBEIR_BASE}/query/test/mbeir_infoseek_task6_test.jsonl"
)
QRELS_URL = (
    f"{MBEIR_BASE}/qrels/test/mbeir_infoseek_task6_test_qrels.txt"
)
INSTRUCTIONS_URL = f"{MBEIR_BASE}/instructions/query_instructions.tsv"
QUERY_IMAGE_PARQUET_URL = (
    f"{INFOSEEK_MIRROR_BASE}/query-00000-of-00001.parquet"
)
CANDIDATE_POOL_URLS = {
    "6": f"{INFOSEEK_MIRROR_BASE}/corpus-00000-of-00001.parquet",
    "5": f"{OVEN_MIRROR_BASE}/corpus-00000-of-00001.parquet",
}

TASK_ID = 6
TASK_NAME = "InfoSeek"
QUERY_MODALITY = "image,text"
CANDIDATE_MODALITY = "text"
TEST_SPLIT = "test"
MIN_FREE_BYTES = 512 * 1024 * 1024
# A Parquet row group is typically a few hundred KiB compressed. A 512 KiB
# read-ahead coalesces tiny PyArrow reads without pulling large unrelated gaps.
PARQUET_READ_AHEAD_BYTES = 512 * 1024
USER_AGENT = (
    "mllm-cross-modal-retrieval-infoseek-subset/2.0 "
    "(local research dataset preparation)"
)


class SubsetError(ValueError):
    """The InfoSeek subset cannot be constructed safely."""


LineSource = Callable[
    [str, dict[str, Any], float, int],
    Iterator[str],
]
QueryImageLoader = Callable[..., dict[str, "QueryImage"]]
CandidateLoader = Callable[..., dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class QueryImage:
    qid: str
    original_path: str
    mirror_path: str
    local_relative_path: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def size(self) -> int:
        return len(self.data)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_downloaded_bytes(
    statistics: dict[str, Any],
    url: str,
    count: int,
) -> None:
    bytes_by_url = statistics.setdefault("bytes_by_url", {})
    bytes_by_url[url] = bytes_by_url.get(url, 0) + count


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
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
                raise SubsetError(
                    f"Corrupt JSONL at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise SubsetError(
                    f"JSONL entry at {path}:{line_number} is not an object"
                )
            records.append(value)
    return records


def simple_session(retries: int) -> requests.Session:
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class RemoteParquetFile(io.RawIOBase):
    """Seekable HTTP Range file for PyArrow Parquet random access."""

    def __init__(
        self,
        url: str,
        statistics: dict[str, Any],
        timeout: float,
        retries: int,
    ) -> None:
        super().__init__()
        self.url = url
        self.statistics = statistics
        self.timeout = timeout
        self.session = simple_session(retries)
        self.position = 0
        self.cache_start = 0
        self.cache = b""
        self.name = url
        with self.session.head(
            url,
            allow_redirects=True,
            timeout=(timeout, timeout),
        ) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length is None:
                raise SubsetError(
                    f"Remote file has no Content-Length header: {url}"
                )
            self.size = int(content_length)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            base = 0
        elif whence == os.SEEK_CUR:
            base = self.position
        elif whence == os.SEEK_END:
            base = self.size
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.position = max(0, min(self.size, base + offset))
        return self.position

    def readinto(self, buffer: Any) -> int:
        if self.position >= self.size:
            return 0
        total_written = 0
        while total_written < len(buffer) and self.position < self.size:
            cache_end = self.cache_start + len(self.cache)
            if not (self.cache_start <= self.position < cache_end):
                remaining = len(buffer) - total_written
                end = min(
                    self.size,
                    self.position
                    + max(remaining, PARQUET_READ_AHEAD_BYTES),
                ) - 1
                with self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.position}-{end}"},
                    allow_redirects=True,
                    timeout=(self.timeout, self.timeout),
                ) as response:
                    response.raise_for_status()
                    if response.status_code != 206:
                        raise SubsetError(
                            f"HTTP Range is not supported for {self.url}; "
                            f"expected 206, got {response.status_code}"
                        )
                    data = response.content
                expected = end - self.position + 1
                if len(data) != expected:
                    raise SubsetError(
                        f"Short Range response for {self.url}: "
                        f"expected {expected} bytes, got {len(data)}"
                    )
                record_downloaded_bytes(self.statistics, self.url, len(data))
                self.cache_start = self.position
                self.cache = data
            data_start = self.position - self.cache_start
            available = len(self.cache) - data_start
            written = min(
                available,
                len(buffer) - total_written,
            )
            buffer[
                total_written:total_written + written
            ] = self.cache[data_start:data_start + written]
            total_written += written
            self.position += written
        return total_written

    def close(self) -> None:
        try:
            self.session.close()
        finally:
            super().close()


def iter_text_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    partial = ""
    for chunk in chunks:
        partial += decoder.decode(chunk)
        while "\n" in partial:
            line, partial = partial.split("\n", 1)
            yield line.rstrip("\r")
    partial += decoder.decode(b"", final=True)
    if partial:
        yield partial.rstrip("\r")


def iter_remote_lines(
    url: str,
    statistics: dict[str, Any],
    timeout: float,
    retries: int,
) -> Iterator[str]:
    session = simple_session(retries)
    with session.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=(timeout, timeout),
    ) as response:
        response.raise_for_status()

        def chunks() -> Iterator[bytes]:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    record_downloaded_bytes(statistics, url, len(chunk))
                    yield chunk

        yield from iter_text_lines(chunks())


def parse_query_line(line: str, line_number: int) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise SubsetError(
            f"Invalid query JSON at line {line_number}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise SubsetError(f"Query line {line_number} is not an object")
    qid = value.get("qid")
    if not isinstance(qid, str) or not qid:
        raise SubsetError(f"Query line {line_number} has no qid")
    if value.get("task_id") != TASK_ID:
        raise SubsetError(f"Query {qid} is not InfoSeek task {TASK_ID}")
    if not isinstance(value.get("query_txt"), str) or not value["query_txt"].strip():
        raise SubsetError(f"Query {qid} has empty text")
    if value.get("query_modality") != QUERY_MODALITY:
        raise SubsetError(f"Query {qid} has unexpected modality")
    image_path = value.get("query_img_path")
    if not isinstance(image_path, str) or not image_path:
        raise SubsetError(f"Query {qid} has no image path")
    for field in ("pos_cand_list", "neg_cand_list"):
        candidates = value.get(field)
        if not isinstance(candidates, list) or not all(
            isinstance(item, str) and ":" in item for item in candidates
        ):
            raise SubsetError(f"Query {qid} has invalid {field}")
    if not value["pos_cand_list"]:
        raise SubsetError(f"Query {qid} has no positive candidates")
    return value


def close_iterator(iterator: Iterator[str]) -> None:
    close = getattr(iterator, "close", None)
    if callable(close):
        close()


def select_queries(
    lines: Iterator[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    try:
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            query = parse_query_line(line, line_number)
            qid = str(query["qid"])
            if qid in seen_qids:
                raise SubsetError(f"Duplicate qid in query stream: {qid}")
            seen_qids.add(qid)
            queries.append(query)
            if len(queries) >= limit:
                break
    finally:
        close_iterator(lines)
    if len(queries) != limit:
        raise SubsetError(
            f"Query stream ended after {len(queries)} records; expected {limit}"
        )
    return queries


def selected_candidate_ids(
    queries: list[dict[str, Any]],
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    needed: set[str] = set()
    positives: dict[str, set[str]] = {}
    negatives: dict[str, set[str]] = {}
    for query in queries:
        qid = str(query["qid"])
        positives[qid] = set(map(str, query["pos_cand_list"]))
        negatives[qid] = set(map(str, query["neg_cand_list"]))
        overlap = positives[qid] & negatives[qid]
        if overlap:
            raise SubsetError(
                f"Query {qid} uses candidates as both positive and negative: "
                f"{sorted(overlap)[:5]}"
            )
        needed.update(positives[qid])
        needed.update(negatives[qid])
    return needed, positives, negatives


def parse_instruction_rows(
    lines: Iterator[str],
    statistics: dict[str, Any],
) -> list[str]:
    header: list[str] | None = None
    selected: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        fields = line.split("\t")
        if header is None:
            header = fields
            required = {
                "query_modality",
                "cand_modality",
                "dataset_name",
            }
            if not required.issubset(fields):
                raise SubsetError(
                    "Instruction TSV is missing required columns"
                )
            continue
        row = dict(zip(header, fields))
        if (
            str(row.get("dataset_name", "")).upper() == TASK_NAME.upper()
            and row.get("query_modality") == QUERY_MODALITY
            and row.get("cand_modality") == CANDIDATE_MODALITY
        ):
            selected.append(line)
    if header is None or not selected:
        raise SubsetError("No InfoSeek task 6 instructions were found")
    statistics["instruction_rows"] = len(selected)
    return ["\t".join(header), *selected]


def parse_qrels(
    lines: Iterator[str],
    *,
    query_ids: set[str],
    needed_candidates: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_lines: list[str] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise SubsetError(f"Invalid qrels line {line_number}")
        qid, iteration, did, relevance_text, task_id_text = fields
        if qid not in query_ids:
            continue
        try:
            relevance = int(relevance_text)
            task_id = int(task_id_text)
            int(iteration)
        except ValueError as exc:
            raise SubsetError(
                f"Invalid numeric qrels field at line {line_number}"
            ) from exc
        if task_id != TASK_ID:
            raise SubsetError(f"Qrels {qid}/{did} has wrong task id")
        needed_candidates.add(did)
        entry = {
            "qid": qid,
            "did": did,
            "relevance": relevance,
            "iteration": iteration,
            "task_id": task_id,
        }
        by_query[qid].append(entry)
        selected_lines.append(line)
    for qid in query_ids:
        if not by_query.get(qid):
            raise SubsetError(f"No qrels entries found for selected query {qid}")
    return dict(by_query), selected_lines


def local_image_relative_path(original_path: str) -> PurePosixPath:
    source = PurePosixPath(original_path)
    if (
        source.is_absolute()
        or not source.parts
        or "." in source.parts
        or ".." in source.parts
    ):
        raise SubsetError(f"Unsafe query image path: {original_path!r}")
    return PurePosixPath("images", *source.parts)


def validate_image_bytes(data: bytes) -> None:
    if not data:
        raise SubsetError("Query image is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise SubsetError("Query image cannot be decoded") from exc


def selected_query_row_groups(
    parquet_file: pq.ParquetFile,
    limit: int,
) -> list[int]:
    indices: list[int] = []
    total = 0
    for index in range(parquet_file.metadata.num_row_groups):
        if total >= limit:
            break
        indices.append(index)
        total += parquet_file.metadata.row_group(index).num_rows
    if total < limit:
        raise SubsetError(
            f"Query Parquet has {total} rows; expected at least {limit}"
        )
    return indices


def load_query_images(
    *,
    limit: int,
    queries: list[dict[str, Any]],
    statistics: dict[str, Any],
    timeout: float,
    retries: int,
) -> dict[str, QueryImage]:
    remote = RemoteParquetFile(
        QUERY_IMAGE_PARQUET_URL,
        statistics,
        timeout,
        retries,
    )
    parquet_file = pq.ParquetFile(remote)
    indices = selected_query_row_groups(parquet_file, limit)
    table = parquet_file.read_row_groups(
        indices,
        columns=["id", "modality", "text", "image"],
    )
    if table.num_rows < limit:
        raise SubsetError(
            f"Query mirror returned {table.num_rows} rows; expected {limit}"
        )

    result: dict[str, QueryImage] = {}
    for position, row in enumerate(table.slice(0, limit).to_pylist()):
        original = queries[position]
        qid = str(row.get("id"))
        if qid != str(original["qid"]):
            raise SubsetError(
                f"Query mirror order mismatch at row {position}: "
                f"{qid!r} != {original['qid']!r}"
            )
        if row.get("modality") != QUERY_MODALITY:
            raise SubsetError(f"Query image record {qid} has wrong modality")
        if row.get("text") != original["query_txt"]:
            raise SubsetError(f"Query mirror text mismatch for {qid}")
        image = row.get("image")
        if not isinstance(image, dict):
            raise SubsetError(f"Query image record {qid} has no image struct")
        mirror_path = image.get("path")
        data = image.get("bytes")
        if not isinstance(mirror_path, str) or not mirror_path:
            raise SubsetError(f"Query image record {qid} has no mirror path")
        if not isinstance(data, bytes):
            raise SubsetError(f"Query image record {qid} has no image bytes")
        original_path = str(original["query_img_path"])
        if PurePosixPath(original_path).name != mirror_path:
            raise SubsetError(
                f"Query image filename mismatch for {qid}: "
                f"{PurePosixPath(original_path).name!r} != {mirror_path!r}"
            )
        validate_image_bytes(data)
        result[qid] = QueryImage(
            qid=qid,
            original_path=original_path,
            mirror_path=mirror_path,
            local_relative_path=str(local_image_relative_path(original_path)),
            data=data,
        )
    if set(result) != {str(query["qid"]) for query in queries}:
        raise SubsetError("Query image IDs do not match selected query IDs")
    statistics["query_image_row_groups"] = len(indices)
    statistics["query_image_rows"] = limit
    return result


def candidate_number(did: str, prefix: str) -> int:
    expected = prefix + ":"
    if not did.startswith(expected):
        raise SubsetError(f"Candidate {did!r} does not use prefix {prefix}")
    value = did[len(expected):]
    if not value.isdigit():
        raise SubsetError(f"Candidate {did!r} has a non-numeric ID")
    return int(value)


def selected_candidate_row_groups(
    metadata: Any,
    *,
    prefix: str,
    wanted_ids: set[str],
) -> list[int]:
    sorted_ids = sorted(wanted_ids)
    if not sorted_ids:
        return []
    indices: list[int] = []
    for index in range(metadata.num_row_groups):
        column = metadata.row_group(index).column(0)
        stats = column.statistics
        if stats is None or stats.min is None or stats.max is None:
            indices.append(index)
            continue
        low = str(stats.min)
        high = str(stats.max)
        candidate_number(low, prefix)
        candidate_number(high, prefix)
        # These Parquet statistics use the physical string ordering of IDs.
        # Comparing them lexicographically is therefore exact.
        position = bisect.bisect_left(sorted_ids, low)
        if position < len(sorted_ids) and sorted_ids[position] <= high:
            indices.append(index)
    return indices


def load_candidates(
    *,
    needed: set[str],
    statistics: dict[str, Any],
    timeout: float,
    retries: int,
) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    pool_statistics = statistics.setdefault("candidate_pools", {})
    for prefix in ("6", "5"):
        wanted = {
            did for did in needed if did.startswith(prefix + ":")
        }
        if not wanted:
            continue
        for did in wanted:
            candidate_number(did, prefix)
        url = CANDIDATE_POOL_URLS[prefix]
        print(
            f"[candidate] pool={prefix} needed={len(wanted)}",
            flush=True,
        )
        remote = RemoteParquetFile(url, statistics, timeout, retries)
        parquet_file = pq.ParquetFile(remote)
        group_indices = selected_candidate_row_groups(
            parquet_file.metadata,
            prefix=prefix,
            wanted_ids=wanted,
        )
        if not group_indices:
            raise SubsetError(
                f"No candidate Parquet row groups matched pool {prefix}"
            )
        table = parquet_file.read_row_groups(
            group_indices,
            columns=["id", "modality", "text"],
        )
        for row in table.to_pylist():
            did = row.get("id")
            if did not in wanted:
                continue
            if did in candidates:
                raise SubsetError(f"Duplicate candidate in mirror: {did}")
            if row.get("modality") != CANDIDATE_MODALITY:
                raise SubsetError(
                    f"Candidate {did} is not text-only in the mirror"
                )
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise SubsetError(f"Candidate {did} has empty text")
            candidates[did] = {
                "did": did,
                "txt": text,
                "img_path": None,
                "modality": CANDIDATE_MODALITY,
                "source_pool": (
                    "infoseek" if prefix == "6" else "oven"
                ),
            }
        missing = wanted - candidates.keys()
        if missing:
            examples = ", ".join(sorted(missing)[:20])
            raise SubsetError(
                f"Missing {len(missing)} candidates from pool {prefix}: "
                f"{examples}"
            )
        pool_statistics[prefix] = {
            "url": url,
            "row_groups_read": len(group_indices),
            "total_row_groups": parquet_file.metadata.num_row_groups,
            "candidates_found": len(wanted),
        }
        print(
            f"[candidate] pool={prefix} row_groups={len(group_indices)} "
            f"resolved={len(wanted)}",
            flush=True,
        )
    if set(candidates) != needed:
        missing = needed - candidates.keys()
        raise SubsetError(
            f"Candidate resolution incomplete: {len(missing)} missing"
        )
    return candidates


def build_outputs(
    *,
    queries: list[dict[str, Any]],
    positives: dict[str, set[str]],
    negatives: dict[str, set[str]],
    qrels_by_query: dict[str, list[dict[str, Any]]],
    candidates: dict[str, dict[str, Any]],
    instructions: list[str],
    images: dict[str, QueryImage],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positive_refs: dict[str, set[str]] = defaultdict(set)
    negative_refs: dict[str, set[str]] = defaultdict(set)
    qrels_positive_refs: dict[str, set[str]] = defaultdict(set)
    for qid, values in positives.items():
        for did in values:
            positive_refs[did].add(qid)
    for qid, values in negatives.items():
        for did in values:
            negative_refs[did].add(qid)
    for qid, rows in qrels_by_query.items():
        qrels_positive = {
            str(row["did"])
            for row in rows
            if int(row["relevance"]) > 0
        }
        missing_from_pos = qrels_positive - positives[qid]
        if missing_from_pos:
            raise SubsetError(
                f"Qrels for {qid} contains positives absent from "
                f"pos_cand_list: {sorted(missing_from_pos)[:5]}"
            )
        qrels_positive_refs[qid].update(qrels_positive)

    candidate_records_by_id: dict[str, dict[str, Any]] = {}
    for did in sorted(candidates):
        record = dict(candidates[did])
        record["selected_as_pos"] = len(positive_refs.get(did, set()))
        record["selected_as_neg"] = len(negative_refs.get(did, set()))
        record["query_ids"] = sorted(
            positive_refs.get(did, set()) | negative_refs.get(did, set())
        )
        candidate_records_by_id[did] = record

    instruction_text = "\n".join(instructions[1:])
    query_records: list[dict[str, Any]] = []
    for original in queries:
        qid = str(original["qid"])
        image = images[qid]
        record = dict(original)
        record["split"] = TEST_SPLIT
        record["query_image_file"] = image.local_relative_path
        record["query_image_sha256"] = image.sha256
        record["query_image_bytes"] = image.size
        record["positive_candidates"] = [
            candidate_records_by_id[did]
            for did in original["pos_cand_list"]
        ]
        record["negative_candidates"] = [
            candidate_records_by_id[did]
            for did in original["neg_cand_list"]
        ]
        record["qrels"] = qrels_by_query[qid]
        record["task_instructions"] = instruction_text
        query_records.append(record)
    return query_records, [
        candidate_records_by_id[did]
        for did in sorted(candidate_records_by_id)
    ]


def write_readme(path: Path, *, query_count: int) -> None:
    path.write_text(
        f"""# InfoSeek M-BEIR Task 6 Test Subset

- Split: `{TEST_SPLIT}`
- Query count: {query_count}
- Query modality: image + text
- Candidate modality: text
- Query images: downloaded
- Query image references: one per query; identical image paths are deduplicated
- Candidate images: none

## Files

- `queries.jsonl`: selected query records with local image metadata and
  resolved positive and negative candidate objects.
- `candidates.jsonl`: unique text candidates referenced by at least one query.
- `qrels.tsv`: selected task 6 relevance judgments.
- `instructions.tsv`: task 6 instruction header and matching rows.
- `images/`: query image files, preserving their original M-BEIR relative paths.
- `metadata.json`: pinned source revisions, counts, and transfer statistics.
- `checksums.sha256`: SHA-256 hashes for every delivered file except itself.

`query_img_path` keeps the original M-BEIR path. `query_image_file` is the
corresponding local path relative to this directory.
""",
        encoding="utf-8",
        newline="\n",
    )


def output_files(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.name != "checksums.sha256"
            and not path.name.endswith(".tmp")
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )


def write_checksums(root: Path) -> None:
    path = root / "checksums.sha256"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for file_path in output_files(root):
            relative = file_path.relative_to(root).as_posix()
            handle.write(f"{file_sha256(file_path)}  {relative}\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_checksums(root: Path) -> None:
    manifest = root / "checksums.sha256"
    listed: set[str] = set()
    for line_number, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        fields = line.split("  ", 1)
        if len(fields) != 2:
            raise SubsetError(
                f"Invalid checksum line {line_number} in {manifest}"
            )
        expected, relative = fields
        path = root / Path(*PurePosixPath(relative).parts)
        if not path.is_file():
            raise SubsetError(f"Checksummed file is missing: {relative}")
        actual = file_sha256(path)
        if actual != expected:
            raise SubsetError(f"Checksum mismatch for {relative}")
        listed.add(relative)
    expected_files = {
        path.relative_to(root).as_posix()
        for path in output_files(root)
    }
    if listed != expected_files:
        raise SubsetError("Checksum manifest does not cover all delivered files")


def safe_output_path(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts:
        raise SubsetError(f"Unsafe output path: {relative!r}")
    path = root / Path(*pure.parts)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise SubsetError(f"Output path escapes root: {relative!r}") from exc
    return path


def verify_output(
    root: Path,
    *,
    expected_queries: int,
) -> dict[str, int]:
    queries = read_jsonl(root / "queries.jsonl")
    candidates = read_jsonl(root / "candidates.jsonl")
    if len(queries) != expected_queries:
        raise SubsetError(
            f"Output has {len(queries)} queries; expected {expected_queries}"
        )
    qids = [str(record.get("qid")) for record in queries]
    if len(set(qids)) != len(qids):
        raise SubsetError("Output query IDs are not unique")
    candidate_map = {
        str(record.get("did")): record for record in candidates
    }
    if len(candidate_map) != len(candidates):
        raise SubsetError("Output candidate IDs are not unique")

    referenced: set[str] = set()
    image_paths: set[str] = set()
    for query in queries:
        qid = str(query.get("qid"))
        if query.get("task_id") != TASK_ID:
            raise SubsetError(f"Unexpected task id for query {qid}")
        positives = query.get("positive_candidates")
        negatives = query.get("negative_candidates")
        if not isinstance(positives, list) or not positives:
            raise SubsetError(f"Query {qid} has no positive candidates")
        if not isinstance(negatives, list):
            raise SubsetError(f"Query {qid} has invalid negatives")
        for candidate in [*positives, *negatives]:
            did = str(candidate.get("did"))
            if candidate_map.get(did) != candidate:
                raise SubsetError(
                    f"Candidate {did} is not represented consistently"
                )
            if candidate.get("modality") != CANDIDATE_MODALITY:
                raise SubsetError(f"Candidate {did} is not text-only")
            if not isinstance(candidate.get("txt"), str) or not candidate["txt"].strip():
                raise SubsetError(f"Candidate {did} has empty text")
            referenced.add(did)

        qrels = query.get("qrels")
        if not isinstance(qrels, list) or not qrels:
            raise SubsetError(f"Query {qid} has no qrels")
        positive_ids = {str(row.get("did")) for row in positives}
        for row in qrels:
            did = str(row.get("did"))
            if did not in referenced:
                raise SubsetError(f"Qrels candidate {did} is not delivered")
            if int(row.get("relevance", 0)) > 0 and did not in positive_ids:
                raise SubsetError(
                    f"Qrels positive {did} is not a positive for {qid}"
                )

        relative = query.get("query_image_file")
        if not isinstance(relative, str) or not relative:
            raise SubsetError(f"Query {qid} has no local image path")
        image_path = safe_output_path(root, relative)
        if not image_path.is_file():
            raise SubsetError(f"Query image is missing for {qid}: {relative}")
        data = image_path.read_bytes()
        if len(data) != query.get("query_image_bytes"):
            raise SubsetError(f"Query image size mismatch for {qid}")
        if hashlib.sha256(data).hexdigest() != query.get("query_image_sha256"):
            raise SubsetError(f"Query image hash mismatch for {qid}")
        validate_image_bytes(data)
        image_paths.add(relative)

    if referenced != set(candidate_map):
        raise SubsetError("Candidate manifest contains missing or unused records")
    image_count = len(image_paths)
    if len({str(query["qid"]) for query in queries}) != expected_queries:
        raise SubsetError("Query count verification failed")
    if image_count < 1:
        raise SubsetError("No query images were delivered")
    return {
        "query_count": len(queries),
        "candidate_count": len(candidates),
        "qrels_count": sum(len(query["qrels"]) for query in queries),
        "image_count": len(queries),
        "unique_image_count": image_count,
    }


def ensure_output_available(output: Path) -> None:
    if output.exists():
        raise SubsetError(f"Output directory already exists: {output}")


def run_subset(
    args: argparse.Namespace,
    *,
    query_line_source: LineSource = iter_remote_lines,
    image_loader: QueryImageLoader = load_query_images,
    candidate_loader: CandidateLoader = load_candidates,
) -> dict[str, Any]:
    if args.split != TEST_SPLIT:
        raise SubsetError("This image-enabled downloader supports test only")
    output = args.output_dir.expanduser().resolve()
    ensure_output_available(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output.parent).free
    if free_bytes < MIN_FREE_BYTES:
        raise SubsetError(
            f"At least {MIN_FREE_BYTES} free bytes are required under "
            f"{output.parent}; found {free_bytes}"
        )
    staging = output.with_name(
        output.name + f".staging-{uuid.uuid4().hex}"
    )
    if staging.exists():
        raise SubsetError(f"Staging directory already exists: {staging}")
    statistics: dict[str, Any] = {"bytes_by_url": {}}

    staging.mkdir(parents=True)
    try:
        queries = select_queries(
            query_line_source(
                QUERY_URL,
                statistics,
                args.timeout,
                args.retries,
            ),
            limit=args.num_queries,
        )
        print(f"[query] selected={len(queries)}", flush=True)
        needed, positives, negatives = selected_candidate_ids(queries)
        query_ids = {str(query["qid"]) for query in queries}

        qrels_by_query, qrels_lines = parse_qrels(
            query_line_source(
                QRELS_URL,
                statistics,
                args.timeout,
                args.retries,
            ),
            query_ids=query_ids,
            needed_candidates=needed,
        )
        instructions = parse_instruction_rows(
            query_line_source(
                INSTRUCTIONS_URL,
                statistics,
                args.timeout,
                args.retries,
            ),
            statistics,
        )
        print(
            f"[qrels] selected_rows={len(qrels_lines)}; "
            f"[instructions] rows={len(instructions) - 1}",
            flush=True,
        )

        images = image_loader(
            limit=args.num_queries,
            queries=queries,
            statistics=statistics,
            timeout=args.timeout,
            retries=args.retries,
        )
        if set(images) != query_ids:
            raise SubsetError("Image loader did not return every selected query")
        print(f"[image] downloaded={len(images)}", flush=True)

        candidates = candidate_loader(
            needed=needed,
            statistics=statistics,
            timeout=args.timeout,
            retries=args.retries,
        )
        if set(candidates) != needed:
            missing = needed - candidates.keys()
            raise SubsetError(
                f"Candidate loader did not return every candidate: "
                f"{len(missing)} missing"
            )

        query_records, candidate_records = build_outputs(
            queries=queries,
            positives=positives,
            negatives=negatives,
            qrels_by_query=qrels_by_query,
            candidates=candidates,
            instructions=instructions,
            images=images,
        )
        atomic_write_jsonl(staging / "queries.jsonl", query_records)
        atomic_write_jsonl(staging / "candidates.jsonl", candidate_records)
        (staging / "qrels.tsv").write_text(
            "\n".join(qrels_lines) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "instructions.tsv").write_text(
            "\n".join(instructions) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        for query in queries:
            image = images[str(query["qid"])]
            target = safe_output_path(staging, image.local_relative_path)
            atomic_write_bytes(target, image.data)
        write_readme(
            staging / "README.md",
            query_count=len(queries),
        )

        verified = verify_output(
            staging,
            expected_queries=args.num_queries,
        )
        metadata = {
            "schema_version": 2,
            "dataset": "M-BEIR",
            "task": "InfoSeek task 6",
            "task_id": TASK_ID,
            "split": TEST_SPLIT,
            "created_at": utc_now(),
            "requested_queries": args.num_queries,
            "query_count": verified["query_count"],
            "candidate_count": verified["candidate_count"],
            "qrels_count": verified["qrels_count"],
            "query_image_count": verified["image_count"],
            "unique_query_image_file_count": verified[
                "unique_image_count"
            ],
            "instruction_row_count": len(instructions) - 1,
            "selection": "first N rows in pinned upstream order",
            "sources": {
                "revisions": {
                    "mbeir": MBEIR_REVISION,
                    "infoseek_mirror": INFOSEEK_MIRROR_REVISION,
                    "oven_mirror": OVEN_MIRROR_REVISION,
                },
                "queries": QUERY_URL,
                "qrels": QRELS_URL,
                "instructions": INSTRUCTIONS_URL,
                "query_images": QUERY_IMAGE_PARQUET_URL,
                "candidate_pools": CANDIDATE_POOL_URLS,
            },
            "stream_statistics": statistics,
        }
        atomic_write_json(staging / "metadata.json", metadata)
        write_checksums(staging)
        verify_checksums(staging)
        verify_output(staging, expected_queries=args.num_queries)
        os.replace(staging, output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    result = {
        "output_dir": str(output),
        "query_count": verified["query_count"],
        "candidate_count": verified["candidate_count"],
        "qrels_count": verified["qrels_count"],
        "query_image_count": verified["image_count"],
        "unique_query_image_file_count": verified["unique_image_count"],
        "bytes_downloaded_by_url": statistics.get("bytes_by_url", {}),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download an image-enabled InfoSeek task 6 test query/candidate "
            "subset from pinned M-BEIR sources."
        )
    )
    parser.add_argument("--num-queries", type=int, default=1000)
    parser.add_argument(
        "--split",
        choices=(TEST_SPLIT,),
        default=TEST_SPLIT,
        help="Approved fast path supports the test split only.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args(argv)
    if args.num_queries < 1:
        parser.error("--num-queries must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    return args


def main(argv: list[str] | None = None) -> int:
    run_subset(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
