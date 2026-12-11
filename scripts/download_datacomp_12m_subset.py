#!/usr/bin/env python
"""Download a validated, deterministic subset of DataComp-12M.

DataComp-12M is distributed as WebDataset tar files containing image URLs,
captions, and per-sample metadata. The dataset itself does not host the
original images, so this script streams its metadata and downloads exactly the
requested number of successfully validated image-text pairs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import threading
import time
from typing import Any, BinaryIO, Generator, Iterator, cast
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError
import requests


REPO_ID = "mlfoundations/DataComp-12M"
SHARD_URL = (
    f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/"
    "{index:08d}.tar"
)
USER_AGENT = (
    "mllm-cross-modal-retrieval-datacomp-subset/1.0 "
    "(local research dataset preparation)"
)
JSONL_NAME = "pairs.jsonl"
FAILURES_NAME = "failures.jsonl"
SUMMARY_NAME = "summary.json"
IMAGE_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tiff",
}
SAFE_UID = re.compile(r"[^A-Za-z0-9_.-]+")


class ShardNotFound(Exception):
    """The next numbered metadata shard does not exist."""


class CandidateError(ValueError):
    """A metadata record cannot be used as an image-text pair."""


@dataclass(frozen=True)
class Candidate:
    uid: str
    caption: str
    url: str
    metadata: dict[str, Any]
    shard_index: int
    shard_record_index: int


@dataclass(frozen=True)
class DownloadOutcome:
    candidate: Candidate
    record: dict[str, Any] | None
    error: str | None
    retry_count: int


_thread_local = threading.local()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt JSONL record at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"JSONL record at {path}:{line_number} is not an object"
                )
            records.append(value)
    return records


def _record_member_name(member_name: str) -> tuple[str, str] | None:
    leaf = member_name.rsplit("/", 1)[-1]
    key, separator, field = leaf.partition(".")
    if not separator or not key or field not in {"url.txt", "txt", "json"}:
        return None
    return key, field


def iter_webdataset_records(fileobj: BinaryIO) -> Iterator[tuple[str, dict[str, bytes]]]:
    """Yield grouped WebDataset fields from a streaming tar file."""
    current_key: str | None = None
    current_fields: dict[str, bytes] = {}
    with tarfile.open(fileobj=fileobj, mode="r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parsed = _record_member_name(member.name)
            if parsed is None:
                continue
            key, field = parsed
            if current_key is not None and key != current_key:
                yield current_key, current_fields
                current_fields = {}
            current_key = key
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            # DataComp metadata entries are small. The cap prevents malformed
            # archives from exhausting memory.
            current_fields[field] = extracted.read(2 * 1024 * 1024)
    if current_key is not None:
        yield current_key, current_fields


def _decode_metadata_record(
    key: str,
    fields: dict[str, bytes],
    *,
    shard_index: int,
    shard_record_index: int,
) -> Candidate:
    missing = {"url.txt", "txt", "json"} - fields.keys()
    if missing:
        raise CandidateError(f"missing fields: {', '.join(sorted(missing))}")
    try:
        url = fields["url.txt"].decode("utf-8").strip()
        caption = fields["txt"].decode("utf-8").strip()
        metadata = json.loads(fields["json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CandidateError(f"invalid metadata encoding: {exc}") from exc
    if not isinstance(metadata, dict):
        raise CandidateError("json field is not an object")
    if not caption:
        raise CandidateError("caption is empty")
    parsed_url = urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise CandidateError("URL is not HTTP(S)")
    uid = str(metadata.get("uid") or key).strip()
    if not uid:
        raise CandidateError("UID is empty")
    expected = metadata.get("sha256")
    if expected is not None and (
        not isinstance(expected, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None
    ):
        raise CandidateError("metadata SHA-256 is invalid")
    return Candidate(
        uid=uid,
        caption=caption,
        url=url,
        metadata=metadata,
        shard_index=shard_index,
        shard_record_index=shard_record_index,
    )


def iter_shard_candidates(
    shard_index: int,
    *,
    timeout: float,
    session: requests.Session,
) -> Generator[Candidate, None, None]:
    url = SHARD_URL.format(index=shard_index)
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    with session.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=(timeout, timeout),
        headers=headers,
    ) as response:
        if response.status_code == 404:
            raise ShardNotFound(url)
        response.raise_for_status()
        response.raw.decode_content = True
        for record_index, (key, fields) in enumerate(
            iter_webdataset_records(cast(BinaryIO, response.raw))
        ):
            try:
                yield _decode_metadata_record(
                    key,
                    fields,
                    shard_index=shard_index,
                    shard_record_index=record_index,
                )
            except CandidateError:
                # A malformed metadata record does not prevent streaming later
                # records from the same shard.
                continue


def thread_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        })
        _thread_local.session = session
    return session


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image(
    path: Path,
    *,
    expected_sha256: str | None,
) -> tuple[str, int, int, str]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image_format = str(image.format or "").upper()
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CandidateError(f"downloaded file is not a valid image: {exc}") from exc
    if image_format not in IMAGE_EXTENSIONS:
        raise CandidateError(f"unsupported image format: {image_format or 'unknown'}")
    actual_sha256 = file_sha256(path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise CandidateError(
            "image SHA-256 does not match DataComp metadata "
            f"(expected={expected_sha256.lower()}, actual={actual_sha256})"
        )
    return image_format, width, height, actual_sha256


def safe_uid(value: str) -> str:
    sanitized = SAFE_UID.sub("_", value).strip("._")
    return sanitized[:160] or hashlib.sha256(value.encode()).hexdigest()[:32]


def existing_image(
    images_dir: Path,
    candidate: Candidate,
) -> tuple[Path, str, int, int, str] | None:
    prefix = safe_uid(candidate.uid)
    matches = sorted(
        path for path in images_dir.glob(prefix + ".*") if path.is_file()
    )
    if not matches:
        return None
    if len(matches) > 1:
        raise CandidateError(
            f"multiple existing images for UID {candidate.uid!r}: "
            + ", ".join(str(path) for path in matches)
        )
    path = matches[0]
    image_format, width, height, actual_sha256 = validate_image(
        path,
        expected_sha256=candidate.metadata.get("sha256"),
    )
    expected_extension = IMAGE_EXTENSIONS[image_format]
    if path.suffix.lower() != expected_extension:
        raise CandidateError(
            f"existing image extension {path.suffix!r} does not match "
            f"format {image_format}"
        )
    return path, image_format, width, height, actual_sha256


def _response_size(response: requests.Response) -> int | None:
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    try:
        length = int(value)
    except ValueError:
        return None
    return length if length >= 0 else None


def _download_once(
    candidate: Candidate,
    *,
    images_dir: Path,
    timeout: float,
    max_image_bytes: int,
) -> dict[str, Any]:
    existing = existing_image(images_dir, candidate)
    session = thread_session()
    temporary_path: Path | None = None
    if existing is None:
        parsed = urlparse(candidate.url)
        referer = f"{parsed.scheme}://{parsed.netloc}/"
        try:
            with session.get(
                candidate.url,
                stream=True,
                allow_redirects=True,
                timeout=(timeout, timeout),
                headers={"Referer": referer},
            ) as response:
                response.raise_for_status()
                announced_size = _response_size(response)
                if announced_size is not None and announced_size > max_image_bytes:
                    raise CandidateError(
                        f"image is larger than limit: {announced_size} bytes"
                    )
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix=".download-",
                    suffix=".part",
                    dir=images_dir,
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > max_image_bytes:
                            raise CandidateError(
                                f"image exceeded limit: {max_image_bytes} bytes"
                            )
                        handle.write(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
            assert temporary_path is not None
            image_format, width, height, actual_sha256 = validate_image(
                temporary_path,
                expected_sha256=candidate.metadata.get("sha256"),
            )
            final_path = images_dir / (
                safe_uid(candidate.uid) + IMAGE_EXTENSIONS[image_format]
            )
            os.replace(temporary_path, final_path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    else:
        final_path, image_format, width, height, actual_sha256 = existing
    return {
        "uid": candidate.uid,
        "caption": candidate.caption,
        "source_url": candidate.url,
        "image_path": str(final_path.resolve()),
        "sha256": actual_sha256,
        "bytes": final_path.stat().st_size,
        "width": width,
        "height": height,
        "format": image_format.lower(),
        "shard": candidate.shard_index,
        "shard_record": candidate.shard_record_index,
        "metadata": candidate.metadata,
    }


def download_candidate(
    candidate: Candidate,
    *,
    images_dir: Path,
    timeout: float,
    retries: int,
    max_image_bytes: int,
) -> DownloadOutcome:
    last_error = ""
    for retry_count in range(retries + 1):
        try:
            record = _download_once(
                candidate,
                images_dir=images_dir,
                timeout=timeout,
                max_image_bytes=max_image_bytes,
            )
            return DownloadOutcome(candidate, record, None, retry_count)
        except CandidateError as exc:
            return DownloadOutcome(
                candidate,
                None,
                f"{type(exc).__name__}: {exc}",
                retry_count,
            )
        except (requests.RequestException, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if retry_count < retries:
                time.sleep(min(2 ** retry_count, 8))
    return DownloadOutcome(candidate, None, last_error, retries)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream DataComp-12M metadata and save validated original "
            "image-text pairs."
        )
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument(
        "--max-image-bytes",
        type=int,
        default=50 * 1024 * 1024,
    )
    parser.add_argument("--shard-start", type=int, default=0)
    args = parser.parse_args(argv)
    for name in (
        "num_samples",
        "workers",
        "max_attempts",
        "max_image_bytes",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.shard_start < 0:
        parser.error("--shard-start must be nonnegative")
    return args


def _disk_warning(output_dir: Path) -> str | None:
    try:
        usage = shutil.disk_usage(output_dir)
    except OSError:
        return None
    if usage.free < 2 * 1024 ** 3:
        return (
            f"Warning: only {usage.free / 1024 ** 3:.2f} GiB is available at "
            f"{output_dir}. Original-resolution images may require more space."
        )
    return None


def _seen_uids(records: list[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
    for record in records:
        uid = record.get("uid")
        if isinstance(uid, str) and uid:
            result.add(uid)
    return result


def _submit_batch(
    candidates: list[Candidate],
    *,
    executor: ThreadPoolExecutor,
    images_dir: Path,
    timeout: float,
    retries: int,
    max_image_bytes: int,
) -> list[Future[DownloadOutcome]]:
    return [
        executor.submit(
            download_candidate,
            candidate,
            images_dir=images_dir,
            timeout=timeout,
            retries=retries,
            max_image_bytes=max_image_bytes,
        )
        for candidate in candidates
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir.expanduser().resolve()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    warning = _disk_warning(output_dir)
    if warning:
        print(warning, flush=True)

    pairs_path = output_dir / JSONL_NAME
    failures_path = output_dir / FAILURES_NAME
    summary_path = output_dir / SUMMARY_NAME
    pairs = read_jsonl(pairs_path)
    failures = read_jsonl(failures_path)
    successful_uids = _seen_uids(pairs)
    skipped_uids = successful_uids | _seen_uids(failures)
    if len(successful_uids) != len(pairs):
        raise ValueError("pairs.jsonl contains duplicate UIDs")
    if len(pairs) > args.num_samples:
        raise ValueError(
            f"Output already contains {len(pairs)} pairs, more than requested "
            f"target {args.num_samples}"
        )

    started_at = utc_now()
    attempts = 0
    shard_index = args.shard_start
    last_shard = args.shard_start - 1
    session = thread_session()
    batch_size = max(args.workers * 4, 64)
    print(
        f"Target: {args.num_samples} pairs; existing: {len(pairs)}; "
        f"output: {output_dir}",
        flush=True,
    )

    candidate_iter: Generator[Candidate, None, None] | None = None
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while len(pairs) < args.num_samples and attempts < args.max_attempts:
            if candidate_iter is None:
                candidate_iter = iter_shard_candidates(
                    shard_index,
                    timeout=args.timeout,
                    session=session,
                )
            current_iter = candidate_iter
            assert current_iter is not None
            try:
                batch: list[Candidate] = []
                for candidate in current_iter:
                    if candidate.uid in skipped_uids:
                        continue
                    remaining_attempts = args.max_attempts - attempts
                    remaining_successes = args.num_samples - len(pairs)
                    if remaining_attempts <= 0 or remaining_successes <= 0:
                        break
                    skipped_uids.add(candidate.uid)
                    batch.append(candidate)
                    attempts += 1
                    if len(batch) >= batch_size:
                        break
                exhausted = len(batch) < batch_size
            except ShardNotFound:
                if last_shard < args.shard_start and not pairs:
                    raise RuntimeError(
                        f"No DataComp-12M metadata shard found from "
                        f"{args.shard_start}"
                    )
                break
            if batch:
                last_shard = shard_index
                futures = _submit_batch(
                    batch,
                    executor=executor,
                    images_dir=images_dir,
                    timeout=args.timeout,
                    retries=args.retries,
                    max_image_bytes=args.max_image_bytes,
                )
                discarded_images: list[Path] = []
                ignored_success_count = 0
                for future in as_completed(futures):
                    outcome = future.result()
                    if outcome.record is not None and len(pairs) < args.num_samples:
                        record = outcome.record
                        record["retries"] = outcome.retry_count
                        pairs.append(record)
                        successful_uids.add(outcome.candidate.uid)
                        print(
                            f"[{len(pairs)}/{args.num_samples}] "
                            f"uid={outcome.candidate.uid} "
                            f"bytes={record['bytes']}",
                            flush=True,
                        )
                    elif outcome.record is not None:
                        ignored_success_count += 1
                        discarded_images.append(
                            Path(outcome.record["image_path"])
                        )
                    elif outcome.error is not None:
                        failures.append({
                            "uid": outcome.candidate.uid,
                            "source_url": outcome.candidate.url,
                            "caption": outcome.candidate.caption,
                            "shard": outcome.candidate.shard_index,
                            "shard_record": outcome.candidate.shard_record_index,
                            "error": outcome.error,
                            "retries": outcome.retry_count,
                        })
                for image_path in discarded_images:
                    image_path.unlink(missing_ok=True)
                # Keep both manifests consistent after every downloaded batch.
                atomic_write_jsonl(pairs_path, pairs)
                atomic_write_jsonl(failures_path, failures)
                summary = {
                    "source_repo": REPO_ID,
                    "source_format": "webdataset metadata with external image URLs",
                    "started_at": started_at,
                    "updated_at": utc_now(),
                    "target_count": args.num_samples,
                    "success_count": len(pairs),
                    "failure_count": len(failures),
                    "ignored_success_count": ignored_success_count,
                    "attempt_count": attempts,
                    "last_shard": last_shard,
                    "workers": args.workers,
                    "timeout_seconds": args.timeout,
                    "retries_per_candidate": args.retries,
                    "max_image_bytes": args.max_image_bytes,
                    "preserve_original": True,
                    "require_metadata_sha256": True,
                }
                atomic_write_json(summary_path, summary)
                if len(pairs) >= args.num_samples:
                    break
            if exhausted:
                print(f"Shard {shard_index} exhausted", flush=True)
                candidate_iter.close()
                candidate_iter = None
                shard_index += 1
        else:
            if len(pairs) < args.num_samples:
                print(
                    f"Stopped after {attempts} candidate attempts before "
                    f"reaching {args.num_samples} successes.",
                    flush=True,
                )
    if candidate_iter is not None:
        candidate_iter.close()

    summary = {
        "source_repo": REPO_ID,
        "source_format": "webdataset metadata with external image URLs",
        "started_at": started_at,
        "finished_at": utc_now(),
        "target_count": args.num_samples,
        "success_count": len(pairs),
        "failure_count": len(failures),
        "attempt_count": attempts,
        "last_shard": last_shard,
        "workers": args.workers,
        "timeout_seconds": args.timeout,
        "retries_per_candidate": args.retries,
        "max_image_bytes": args.max_image_bytes,
        "preserve_original": True,
        "require_metadata_sha256": True,
        "complete": len(pairs) == args.num_samples,
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run(args)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
