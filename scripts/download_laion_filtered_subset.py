#!/usr/bin/env python
"""Download a deterministic subset of BLIP-filtered LAION web captions."""
from __future__ import annotations

import argparse
import codecs
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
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
import threading
import time
from typing import Any, Generator, Iterable, Iterator
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError
import requests


SOURCE_URL = (
    "https://storage.googleapis.com/sfr-vision-language-research/BLIP/"
    "datasets/laion_filtered.json"
)
SOURCE_NAME = "BLIP filtered LAION web captions"
USER_AGENT = (
    "mllm-cross-modal-retrieval-laion-subset/1.0 "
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


class CandidateError(ValueError):
    """A source record or downloaded image is unusable."""


@dataclass(frozen=True)
class Candidate:
    uid: str
    caption: str
    source_caption: str
    url: str
    source_url: str
    source_index: int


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


def fully_unescape(value: str) -> str:
    """Decode repeated HTML escaping until the string is stable."""
    for _ in range(5):
        decoded = html.unescape(value)
        if decoded == value:
            return decoded
        value = decoded
    return value


def iter_json_array_objects(chunks: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    """Incrementally parse the objects in a top-level JSON array."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    started = False
    finished = False
    depth = 0
    in_string = False
    escaped = False
    current: list[str] = []

    for chunk in chunks:
        text = decoder.decode(chunk)
        for character in text:
            if not started:
                if character.isspace():
                    continue
                if character != "[":
                    raise ValueError("LAION JSON does not start with an array")
                started = True
                continue
            if depth == 0:
                if character.isspace() or character == ",":
                    continue
                if character == "]":
                    finished = True
                    continue
                if character != "{":
                    raise ValueError(
                        f"Expected an object in LAION JSON, got {character!r}"
                    )
                depth = 1
                in_string = False
                escaped = False
                current = ["{"]
                continue

            current.append(character)
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
            elif character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    value = json.loads("".join(current))
                    if not isinstance(value, dict):
                        raise ValueError("LAION JSON array entry is not an object")
                    yield value
                    current = []

    decoder.decode(b"", final=True)
    if not started:
        raise ValueError("LAION JSON is empty")
    if depth != 0:
        raise ValueError("LAION JSON ended inside an object")
    if not finished:
        raise ValueError("LAION JSON array was not terminated")


def normalize_candidate(
    value: dict[str, Any],
    *,
    source_index: int,
) -> Candidate:
    source_caption = value.get("caption")
    source_url = value.get("url")
    if not isinstance(source_caption, str) or not source_caption.strip():
        raise CandidateError("caption is missing or empty")
    if not isinstance(source_url, str) or not source_url.strip():
        raise CandidateError("URL is missing or empty")
    caption = fully_unescape(source_caption).strip()
    url = fully_unescape(source_url).strip()
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise CandidateError("URL is not HTTP(S)")
    uid = hashlib.sha256(
        url.encode("utf-8") + b"\0" + caption.encode("utf-8")
    ).hexdigest()
    return Candidate(
        uid=uid,
        caption=caption,
        source_caption=source_caption,
        url=url,
        source_url=source_url,
        source_index=source_index,
    )


def iter_source_candidates(
    *,
    timeout: float,
    session: requests.Session,
    statistics: dict[str, Any],
) -> Generator[Candidate, None, None]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Encoding": "identity",
    }
    with session.get(
        SOURCE_URL,
        stream=True,
        allow_redirects=True,
        timeout=(timeout, timeout),
        headers=headers,
    ) as response:
        response.raise_for_status()

        def byte_chunks() -> Iterator[bytes]:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                statistics["source_bytes_read"] += len(chunk)
                yield chunk

        for source_index, value in enumerate(
            iter_json_array_objects(byte_chunks())
        ):
            statistics["source_records_seen"] += 1
            try:
                yield normalize_candidate(
                    value,
                    source_index=source_index,
                )
            except CandidateError:
                statistics["invalid_source_records"] += 1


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


def safe_uid(value: str) -> str:
    sanitized = SAFE_UID.sub("_", value).strip("._")
    return sanitized[:160] or hashlib.sha256(value.encode()).hexdigest()


def validate_image(path: Path) -> tuple[str, int, int, str]:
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
    return image_format, width, height, file_sha256(path)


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
            f"multiple existing images for UID {candidate.uid!r}"
        )
    path = matches[0]
    image_format, width, height, actual_sha256 = validate_image(path)
    if path.suffix.lower() != IMAGE_EXTENSIONS[image_format]:
        raise CandidateError(
            f"existing image extension {path.suffix!r} does not match "
            f"format {image_format}"
        )
    return path, image_format, width, height, actual_sha256


def response_size(response: requests.Response) -> int | None:
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    try:
        length = int(value)
    except ValueError:
        return None
    return length if length >= 0 else None


def download_once(
    candidate: Candidate,
    *,
    images_dir: Path,
    timeout: float,
    max_image_bytes: int,
) -> dict[str, Any]:
    existing = existing_image(images_dir, candidate)
    temporary_path: Path | None = None
    if existing is None:
        parsed = urlparse(candidate.url)
        referer = f"{parsed.scheme}://{parsed.netloc}/"
        try:
            with thread_session().get(
                candidate.url,
                stream=True,
                allow_redirects=True,
                timeout=(timeout, timeout),
                headers={"Referer": referer},
            ) as response:
                response.raise_for_status()
                announced_size = response_size(response)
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
                temporary_path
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
        "source_caption": candidate.source_caption,
        "source_url": candidate.source_url,
        "image_url": candidate.url,
        "image_path": str(final_path.resolve()),
        "sha256": actual_sha256,
        "bytes": final_path.stat().st_size,
        "width": width,
        "height": height,
        "format": image_format.lower(),
        "source_index": candidate.source_index,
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
            record = download_once(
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
            "Stream BLIP-filtered LAION web captions and save validated "
            "original image-text pairs."
        )
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-attempts", type=int, default=12000)
    parser.add_argument(
        "--max-image-bytes",
        type=int,
        default=50 * 1024 * 1024,
    )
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
    return args


def disk_warning(output_dir: Path) -> str | None:
    try:
        usage = shutil.disk_usage(output_dir)
    except OSError:
        return None
    if usage.free < 2 * 1024 ** 3:
        return (
            f"Warning: only {usage.free / 1024 ** 3:.2f} GiB is available at "
            f"{output_dir}. Original images may require more space."
        )
    return None


def seen_uids(records: list[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
    for record in records:
        uid = record.get("uid")
        if isinstance(uid, str) and uid:
            result.add(uid)
    return result


def submit_batch(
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
    warning = disk_warning(output_dir)
    if warning:
        print(warning, flush=True)

    pairs_path = output_dir / JSONL_NAME
    failures_path = output_dir / FAILURES_NAME
    summary_path = output_dir / SUMMARY_NAME
    pairs = read_jsonl(pairs_path)
    failures = read_jsonl(failures_path)
    successful_uids = seen_uids(pairs)
    skipped_uids = successful_uids | seen_uids(failures)
    if len(successful_uids) != len(pairs):
        raise ValueError("pairs.jsonl contains duplicate UIDs")
    if len(pairs) > args.num_samples:
        raise ValueError(
            f"Output already contains {len(pairs)} pairs, more than requested "
            f"target {args.num_samples}"
        )

    statistics: dict[str, Any] = {
        "source_bytes_read": 0,
        "source_records_seen": 0,
        "invalid_source_records": 0,
    }
    started_at = utc_now()
    attempts = 0
    last_source_index = -1
    candidate_iter: Generator[Candidate, None, None] | None = (
        iter_source_candidates(
            timeout=args.timeout,
            session=thread_session(),
            statistics=statistics,
        )
    )
    batch_size = max(args.workers * 4, 64)
    print(
        f"Source: {SOURCE_NAME}; target: {args.num_samples}; "
        f"existing: {len(pairs)}; output: {output_dir}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while len(pairs) < args.num_samples and attempts < args.max_attempts:
            current_iter = candidate_iter
            if current_iter is None:
                break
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
            if not batch:
                break
            last_source_index = batch[-1].source_index
            futures = submit_batch(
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
                        f"uid={outcome.candidate.uid[:12]} "
                        f"bytes={record['bytes']}",
                        flush=True,
                    )
                elif outcome.record is not None:
                    ignored_success_count += 1
                    discarded_images.append(Path(outcome.record["image_path"]))
                elif outcome.error is not None:
                    failures.append({
                        "uid": outcome.candidate.uid,
                        "caption": outcome.candidate.caption,
                        "source_url": outcome.candidate.source_url,
                        "image_url": outcome.candidate.url,
                        "source_index": outcome.candidate.source_index,
                        "error": outcome.error,
                        "retries": outcome.retry_count,
                    })
            for image_path in discarded_images:
                image_path.unlink(missing_ok=True)

            atomic_write_jsonl(pairs_path, pairs)
            atomic_write_jsonl(failures_path, failures)
            summary = {
                "source_name": SOURCE_NAME,
                "source_url": SOURCE_URL,
                "started_at": started_at,
                "updated_at": utc_now(),
                "target_count": args.num_samples,
                "success_count": len(pairs),
                "failure_count": len(failures),
                "ignored_success_count": ignored_success_count,
                "attempt_count": attempts,
                "last_source_index": last_source_index,
                "workers": args.workers,
                "timeout_seconds": args.timeout,
                "retries_per_candidate": args.retries,
                "max_image_bytes": args.max_image_bytes,
                "preserve_original": True,
                **statistics,
            }
            atomic_write_json(summary_path, summary)

    if candidate_iter is not None:
        candidate_iter.close()
    summary = {
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "started_at": started_at,
        "finished_at": utc_now(),
        "target_count": args.num_samples,
        "success_count": len(pairs),
        "failure_count": len(failures),
        "attempt_count": attempts,
        "last_source_index": last_source_index,
        "workers": args.workers,
        "timeout_seconds": args.timeout,
        "retries_per_candidate": args.retries,
        "max_image_bytes": args.max_image_bytes,
        "preserve_original": True,
        "complete": len(pairs) == args.num_samples,
        **statistics,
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
