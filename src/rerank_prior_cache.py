"""Persistent, query-independent correction scores for caption reranking.

Only CPU scalar scores are exchanged/stored. The reranker supplies either the
legacy text-only NLL callback or an independently sampled dataset-image
token-probability NLL callback.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import numbers
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# Increment when the definition of the text-only inputs or NLL changes.
CACHE_VERSION = 2
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "rerank_prior"
PRIOR_MODE_TEXT_ONLY = "text_only"
PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED = "dataset_image_precomputed"
PRIOR_MODE_DATASET_IMAGE_ONLINE = "dataset_image_online"
RERANK_PRIOR_MODES = (
    PRIOR_MODE_TEXT_ONLY,
    PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED,
    PRIOR_MODE_DATASET_IMAGE_ONLINE,
)
DATASET_IMAGE_PRIOR_MODES = RERANK_PRIOR_MODES[1:]
DATASET_IMAGE_PRIOR_TEMPLATES = ("what_caption_generation", "caption_generation")
DATASET_IMAGE_PRIOR_SCORING = "dataset_image_mean_token_probability_nll_v1"
DATASET_IMAGE_PAIR_PRIOR_SCORING = "dataset_image_pair_mean_token_probability_nll_v1"
PER_EXAMPLE_PRIOR_VERSION = 1
PER_EXAMPLE_STORAGE = "npz_flat_token_log_probabilities_v1"
PER_EXAMPLE_AGGREGATION = "probability_space_mean_token_nll_v1"


@dataclass(frozen=True)
class DetailedPriorScore:
    """One candidate's full-example prior and the data for any prefix count."""

    mean_nll: float
    example_mean_nll: tuple[float, ...]
    token_log_probabilities: np.ndarray


def aggregate_prior_log_probabilities(
    token_log_probabilities: np.ndarray,
    example_count: int | None = None,
) -> tuple[float, np.ndarray]:
    """Apply the existing token-probability average to an example prefix."""
    values = np.asarray(token_log_probabilities, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(
            "Per-example token log-probabilities must have shape [examples, tokens]"
        )
    if not np.isfinite(values).all():
        raise ValueError("Per-example token log-probabilities contain non-finite values")
    count = values.shape[0] if example_count is None else example_count
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= values.shape[0]:
        raise ValueError(
            f"Prior average example count must be between 1 and {values.shape[0]}"
        )
    selected = values[:count].astype(np.float64, copy=False)
    log_mean_probability = np.logaddexp.reduce(selected, axis=0) - math.log(count)
    per_example = -selected.mean(axis=1)
    return float(-log_mean_probability.mean()), per_example


def validate_prior_cache_options(enabled, modify_type, template, task_type, query_type,
                                 rerank_type="pointwise"):
    if not enabled:
        return
    if task_type != "it2t" and not (task_type == "ir" and query_type == "image"):
        raise ValueError(
            "Prior caching supports only the existing image-to-text and "
            "image-text-to-text correction branches"
        )
    if "caption_generation" not in template or rerank_type != "pointwise":
        raise ValueError("Prior caching requires pointwise caption_generation reranking")
    if modify_type != "modify_single":
        raise ValueError("--use_rerank_prior_cache requires --modify_type=modify_single")


def validate_rerank_prior_options(mode, modify_type, template, task_type, query_type,
                                  rerank_type="pointwise"):
    if mode not in RERANK_PRIOR_MODES:
        raise ValueError(f"Unsupported rerank prior mode: {mode!r}")
    if mode == PRIOR_MODE_TEXT_ONLY:
        return
    if task_type != "it2t" and not (task_type == "ir" and query_type == "image"):
        raise ValueError(
            "Dataset-image reranking priors support only image-to-text IR and it2t"
        )
    if template not in DATASET_IMAGE_PRIOR_TEMPLATES:
        raise ValueError(
            "Dataset-image reranking priors support only what_caption_generation "
            "and caption_generation"
        )
    if rerank_type != "pointwise":
        raise ValueError("Dataset-image reranking priors require pointwise reranking")
    if modify_type != "modify_single":
        raise ValueError("Dataset-image reranking priors require modify_single scoring")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=str, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def candidate_key(candidate_id):
    # Do not conflate an integer ID with a textual ID of the same spelling.
    if isinstance(candidate_id, str):
        return _json(["str", str(candidate_id)])
    if isinstance(candidate_id, numbers.Integral) and not isinstance(candidate_id, bool):
        return _json(["int", int(candidate_id)])
    return _json([type(candidate_id).__name__, candidate_id])


def _configuration(value):
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return {key: _configuration(item) for key, item in vars(value).items()
                if not key.startswith("_")}
    if isinstance(value, dict):
        return {key: _configuration(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_configuration(item) for item in value]
    return value


def _image_preprocessing_metadata(model, processor, image_mode):
    """Describe inputs that can change dataset-image prior scores."""
    image_processor = getattr(processor, "image_processor", None)
    config = None
    if callable(getattr(image_processor, "to_dict", None)):
        config = _configuration(image_processor)
    else:
        source = image_processor if image_processor is not None else processor
        values = {
            name: getattr(source, name)
            for name in (
                "do_resize", "size", "crop_size", "resample", "do_center_crop",
                "do_rescale", "rescale_factor", "do_normalize", "image_mean",
                "image_std", "do_convert_rgb", "do_pad", "do_crop", "min_pixels",
                "max_pixels", "patch_size", "temporal_patch_size", "merge_size",
            )
            if getattr(source, name, None) is not None
        }
        config = _configuration(values) if values else None
    return {
        "processor_class": type(image_processor).__qualname__ if image_processor is not None else None,
        "image_mode": image_mode,
        "image_processor": config,
        "resolution": _configuration(getattr(model, "_llava_resolution_report", None)),
    }


def _checkpoint(path, revision=None):
    path = str(path or "")
    resolved = Path(path).expanduser()
    if not path or not resolved.exists():
        return {"name": path, "revision": revision}
    resolved = resolved.resolve()
    files = [resolved] if resolved.is_file() else sorted(
        item for item in resolved.rglob("*")
        if item.is_file() and item.suffix.lower() in
        {".safetensors", ".bin", ".pt", ".pth", ".json", ".model", ".txt", ".tiktoken"}
    )
    manifest = []
    for item in files:
        stat = item.stat()
        entry = {"name": item.name if resolved.is_file() else item.relative_to(resolved).as_posix(),
                 "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if item.suffix.lower() in {".json", ".model", ".txt", ".tiktoken"}:
            entry["sha256"] = hashlib.sha256(item.read_bytes()).hexdigest()
        manifest.append(entry)
    return {"path": str(resolved), "revision": revision, "files": manifest}


def prior_metadata(model, processor, model_args, training_args, data_args, *, dataset,
                   query_type, template_name, prefix, candidates,
                   prior_mode=PRIOR_MODE_TEXT_ONLY, example_manifest=None,
                   example_sampling=None, image_mode=None, example_source=None):
    tokenizer = getattr(processor, "tokenizer", processor)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    backend_state = json.loads(backend.to_str()) if backend is not None else None
    if backend_state is not None:
        # Fast tokenizers retain the most recent batch's padding/truncation
        # settings. These are not model identity and must not key the cache.
        backend_state.pop("padding", None)
        backend_state.pop("truncation", None)
    tokenizer_state = {
        "class": type(tokenizer).__qualname__,
        "backend": backend_state,
        "settings": {name: getattr(tokenizer, name, None) for name in (
            "bos_token_id", "eos_token_id", "pad_token_id", "padding_side", "truncation_side",
            "model_max_length", "chat_template", "init_kwargs",
        )},
    }
    if backend is None and callable(getattr(tokenizer, "get_vocab", None)):
        tokenizer_state["vocab"] = tokenizer.get_vocab()
    config = getattr(model, "config", None)
    lora = bool(getattr(model_args, "lora", False))
    metadata = {
        "version": CACHE_VERSION,
        "scoring": "existing_text_only_mean_target_nll_v1",
        "model": _checkpoint(getattr(model_args, "model_name_or_path", ""),
                             getattr(config, "_commit_hash", None)),
        "model_class": type(model).__qualname__,
        "model_config": _configuration(config),
        "lora": _checkpoint(getattr(model_args, "lora_model_path", None)) if lora else None,
        "output_head": {"clustered": bool(getattr(model_args, "use_output_embedding_cluster", False)),
                        "cluster_sum": getattr(model_args, "cluster_sum", None)
                        if getattr(model_args, "use_output_embedding_cluster", False) else None},
        "dtype": str(getattr(model, "dtype", None)),
        "attention_implementation": getattr(config, "_attn_implementation", None),
        "fp16_autocast": bool(getattr(training_args, "fp16", False)),
        "bf16": bool(getattr(training_args, "bf16", False)),
        "processor_class": type(processor).__qualname__,
        "tokenizer": fingerprint(tokenizer_state),
        "transformers_version": importlib.metadata.version("transformers"),
        "dataset": dataset,
        "split": getattr(data_args, "dataset_split", "unspecified"),
        "task_type": training_args.task_type,
        "query_type": query_type,
        "template_name": template_name,
        "prefix": prefix,
        "candidate_count": len(candidates),
        "candidates_sha256": fingerprint(candidates),
    }
    if prior_mode != PRIOR_MODE_TEXT_ONLY:
        if example_manifest is None or example_sampling is None:
            raise ValueError(
                "Dataset-image prior metadata requires its example manifest and sampling configuration"
            )
        metadata.update(
            scoring=(DATASET_IMAGE_PAIR_PRIOR_SCORING
                     if training_args.task_type == "it2t"
                     else DATASET_IMAGE_PRIOR_SCORING),
            prior_mode=prior_mode,
            image_processing=_image_preprocessing_metadata(
                model, processor, image_mode,
            ),
            example_manifest=example_manifest,
            example_sampling=example_sampling,
            example_count=len(example_manifest),
        )
        if example_source is not None:
            metadata["example_source"] = example_source
    return metadata


class PriorCacheCollectives:
    def __init__(self):
        import torch.distributed as dist
        self.dist = dist
        self.distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1

    def broadcast(self, value):
        packet = [value if self.rank == 0 else None]
        if self.distributed:
            self.dist.broadcast_object_list(packet, src=0)
        return packet[0]

    def gather(self, value):
        if not self.distributed:
            return [value]
        values = [None] * self.world_size
        self.dist.all_gather_object(values, value)
        return values


def _slug(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "unknown"


def prior_cache_path(root, metadata, digest=None):
    root = Path(root).expanduser()
    if digest is None:
        digest = fingerprint(metadata)
    model = metadata["model"]
    model_name = Path(model.get("path") or model.get("name") or "model").name
    source = metadata.get("example_source")
    source_segments = []
    if source and source.get("mode") == "open_domain":
        root_hash = hashlib.sha256(
            str(source["root"]).encode("utf-8")
        ).hexdigest()[:8]
        source_segments = [
            (
                f"prior-{_slug(source['source'])}-"
                f"n{int(source['selected_count'])}-{root_hash}"
            )
        ]
    return (
        root
        / _slug(model_name)
        / _slug(metadata["dataset"])
        / _slug(metadata["split"])
        / Path(*source_segments)
        / f"{digest}.json"
    ).resolve()


def _validated_scores(entries, candidates, *, detailed=False, example_count=None):
    expected = {key: hashlib.sha256(text.encode("utf-8")).hexdigest() for key, text in candidates}
    if len(expected) != len(candidates) or len(entries) != len(expected):
        raise ValueError("Prior cache has duplicate or missing candidate IDs")
    scores = {}
    for entry in entries:
        key, score = entry["key"], entry["mean_nll"]
        if key in scores or key not in expected or entry["text_sha256"] != expected[key]:
            raise ValueError("Prior cache candidate IDs/texts do not match the current corpus")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Prior cache contains an invalid correction score")
        if detailed:
            values = entry.get("example_mean_nll")
            if (
                not isinstance(values, list)
                or len(values) != example_count
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in values
                )
            ):
                raise ValueError(
                    "Prior cache contains invalid per-example correction scores"
                )
        scores[key] = float(score)
    return scores


def _atomic_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_save_npz(path: Path, payload: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, path)
        return digest
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _detail_payload(entries, details) -> dict[str, np.ndarray]:
    if len(entries) != len(details):
        raise ValueError("Prior entries and per-example details have different lengths")
    if not details:
        return {
            "candidate_keys": np.asarray([], dtype=str),
            "example_mean_nll": np.empty((0, 0), dtype=np.float32),
            "flat_token_log_probabilities": np.empty((0,), dtype=np.float32),
            "candidate_offsets": np.asarray([0], dtype=np.int64),
            "candidate_token_counts": np.asarray([], dtype=np.int32),
            "example_count": np.asarray(0, dtype=np.int32),
        }
    example_counts = {len(detail.example_mean_nll) for detail in details}
    if len(example_counts) != 1:
        raise ValueError("Detailed priors disagree about the selected example count")
    example_count = example_counts.pop()
    flat = []
    offsets = [0]
    token_counts = []
    scalar_rows = []
    for detail in details:
        values = np.asarray(detail.token_log_probabilities, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != example_count or values.shape[1] < 1:
            raise ValueError("Invalid detailed prior token matrix")
        scalars = np.asarray(detail.example_mean_nll, dtype=np.float32)
        if scalars.shape != (example_count,) or not np.isfinite(scalars).all():
            raise ValueError("Invalid per-example scalar prior values")
        if not np.isfinite(values).all():
            raise ValueError("Detailed prior contains non-finite log-probabilities")
        flat.append(values.reshape(-1))
        offsets.append(offsets[-1] + values.size)
        token_counts.append(values.shape[1])
        scalar_rows.append(scalars)
    return {
        "candidate_keys": np.asarray([entry["key"] for entry in entries], dtype=str),
        "example_mean_nll": np.stack(scalar_rows, axis=0),
        "flat_token_log_probabilities": np.concatenate(flat),
        "candidate_offsets": np.asarray(offsets, dtype=np.int64),
        "candidate_token_counts": np.asarray(token_counts, dtype=np.int32),
        "example_count": np.asarray(example_count, dtype=np.int32),
    }


def _load_detail_payload(path: Path, expected_sha256: str, entries, example_count: int):
    if not path.is_file():
        raise ValueError(f"Per-example prior sidecar is missing: {path}")
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"Per-example prior sidecar checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as payload:
        keys = payload["candidate_keys"].tolist()
        offsets = payload["candidate_offsets"].astype(np.int64, copy=True)
        token_counts = payload["candidate_token_counts"].astype(np.int32, copy=True)
        flat = payload["flat_token_log_probabilities"].astype(np.float32, copy=True)
        example_mean = payload["example_mean_nll"].astype(np.float32, copy=True)
        stored_count = int(payload["example_count"])
    if stored_count != example_count:
        raise ValueError("Per-example sidecar example count does not match metadata")
    if keys != [entry["key"] for entry in entries]:
        raise ValueError("Per-example sidecar candidate order does not match entries")
    if len(offsets) != len(entries) + 1 or offsets[0] != 0 or offsets[-1] != flat.size:
        raise ValueError("Per-example sidecar offsets are invalid")
    if np.any(np.diff(offsets) < 0) or np.any(token_counts < 1):
        raise ValueError("Per-example sidecar token lengths are invalid")
    if example_mean.shape != (len(entries), example_count):
        raise ValueError("Per-example scalar matrix shape is invalid")
    for index, entry in enumerate(entries):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        row = flat[start:stop].reshape(example_count, int(token_counts[index]))
        entry_scalars = np.asarray(entry.get("example_mean_nll", []), dtype=np.float32)
        if entry_scalars.shape != (example_count,) or not np.allclose(
            example_mean[index], entry_scalars, rtol=0, atol=1e-5
        ):
            raise ValueError("JSON and sidecar per-example scalar priors disagree")
        full_score, _ = aggregate_prior_log_probabilities(row, example_count)
        if not math.isclose(full_score, float(entry["mean_nll"]), rel_tol=0, abs_tol=1e-4):
            raise ValueError("Stored aggregate prior and token log-probabilities disagree")
    return {
        "keys": keys,
        "offsets": offsets,
        "token_counts": token_counts,
        "flat": flat,
        "example_mean_nll": example_mean,
        "example_count": example_count,
    }


def _aggregate_loaded_prior(detail_payload, example_count: int) -> dict[str, float]:
    offsets = detail_payload["offsets"]
    counts = detail_payload["token_counts"]
    flat = detail_payload["flat"]
    keys = detail_payload["keys"]
    stored_count = detail_payload["example_count"]
    scores = {}
    for index, key in enumerate(keys):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        values = flat[start:stop].reshape(stored_count, int(counts[index]))
        score, _ = aggregate_prior_log_probabilities(values, example_count)
        scores[key] = score
    return scores


def save_detailed_prior_snapshot(
    directory: str | Path,
    entries: list[dict[str, Any]],
    details: list[DetailedPriorScore],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Persist one detailed prior snapshot, used by online scoring artifacts."""
    directory = Path(directory).expanduser().resolve()
    if not details:
        raise ValueError("Cannot save an empty detailed prior snapshot")
    payload = _detail_payload(entries, details)
    npz_path = directory / "per_example.npz"
    manifest_path = directory / "manifest.json"
    detail_sha = _atomic_save_npz(npz_path, payload)
    manifest = {
        "version": PER_EXAMPLE_PRIOR_VERSION,
        "storage": PER_EXAMPLE_STORAGE,
        "aggregation": PER_EXAMPLE_AGGREGATION,
        "metadata": metadata,
        "entries": entries,
        "entries_sha256": fingerprint(entries),
        "detail_file": npz_path.name,
        "detail_sha256": detail_sha,
    }
    _atomic_save(manifest_path, manifest)
    return {
        "manifest": str(manifest_path),
        "detail_file": str(npz_path),
        "detail_sha256": detail_sha,
        "candidate_count": len(entries),
        "example_count": int(payload["example_count"]),
    }


def load_or_build_prior_cache(
    metadata,
    candidates,
    score_batch,
    batch_size,
    *,
    cache_dir=None,
    collectives=None,
    progress_factory=None,
    detailed_prior=False,
    average_examples=0,
):
    """All ranks enter; detailed image priors also persist every example prefix input."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Prior cache batch size must be a positive integer")
    if isinstance(average_examples, bool) or not isinstance(average_examples, int) or average_examples < 0:
        raise ValueError("Prior average example count must be a nonnegative integer")
    metadata = dict(metadata)
    example_count = None
    if detailed_prior:
        example_count = metadata.get("example_count")
        if isinstance(example_count, bool) or not isinstance(example_count, int) or example_count < 1:
            raise ValueError("Detailed prior cache requires a positive example_count")
        if average_examples > example_count:
            raise ValueError(
                f"Prior average example count {average_examples} exceeds selected examples {example_count}"
            )
        metadata["per_example_prior"] = {
            "version": PER_EXAMPLE_PRIOR_VERSION,
            "storage": PER_EXAMPLE_STORAGE,
            "aggregation": PER_EXAMPLE_AGGREGATION,
            "example_count": example_count,
        }
    elif average_examples:
        raise ValueError("average_examples is only supported by detailed image priors")

    started = time.perf_counter()
    group = collectives if collectives is not None else PriorCacheCollectives()
    digest = fingerprint(metadata)
    digests = group.gather(digest)
    if any(item != digest for item in digests):
        raise ValueError("Ranks disagree about the model/template/candidate pool for the prior cache")
    root = Path(cache_dir).expanduser() if cache_dir else DEFAULT_CACHE_DIR
    path = prior_cache_path(root, metadata, digest)
    detail_path = path.with_suffix(".per_example.npz")
    packet = None
    if group.rank == 0:
        read_started = time.perf_counter()
        try:
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload["fingerprint"] != digest or _json(payload["metadata"]) != _json(metadata):
                raise ValueError("Prior cache metadata mismatch")
            if payload["entries_sha256"] != fingerprint(payload["entries"]):
                raise ValueError("Prior cache score checksum mismatch")
            if detailed_prior:
                if payload.get("detail_file") != detail_path.name:
                    raise ValueError("Detailed prior cache sidecar reference is missing")
                loaded = _load_detail_payload(
                    detail_path,
                    payload.get("detail_sha256"),
                    payload["entries"],
                    example_count,
                )
                full_scores = _validated_scores(
                    payload["entries"],
                    candidates,
                    detailed=True,
                    example_count=example_count,
                )
                scores = (
                    full_scores
                    if average_examples in {0, example_count}
                    else _aggregate_loaded_prior(loaded, average_examples)
                )
            else:
                scores = _validated_scores(payload["entries"], candidates)
            packet = {"hit": True, "scores": scores, "load_seconds": time.perf_counter() - read_started}
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            packet = {"hit": False, "reason": f"{type(exc).__name__}: {exc}", "load_seconds": 0.0}
    packet = group.broadcast(packet)
    precompute_seconds = 0.0
    if packet["hit"]:
        scores = packet["scores"]
    else:
        local = candidates[group.rank::group.world_size]
        entries, details, error = [], [], None
        local_shard = None
        build_started = time.perf_counter()
        try:
            progress = progress_factory(
                total=len(local), desc=f"[prior-cache][rank={group.rank}] {metadata['dataset']}/{metadata['split']}",
                unit="candidate", dynamic_ncols=True, position=group.rank,
            ) if progress_factory is not None else None
            try:
                for start in range(0, len(local), batch_size):
                    batch = local[start:start + batch_size]
                    values = score_batch(batch)
                    if len(values) != len(batch):
                        raise ValueError("Prior model must return one NLL per candidate")
                    for (key, text), value in zip(batch, values):
                        if detailed_prior:
                            if not isinstance(value, DetailedPriorScore):
                                raise ValueError("Detailed prior callback returned an invalid score")
                            scalar_values = [float(item) for item in value.example_mean_nll]
                            if (
                                isinstance(value.mean_nll, bool)
                                or not math.isfinite(float(value.mean_nll))
                                or len(scalar_values) != example_count
                                or any(not math.isfinite(item) for item in scalar_values)
                            ):
                                raise ValueError("Detailed prior returned invalid scalar scores")
                            entries.append({
                                "key": key,
                                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "mean_nll": float(value.mean_nll),
                                "example_mean_nll": scalar_values,
                            })
                            details.append(value)
                        else:
                            if isinstance(value, bool) or not isinstance(value, (int, float)):
                                raise ValueError("Prior model returned an invalid NLL")
                            if not math.isfinite(float(value)):
                                raise ValueError("Prior model returned a non-finite NLL")
                            entries.append({
                                "key": key,
                                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "mean_nll": float(value),
                            })
                    if progress is not None:
                        progress.update(len(batch))
                if detailed_prior and details:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    local_shard = path.parent / (
                        f".{path.name}.rank-{group.rank}-{os.getpid()}.npz"
                    )
                    _atomic_save_npz(local_shard, _detail_payload(entries, details))
            finally:
                if progress is not None:
                    progress.close()
        except Exception as exc:
            error = f"rank {group.rank}: {type(exc).__name__}: {exc}"
        shard_sha = (
            hashlib.sha256(local_shard.read_bytes()).hexdigest()
            if local_shard is not None and local_shard.is_file() else None
        )
        reports = group.gather({
            "entries": entries,
            "detail_shard": None if local_shard is None else str(local_shard),
            "detail_shard_sha256": shard_sha,
            "error": error,
            "seconds": time.perf_counter() - build_started,
        })
        failures = [item["error"] for item in reports if item["error"]]
        try:
            if failures:
                raise RuntimeError("Prior precomputation failed: " + "; ".join(failures))
            precompute_seconds = max(item["seconds"] for item in reports)
            completed = None
            if group.rank == 0:
                try:
                    merged = [entry for item in reports for entry in item["entries"]]
                    merged_details = []
                    if detailed_prior:
                        for item in reports:
                            shard = item["detail_shard"]
                            if shard is None:
                                continue
                            shard_entries = item["entries"]
                            loaded_shard = _load_detail_payload(
                                Path(shard),
                                item["detail_shard_sha256"],
                                shard_entries,
                                example_count,
                            )
                            offsets = loaded_shard["offsets"]
                            counts = loaded_shard["token_counts"]
                            for index in range(len(shard_entries)):
                                start = int(offsets[index])
                                stop = int(offsets[index + 1])
                                matrix = loaded_shard["flat"][start:stop].reshape(
                                    example_count,
                                    int(counts[index]),
                                )
                                merged_details.append(DetailedPriorScore(
                                    mean_nll=float(shard_entries[index]["mean_nll"]),
                                    example_mean_nll=tuple(
                                        float(value)
                                        for value in loaded_shard["example_mean_nll"][index]
                                    ),
                                    token_log_probabilities=matrix,
                                ))
                        if len(merged_details) != len(merged):
                            raise ValueError("Detailed prior shards lost candidate coverage")
                        detail_sha = _atomic_save_npz(
                            detail_path,
                            _detail_payload(merged, merged_details),
                        )
                    else:
                        detail_sha = None
                    full_scores = _validated_scores(
                        merged,
                        candidates,
                        detailed=detailed_prior,
                        example_count=example_count,
                    )
                    if detailed_prior and average_examples not in {0, example_count}:
                        loaded = _load_detail_payload(
                            detail_path,
                            detail_sha,
                            merged,
                            example_count,
                        )
                        scores = _aggregate_loaded_prior(loaded, average_examples)
                    else:
                        scores = full_scores
                    cache_payload = {
                        "fingerprint": digest,
                        "metadata": metadata,
                        "entries": merged,
                        "entries_sha256": fingerprint(merged),
                        "precompute_seconds": precompute_seconds,
                    }
                    if detailed_prior:
                        cache_payload.update(
                            detail_file=detail_path.name,
                            detail_sha256=detail_sha,
                        )
                    _atomic_save(path, cache_payload)
                    completed = {"scores": scores, "error": None}
                except Exception as exc:
                    completed = {"error": f"{type(exc).__name__}: {exc}"}
            completed = group.broadcast(completed)
            if completed["error"] is not None:
                raise RuntimeError("Could not finalize prior cache: " + completed["error"])
            scores = completed["scores"]
        finally:
            if local_shard is not None and local_shard.exists():
                local_shard.unlink()
    report = {
        "enabled": True, "cache_hit": packet["hit"], "cache_path": str(path),
        "fingerprint": digest, "candidate_count": len(candidates), "world_size": group.world_size,
        "precompute_seconds": precompute_seconds, "load_seconds": packet["load_seconds"],
        "prepare_seconds": time.perf_counter() - started,
        "time_unit": "seconds", "scoring": metadata["scoring"],
        "timing_scope": "offline cache preparation; excluded from online reranking/ETA compute, included in whole-run wall time",
    }
    if detailed_prior:
        report.update(
            detail_file=str(detail_path),
            detail_sha256=(
                hashlib.sha256(detail_path.read_bytes()).hexdigest()
                if group.rank == 0 and detail_path.is_file()
                else None
            ),
            prior_detail_file=str(detail_path),
            prior_detail_sha256=(
                hashlib.sha256(detail_path.read_bytes()).hexdigest()
                if group.rank == 0 and detail_path.is_file()
                else None
            ),
            example_count=example_count,
            average_example_count=(
                example_count if average_examples == 0 else average_examples
            ),
            per_example_prior_version=PER_EXAMPLE_PRIOR_VERSION,
            prior_aggregation_version=PER_EXAMPLE_AGGREGATION,
        )
    if group.rank == 0:
        print(f"[prior-cache] {'hit' if packet['hit'] else 'built'}: candidates={len(candidates)}, "
              f"precompute={precompute_seconds:.3f}s, load={packet['load_seconds']:.3f}s; {path}")
    return scores, report
