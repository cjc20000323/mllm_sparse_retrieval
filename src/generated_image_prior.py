"""Corpus-conditioned synthetic image examples for Stage-3 image priors.

The module owns sampling, image generation, caching and it2t question creation.
The existing reranker remains responsible for the NLL aggregation math.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import gc
import hashlib
import heapq
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from typing import Any, Callable, Iterable, Protocol

from PIL import Image


GENERATED_PRIOR_PRECOMPUTED = "generated_image_precomputed"
GENERATED_PRIOR_ONLINE = "generated_image_online"
GENERATED_PRIOR_MODES = (
    GENERATED_PRIOR_PRECOMPUTED,
    GENERATED_PRIOR_ONLINE,
)
IMAGE_ARTIFACT_VERSION = 1
QUESTION_ARTIFACT_VERSION = 1
QUESTION_PROMPT_VERSION = 2
IMAGE_MODEL_KIND_AUTO = "auto"
IMAGE_MODEL_KIND_SDXL = "sdxl"
IMAGE_MODEL_KIND_REALVISXL = "realvisxl"
IMAGE_MODEL_KIND_ZIMAGE_TURBO = "zimage_turbo"
IMAGE_MODEL_KINDS = (
    IMAGE_MODEL_KIND_AUTO,
    IMAGE_MODEL_KIND_SDXL,
    IMAGE_MODEL_KIND_REALVISXL,
    IMAGE_MODEL_KIND_ZIMAGE_TURBO,
)


def _json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        default=str, allow_nan=False,
    )


def fingerprint(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-._") or "model"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def checkpoint_identity(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise ValueError(f"Generated-prior model path does not exist: {resolved}")
    files = [resolved] if resolved.is_file() else sorted(
        item for item in resolved.rglob("*") if item.is_file()
    )
    manifest = []
    for item in files:
        stat = item.stat()
        manifest.append({
            "name": item.name if resolved.is_file() else item.relative_to(resolved).as_posix(),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    return {
        "path": str(resolved),
        "kind": "file" if resolved.is_file() else "directory",
        "files": manifest,
    }


def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def sample_corpus_text_records(
    records: Iterable[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, str]]:
    """Select unique corpus texts without depending on file iteration order."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Generated-prior source limit must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Generated-prior seed must be an integer")

    unique: dict[str, str] = {}
    for record in records:
        identifier = str(record.get("id", "")).strip()
        text = record.get("text", "")
        if not identifier or not isinstance(text, str) or not text.strip():
            continue
        if identifier in unique:
            raise ValueError(f"Duplicate generated-prior corpus ID: {identifier!r}")
        unique[identifier] = " ".join(text.split())
    if len(unique) < count:
        raise ValueError(
            f"Generated image prior needs {count} corpus texts, but only "
            f"{len(unique)} usable unique records are available"
        )

    ranked = []
    for identifier, text in unique.items():
        order = hashlib.sha256(
            f"generated-image-prior/{seed}/{identifier}".encode("utf-8")
        ).digest()
        ranked.append((order, identifier, text))
    selected = heapq.nsmallest(count, ranked, key=lambda item: (item[0], item[1]))
    return [
        {"id": identifier, "text": text}
        for _, identifier, text in selected
    ]


@dataclass(frozen=True)
class ImageGenerationProfile:
    kind: str
    pipeline_class: str
    dtype: str
    variant: str | None
    steps: int
    guidance_scale: float


IMAGE_GENERATION_PROFILES = {
    IMAGE_MODEL_KIND_SDXL: ImageGenerationProfile(
        kind=IMAGE_MODEL_KIND_SDXL,
        pipeline_class="StableDiffusionXLPipeline",
        dtype="float16",
        variant="fp16",
        steps=25,
        guidance_scale=7.0,
    ),
    IMAGE_MODEL_KIND_REALVISXL: ImageGenerationProfile(
        kind=IMAGE_MODEL_KIND_REALVISXL,
        pipeline_class="StableDiffusionXLPipeline",
        dtype="float16",
        variant="fp16",
        steps=32,
        guidance_scale=5.5,
    ),
    IMAGE_MODEL_KIND_ZIMAGE_TURBO: ImageGenerationProfile(
        kind=IMAGE_MODEL_KIND_ZIMAGE_TURBO,
        pipeline_class="ZImagePipeline",
        dtype="bfloat16",
        variant=None,
        steps=9,
        guidance_scale=0.0,
    ),
}


def _model_index_class_name(model_path: str | Path) -> str | None:
    path = Path(model_path).expanduser().resolve()
    if not path.is_dir():
        return None
    index_path = path / "model_index.json"
    if not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("_class_name")
    return str(value) if value else None


def detect_image_model_kind(
    model_path: str | Path,
    configured_kind: str | None = IMAGE_MODEL_KIND_AUTO,
) -> str:
    kind = str(configured_kind or IMAGE_MODEL_KIND_AUTO).strip().lower()
    if kind != IMAGE_MODEL_KIND_AUTO:
        if kind not in IMAGE_GENERATION_PROFILES:
            raise ValueError(
                f"Unsupported generated-prior image model kind: {configured_kind!r}; "
                f"choose from {', '.join(IMAGE_MODEL_KINDS)}"
            )
        return kind

    pipeline_class = _model_index_class_name(model_path)
    raw_path = Path(model_path).expanduser()
    path_names = {
        raw_path.name.casefold(),
        raw_path.resolve().name.casefold(),
    }
    if pipeline_class == "ZImagePipeline" or any(
        "z-image-turbo" in name for name in path_names
    ):
        return IMAGE_MODEL_KIND_ZIMAGE_TURBO
    if any("realvis" in name for name in path_names):
        return IMAGE_MODEL_KIND_REALVISXL
    return IMAGE_MODEL_KIND_SDXL


def resolve_image_generation_settings(
    model_path: str | Path,
    *,
    model_kind: str | None = IMAGE_MODEL_KIND_AUTO,
    dtype: str | None = "auto",
    variant: str | None = "auto",
    steps: int | str | None = None,
    guidance_scale: float | str | None = None,
) -> tuple[ImageGenerationProfile, dict[str, Any]]:
    resolved_kind = detect_image_model_kind(model_path, model_kind)
    profile = IMAGE_GENERATION_PROFILES[resolved_kind]
    dtype_value = profile.dtype if dtype in (None, "auto") else str(dtype)
    if variant in (None, "auto"):
        variant_value = profile.variant
    elif variant == "":
        variant_value = None
    else:
        variant_value = str(variant)
    steps_value = (
        profile.steps
        if steps in (None, "auto")
        else int(steps)
    )
    guidance_value = (
        profile.guidance_scale
        if guidance_scale in (None, "auto")
        else float(guidance_scale)
    )
    return profile, {
        "model_kind": resolved_kind,
        "dtype": dtype_value,
        "variant": variant_value,
        "steps": steps_value,
        "guidance_scale": guidance_value,
    }


@dataclass(frozen=True)
class ImageGenerationConfig:
    width: int
    height: int
    steps: int
    guidance_scale: float | None
    dtype: str
    variant: str | None
    device: str
    batch_size: int
    negative_prompt: str
    prompt_template: str
    seed: int

    def validate(self) -> None:
        for name in ("width", "height", "steps", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Generated-prior {name} must be a positive integer")
        if self.guidance_scale is not None and (
            not math.isfinite(self.guidance_scale) or self.guidance_scale < 0
        ):
            raise ValueError("Generated-prior guidance scale must be finite and nonnegative")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Generated-prior dtype must be float16, bfloat16 or float32")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("Generated-prior seed must be an integer")
        if "caption" not in _formatter_fields(self.prompt_template):
            raise ValueError("Generated-prior prompt template must contain {caption}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _formatter_fields(template: str) -> set[str]:
    import string

    try:
        return {
            field_name
            for _, field_name, _, _ in string.Formatter().parse(template)
            if field_name is not None
        }
    except ValueError as exc:
        raise ValueError(f"Invalid generated-prior prompt template: {exc}") from exc


def render_generation_prompt(template: str, caption: str) -> str:
    return template.format(caption=caption).strip()


class TextToImageBackend(Protocol):
    def identity(self) -> dict[str, Any]: ...

    def generate(self, prompts: list[str], seed: int) -> list[Image.Image]: ...

    def close(self) -> None: ...


class DiffusersImageGenerator:
    """Lazy local Diffusers text-to-image adapter used by the NPU entry."""

    def __init__(self, model_path: str | Path, config: ImageGenerationConfig):
        self.model_path = Path(model_path).expanduser().resolve()
        config.validate()
        if not self.model_path.exists():
            raise ValueError(f"Generated-prior image model does not exist: {self.model_path}")
        self.config = config
        self._pipe = None
        self._torch = None
        self._identity = {
            "model": checkpoint_identity(self.model_path),
            "diffusers_version": _installed_version("diffusers"),
            "torch_version": _installed_version("torch"),
        }

    def identity(self) -> dict[str, Any]:
        return self._identity

    def _load(self):
        if self._pipe is not None:
            return self._torch, self._pipe

        import torch
        from diffusers import AutoPipelineForText2Image

        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.config.dtype]
        kwargs = {
            "local_files_only": True,
            "use_safetensors": True,
        }
        if self.config.variant:
            kwargs["variant"] = self.config.variant
        pipeline_class_name = _model_index_class_name(self.model_path)
        if pipeline_class_name == "StableDiffusionXLPipeline":
            from diffusers import StableDiffusionXLPipeline

            pipeline_class = StableDiffusionXLPipeline
        elif pipeline_class_name == "ZImagePipeline":
            from diffusers import ZImagePipeline

            pipeline_class = ZImagePipeline
            # Keep Z-Image's documented non-meta loading path for NPU stability.
            kwargs["low_cpu_mem_usage"] = False
        else:
            pipeline_class = AutoPipelineForText2Image
        signature = inspect.signature(pipeline_class.from_pretrained)
        if "dtype" in signature.parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            kwargs["dtype"] = dtype
        else:
            kwargs["torch_dtype"] = dtype
        pipe = pipeline_class.from_pretrained(str(self.model_path), **kwargs)
        pipe = pipe.to(self.config.device)
        pipe.set_progress_bar_config(disable=True)
        self._torch = torch
        self._pipe = pipe
        return torch, pipe

    def generate(self, prompts: list[str], seed: int) -> list[Image.Image]:
        if not prompts:
            return []
        torch, pipe = self._load()
        parameters = inspect.signature(pipe.__call__).parameters

        def add_supported(name: str, value: Any, *, configured: bool = True):
            if name in parameters:
                kwargs[name] = value
            elif configured and value is not None:
                raise ValueError(
                    f"Image pipeline {type(pipe).__name__} does not support {name!r}"
                )

        kwargs: dict[str, Any] = {
            "prompt": prompts[0] if len(prompts) == 1 else prompts,
            "generator": torch.Generator(device="cpu").manual_seed(seed),
        }
        add_supported("width", self.config.width)
        add_supported("height", self.config.height)
        add_supported("num_inference_steps", self.config.steps)
        add_supported("guidance_scale", self.config.guidance_scale)
        if self.config.negative_prompt:
            add_supported("negative_prompt", self.config.negative_prompt)
        with torch.inference_mode():
            output = pipe(**kwargs)
        images = list(getattr(output, "images", output))
        if len(images) != len(prompts):
            raise RuntimeError(
                f"Image pipeline returned {len(images)} images for {len(prompts)} prompts"
            )
        return [image.convert("RGB") for image in images]

    def close(self) -> None:
        if self._pipe is None:
            return
        torch = self._torch
        self._pipe = None
        self._torch = None
        gc.collect()
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _valid_image(path: Path, width: int, height: int) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.size == (width, height) and image.mode == "RGB"
    except Exception:
        return False


def _image_filename(index: int, identifier: str) -> str:
    digest = sha256(identifier.encode("utf-8")).hexdigest()[:16]
    return f"{index:06d}-{digest}.png"


def _save_png_atomic(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
        image.convert("RGB").save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def generate_image_pool(
    sources: list[dict[str, str]],
    *,
    config: ImageGenerationConfig,
    generator: TextToImageBackend,
    artifact_root: str | Path,
    scope: dict[str, Any],
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Generate or reuse one image for each selected corpus text."""
    if not sources:
        raise ValueError("Generated image prior requires a nonempty corpus sample")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("Generated image progress_callback must be callable or None")
    config.validate()
    started = perf_counter()
    total = len(sources)
    batch_size = config.batch_size
    batch_count = (total + batch_size - 1) // batch_size

    def report_progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    cache_payload = {
        "version": IMAGE_ARTIFACT_VERSION,
        "scope": scope,
        "config": config.to_dict(),
        "generator": generator.identity(),
        "sources": sources,
    }
    cache_key = fingerprint(cache_payload)
    directory = (
        Path(artifact_root).expanduser().resolve()
        / "images"
        / cache_key[:2]
        / cache_key
    )
    directory.mkdir(parents=True, exist_ok=True)
    prompts = [
        render_generation_prompt(config.prompt_template, source["text"])
        for source in sources
    ]
    images = [
        directory / _image_filename(index, source["id"])
        for index, source in enumerate(sources)
    ]

    manifest_path = directory / "manifest.json"
    manifest_payload = None
    if manifest_path.is_file():
        try:
            candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
            if candidate.get("cache_key") != cache_key:
                raise ValueError("cache key mismatch")
            rows = candidate.get("images", [])
            if len(rows) != len(sources):
                raise ValueError("image count mismatch")
            for row, path in zip(rows, images):
                if (
                    Path(row["path"]).resolve() != path.resolve()
                    or not path.is_file()
                    or _file_sha256(path) != row["sha256"]
                ):
                    raise ValueError("cached image hash mismatch")
            manifest_payload = candidate
        except Exception:
            manifest_payload = None

    if manifest_payload is None:
        generated_count = 0
        cached_count = 0
        for batch_number, start in enumerate(
            range(0, total, batch_size),
            start=1,
        ):
            stop = min(start + batch_size, len(sources))
            if all(_valid_image(
                images[index], config.width, config.height
            ) for index in range(start, stop)):
                cached_count += stop - start
                report_progress(
                    f"[generated-image-prior] images {stop}/{total}: "
                    f"cached batch {batch_number}/{batch_count} "
                    f"(generated={generated_count}, cached={cached_count}, "
                    f"elapsed={perf_counter() - started:.1f}s)"
                )
                continue
            report_progress(
                f"[generated-image-prior] images {start}/{total}: "
                f"generating images {start + 1}-{stop} "
                f"(batch {batch_number}/{batch_count}, "
                f"generated={generated_count}, cached={cached_count}, "
                f"elapsed={perf_counter() - started:.1f}s)"
            )
            generated = generator.generate(prompts[start:stop], config.seed + start)
            if len(generated) != stop - start:
                raise RuntimeError("Image generator returned the wrong number of images")
            for index, image in zip(range(start, stop), generated):
                if image.size != (config.width, config.height):
                    raise RuntimeError(
                        f"Image generator returned {image.size}; expected "
                        f"{(config.width, config.height)}"
                    )
                _save_png_atomic(images[index], image)
            generated_count += stop - start

        report_progress(
            f"[generated-image-prior] images {total}/{total}: "
            f"validating images and writing manifest "
            f"(generated={generated_count}, cached={cached_count}, "
            f"elapsed={perf_counter() - started:.1f}s)"
        )
        rows = []
        for index, (source, prompt, path) in enumerate(zip(sources, prompts, images)):
            if not _valid_image(path, config.width, config.height):
                raise RuntimeError(f"Generated image is missing or corrupt: {path}")
            # The generator seeds one torch.Generator per batch: config.seed + batch start.
            rows.append({
                "source_id": source["id"],
                "source_text_sha256": sha256(source["text"].encode("utf-8")).hexdigest(),
                "prompt": prompt,
                "seed": config.seed + (index // config.batch_size) * config.batch_size,
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            })
        manifest_payload = {
            **cache_payload,
            "cache_key": cache_key,
            "images": rows,
            "image_artifact_fingerprint": fingerprint(rows),
        }
        _atomic_write_json(manifest_path, manifest_payload)
        report_progress(
            f"[generated-image-prior] images {total}/{total}: complete "
            f"(generated={generated_count}, cached={cached_count}, "
            f"elapsed={perf_counter() - started:.1f}s)"
        )
    else:
        report_progress(
            f"[generated-image-prior] images {total}/{total}: cache hit "
            f"(generated=0, cached={total}, "
            f"elapsed={perf_counter() - started:.1f}s)"
        )

    records = [
        {
            "id": row["source_id"],
            "source_text": source["text"],
            "image_path": row["path"],
            "image_sha256": row["sha256"],
            "generation_prompt": row["prompt"],
            "generation_seed": row["seed"],
        }
        for row, source in zip(manifest_payload["images"], sources)
    ]
    pool = [
        {
            "id": f"generated-image:{row['source_id']}",
            "image": row["path"],
            "text": None,
        }
        for row in manifest_payload["images"]
    ]
    report = {
        "mode": "generated_image",
        "source": "corpus",
        "selected_count": len(sources),
        "generated_count": len(pool),
        "cache_key": cache_key,
        "artifact_dir": str(directory),
        "manifest": str(manifest_path),
        "manifest_fingerprint": manifest_payload["image_artifact_fingerprint"],
        "generator": generator.identity(),
        "generation_config": config.to_dict(),
        "scope": scope,
    }
    return pool, report, records


_WH_WORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
}
_AUX_WORDS = {
    "am", "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "will", "would", "shall", "should", "has", "have", "had", "may", "might",
}


def _quantile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a quantile from an empty list")
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return int(round(ordered[lower] * (1 - weight) + ordered[upper] * weight))


def _sentence_count(text: str) -> int:
    count = len(re.findall(r"[.!?。！？]+", text))
    return max(1, count)


def _question_form(text: str) -> str:
    stripped = text.strip()
    first = re.search(r"[A-Za-z]+", stripped.lower())
    word = first.group(0) if first else ""
    if word in _WH_WORDS:
        return "wh"
    if word in _AUX_WORDS:
        return "polar"
    if "?" in stripped or "？" in stripped:
        return "other-interrogative"
    if word:
        return "other"
    return "non-latin"


def _length_unit(texts: list[str]) -> str:
    whitespace_lengths = [len(text.split()) for text in texts]
    if sum(length >= 2 for length in whitespace_lengths) >= 0.8 * len(texts):
        return "words"
    return "unicode_characters"


def _text_length(text: str, unit: str) -> int:
    if unit == "words":
        return len(text.split())
    return len(re.sub(r"\s+", "", text))


def build_question_style_profile(
    records: Iterable[dict[str, str]],
    *,
    maximum_demonstrations: int = 4,
) -> dict[str, Any]:
    """Infer the question style of the dataset's own query questions."""
    usable = []
    seen = set()
    for record in records:
        identifier = str(record.get("id", ""))
        text = record.get("text", "")
        if not identifier or identifier in seen or not isinstance(text, str) or not text.strip():
            continue
        seen.add(identifier)
        usable.append({"id": identifier, "text": " ".join(text.split())})
    if not usable:
        raise ValueError("Cannot build it2t question style: dataset has no questions")

    unit = _length_unit([record["text"] for record in usable])
    lengths = {record["id"]: _text_length(record["text"], unit) for record in usable}
    sentence_counts = {record["id"]: _sentence_count(record["text"]) for record in usable}
    forms = {record["id"]: _question_form(record["text"]) for record in usable}
    length_values = list(lengths.values())
    sentence_values = list(sentence_counts.values())
    median = _quantile(length_values, 0.5)

    preferred = list(usable)
    preferred.sort(key=lambda record: (
        abs(lengths[record["id"]] - median),
        forms[record["id"]],
        record["id"],
    ))
    demonstrations = []
    used_ids = set()
    for desired_form in Counter(forms.values()).most_common():
        for record in preferred:
            if record["id"] in used_ids or forms[record["id"]] != desired_form[0]:
                continue
            demonstrations.append(record)
            used_ids.add(record["id"])
            break
        if len(demonstrations) >= maximum_demonstrations:
            break
    for record in preferred:
        if len(demonstrations) >= maximum_demonstrations:
            break
        if record["id"] not in used_ids:
            demonstrations.append(record)
            used_ids.add(record["id"])

    openings: Counter[str] = Counter()
    for record in usable:
        openings[" ".join(record["text"].split()[:3]).casefold()] += 1
    opening_phrases = [
        {"phrase": phrase, "fraction": count / len(usable)}
        for phrase, count in openings.most_common(5)
    ]

    form_counts = Counter(forms.values())
    sentence_counts_hist = Counter(sentence_values)
    return {
        "version": 1,
        "question_count": len(usable),
        "length_unit": unit,
        "length_p10": _quantile(length_values, 0.10),
        "length_median": median,
        "length_p90": _quantile(length_values, 0.90),
        "sentence_p10": _quantile(sentence_values, 0.10),
        "sentence_median": _quantile(sentence_values, 0.50),
        "sentence_p90": _quantile(sentence_values, 0.90),
        "modal_sentence_count": sentence_counts_hist.most_common(1)[0][0],
        "modal_sentence_fraction": (
            sentence_counts_hist.most_common(1)[0][1] / len(usable)
        ),
        "question_forms": dict(sorted(form_counts.items())),
        "question_mark_fraction": sum(
            "?" in record["text"] or "？" in record["text"] for record in usable
        ) / len(usable),
        "opening_phrases": opening_phrases,
        "demonstrations": demonstrations,
    }


def _question_constraints(profile: dict[str, Any]) -> tuple[int, int, int, int]:
    minimum_length = max(1, int(math.floor(profile["length_p10"] * 0.5)))
    maximum_length = max(
        minimum_length,
        int(math.ceil(profile["length_p90"] * 1.5)),
    )
    minimum_sentences = max(1, int(profile["sentence_p10"]))
    maximum_sentences = max(
        minimum_sentences,
        int(profile["sentence_p90"]),
    )
    return minimum_length, maximum_length, minimum_sentences, maximum_sentences


def build_question_prompt(
    profile: dict[str, Any],
    *,
    use_demonstrations: bool = True,
    correction: str | None = None,
) -> str:
    if not isinstance(use_demonstrations, bool):
        raise ValueError("Generated-prior question use_demonstrations must be boolean")
    minimum, maximum, min_sentences, max_sentences = _question_constraints(profile)
    forms = ", ".join(
        f"{name}={count}" for name, count in profile["question_forms"].items()
    )
    openings = ", ".join(
        f"{row['phrase']} ({row['fraction']:.0%})"
        for row in profile["opening_phrases"]
    )
    opening_line = f"- Common question openings: {openings}.\n" if openings else ""
    if use_demonstrations:
        question_instruction = (
            "Inspect the image and write one new question of the same kind as "
            "the real dataset questions shown below; "
        )
        demonstrations = "\n".join(
            f"- {record['text']}" for record in profile["demonstrations"]
        )
        demonstrations_section = (
            "Real questions from the dataset (do not copy them):\n"
            f"{demonstrations}\n"
        )
    else:
        question_instruction = (
            "Inspect the image and write one new question that matches the "
            "dataset question style inferred below; "
        )
        demonstrations_section = ""
    body = (
        "<image>\n"
        "You are creating one synthetic example for an image-question retrieval "
        "dataset. "
        + question_instruction +
        "the question may be answerable "
        "from the image alone or may need knowledge beyond the image, whichever "
        "matches the dataset style.\n"
        "Match the dataset question style inferred below:\n"
        f"- Length: median {profile['length_median']} {profile['length_unit']} "
        f"(10th-90th percentile {profile['length_p10']}-{profile['length_p90']}).\n"
        f"- Sentences: target {min_sentences}-{max_sentences}; "
        f"most common is {profile['modal_sentence_count']}.\n"
        f"- Question forms observed in the dataset: {forms}.\n"
        f"- The dataset uses a question mark in {profile['question_mark_fraction']:.0%} "
        "of examples.\n"
        + opening_line
        + demonstrations_section +
        "Return only the new question. Do not include an answer, explanation, title, "
        "bullet, quotation marks, markdown or any discussion of a generated/synthetic "
        "image. Use the same language and interrogative style as the real questions."
    )
    if correction:
        body += (
            "\nYour previous attempt was rejected because "
            f"{correction}. Produce a corrected question that obeys every constraint."
        )
    return body


_FORBIDDEN_QUESTION_PATTERNS = (
    r"\banswer\s*:",
    r"\bexplanation\s*:",
    r"\bquestion\s*:",
    r"\bgenerated\s+image\b",
    r"\bsynthetic\s+image\b",
    r"^```",
)


def validate_generated_question(
    raw: str,
    profile: dict[str, Any],
    *,
    use_demonstrations: bool = True,
) -> str:
    if not isinstance(use_demonstrations, bool):
        raise ValueError("Generated-prior question use_demonstrations must be boolean")
    if not isinstance(raw, str):
        raise ValueError("model did not return text")
    text = " ".join(raw.strip().split())
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    if not text:
        raise ValueError("the question was empty")
    if use_demonstrations:
        normalized_demonstrations = {
            " ".join(record["text"].strip().split()).casefold()
            for record in profile["demonstrations"]
        }
        if text.casefold() in normalized_demonstrations:
            raise ValueError(
                "it copied a real dataset question instead of writing a new one"
            )
    for pattern in _FORBIDDEN_QUESTION_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise ValueError("the output contains a label, explanation or synthetic-image reference")

    minimum, maximum, min_sentences, max_sentences = _question_constraints(profile)
    length = _text_length(text, profile["length_unit"])
    if not minimum <= length <= maximum:
        raise ValueError(
            f"its length was {length} {profile['length_unit']}, outside {minimum}-{maximum}"
        )
    sentences = _sentence_count(text)
    if not min_sentences <= sentences <= max_sentences:
        raise ValueError(f"it had {sentences} sentences, outside {min_sentences}-{max_sentences}")
    if profile["modal_sentence_fraction"] >= 0.8 and sentences != profile["modal_sentence_count"]:
        raise ValueError(
            f"it had {sentences} sentences instead of the corpus mode "
            f"{profile['modal_sentence_count']}"
        )
    if profile["question_mark_fraction"] >= 0.5 and not ("?" in text or "？" in text):
        raise ValueError("it is not written as a question")
    form = _question_form(text)
    if form not in profile["question_forms"]:
        raise ValueError(
            f"its question form {form!r} was not observed in the target corpus"
        )
    return text


def generate_it2t_questions(
    pool: list[dict[str, Any]],
    source_records: list[dict[str, Any]],
    *,
    profile: dict[str, Any],
    question_generator: Callable[[str, str, int], str],
    question_model_identity: dict[str, Any],
    artifact_root: str | Path,
    use_demonstrations: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Generate one image-grounded question for every synthetic it2t example.

    Examples whose question stays invalid after three attempts are dropped
    instead of failing the run, and the manifest is rewritten after every
    example so an interrupted run resumes with only the missing questions.
    """
    if not isinstance(use_demonstrations, bool):
        raise ValueError("Generated-prior question use_demonstrations must be boolean")
    if len(pool) != len(source_records):
        raise ValueError("Generated it2t pool and source records have different lengths")
    if not pool:
        raise ValueError("Generated it2t question creation requires examples")
    images = [
        {
            "source_id": source["id"],
            "source_text_sha256": sha256(source["source_text"].encode("utf-8")).hexdigest(),
            "image_sha256": source["image_sha256"],
        }
        for source in source_records
    ]
    cache_payload = {
        "version": QUESTION_ARTIFACT_VERSION,
        "prompt_version": QUESTION_PROMPT_VERSION,
        "model": question_model_identity,
        "profile": profile,
        "images": images,
    }
    if not use_demonstrations:
        # Preserve existing cache keys for the default demonstration prompt.
        cache_payload["use_demonstrations"] = False
    cache_key = fingerprint(cache_payload)
    directory = (
        Path(artifact_root).expanduser().resolve()
        / "questions"
        / cache_key[:2]
        / cache_key
    )
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    expected_ids = {row["source_id"] for row in images}
    questions: dict[str, str] = {}
    dropped: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if payload.get("cache_key") != cache_key:
                raise ValueError("cache key mismatch")
            if set(payload.get("questions", {})) - expected_ids:
                raise ValueError("question IDs do not match generated images")
            if set(payload.get("dropped", {})) - expected_ids:
                raise ValueError("dropped IDs do not match generated images")
            questions = {
                identifier: validate_generated_question(
                    text,
                    profile,
                    use_demonstrations=use_demonstrations,
                )
                for identifier, text in payload.get("questions", {}).items()
            }
            dropped = dict(payload.get("dropped", {}))
        except Exception:
            questions = {}
            dropped = {}

    remaining = [
        source for source in source_records
        if source["id"] not in questions and source["id"] not in dropped
    ]
    attempts_report = []
    if remaining:
        maximum_tokens = max(
            32,
            min(256, int(math.ceil(profile["length_p90"] * 2 + 16))),
        )
        for source in remaining:
            identifier = source["id"]
            correction = None
            accepted = None
            attempts = []
            for attempt in range(1, 4):
                prompt = build_question_prompt(
                    profile,
                    use_demonstrations=use_demonstrations,
                    correction=correction,
                )
                raw = question_generator(
                    prompt,
                    source["image_path"],
                    maximum_tokens,
                )
                try:
                    accepted = validate_generated_question(
                        raw,
                        profile,
                        use_demonstrations=use_demonstrations,
                    )
                    attempts.append({"attempt": attempt, "accepted": True})
                    break
                except ValueError as exc:
                    correction = str(exc)
                    attempts.append({
                        "attempt": attempt,
                        "accepted": False,
                        "reason": str(exc),
                        "output_sha256": sha256(
                            str(raw).encode("utf-8", errors="replace")
                        ).hexdigest(),
                    })
            if accepted is None:
                dropped[identifier] = {"reason": correction, "attempts": attempts}
            else:
                questions[identifier] = accepted
            attempts_report.append({
                "source_id": identifier,
                "attempts": attempts,
                "dropped": accepted is None,
            })
            _atomic_write_json(
                manifest_path,
                {
                    **cache_payload,
                    "use_demonstrations": use_demonstrations,
                    "cache_key": cache_key,
                    "questions": questions,
                    "dropped": dropped,
                    "attempts": attempts_report,
                },
            )
        if not questions:
            raise ValueError(
                "Could not generate any valid it2t question; all "
                f"{len(dropped)} examples were dropped: "
                + "; ".join(
                    f"{identifier}: {record['reason']}"
                    for identifier, record in sorted(dropped.items())
                )
            )

    updated_pool = []
    updated_records = []
    for pool_row, source in zip(pool, source_records):
        if source["id"] not in questions:
            continue
        question = questions[source["id"]]
        updated_pool.append({
            "id": pool_row["id"],
            "image": source["image_path"],
            "text": question,
        })
        updated_records.append({
            **source,
            "generated_question": question,
        })
    report = {
        "mode": "generated_image",
        "source": "corpus",
        "selected_count": len(images),
        "generated_count": len(updated_pool),
        "cache_key": cache_key,
        "artifact_dir": str(directory),
        "manifest": str(manifest_path),
        "question_model": question_model_identity,
        "style_profile": profile,
        "prompt_version": QUESTION_PROMPT_VERSION,
        "use_demonstrations": use_demonstrations,
        "dropped_count": len(dropped),
        "dropped": sorted(dropped),
    }
    return updated_pool, report, updated_records
