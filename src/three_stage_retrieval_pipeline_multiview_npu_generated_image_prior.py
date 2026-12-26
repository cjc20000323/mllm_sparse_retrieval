"""Ascend NPU multiview pipeline with corpus-generated image priors.

This is a fork of ``three_stage_retrieval_pipeline_multiview_npu``. Retrieval,
view selection, reranking and output handling are preserved. Stage-3 image
priors are built from corpus texts converted to images by a local generator.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import gc
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp, TemporaryDirectory
from time import perf_counter
import traceback
from types import SimpleNamespace
from typing import Any, Callable, cast, TypeVar


# Some torch_npu kernels require concrete shapes. Keep this eager pipeline out of
# Dynamo's symbolic-shape path unless the caller explicitly opts back in.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _enable_ascend_npu():
    """Activate torch_npu's compatibility layer before importing any torch code."""

    try:
        import torch
        import torch_npu
        from torch_npu.contrib import transfer_to_npu
    except ImportError as exc:
        raise RuntimeError(
            "This entry point requires PyTorch with torch_npu and "
            "torch_npu.contrib.transfer_to_npu."
        ) from exc
    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is available to the current process.")
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        # Also cover launchers that imported torch before executing this entry.
        import torch._dynamo
        torch._dynamo.config.disable = True
    return torch, torch_npu, transfer_to_npu


# Keep the imported modules alive and install the compatibility patches before
# NumPy, Transformers, Accelerate, or any local module can import PyTorch.
_TORCH, _TORCH_NPU, _TRANSFER_TO_NPU = _enable_ascend_npu()

import numpy as np
from generated_image_prior import (
    DiffusersImageGenerator,
    GENERATED_PRIOR_MODES,
    GENERATED_PRIOR_ONLINE,
    GENERATED_PRIOR_PRECOMPUTED,
    IMAGE_MODEL_KINDS,
    ImageGenerationConfig,
    build_question_style_profile,
    checkpoint_identity as generated_checkpoint_identity,
    generate_image_pool,
    generate_it2t_questions,
    resolve_image_generation_settings,
    sample_corpus_text_records,
)
from rerank_prior_cache import (
    DEFAULT_CACHE_DIR as DEFAULT_RERANK_PRIOR_CACHE_DIR,
    PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED,
    PRIOR_MODE_TEXT_ONLY,
    validate_rerank_prior_options,
)
from view_position_mode import (
    DEFAULT_VIEW_POSITION_MODE,
    TARGET_LLAVA_FAMILIES,
    normalize_view_position_mode,
)


GENERATED_RERANK_PRIOR_MODES = (
    PRIOR_MODE_TEXT_ONLY,
    *GENERATED_PRIOR_MODES,
)
_REQUESTED_IMAGE_SETTINGS_ATTR = "_rerank_prior_image_requested_settings"
_RESOLVED_IMAGE_KIND_ATTR = "_rerank_prior_image_resolved_kind"


def _auto_or_int(value):
    return None if str(value).strip().lower() == "auto" else int(value)


def _auto_or_float(value):
    return None if str(value).strip().lower() == "auto" else float(value)


def shared_prior_mode(value: str) -> str:
    if value == GENERATED_PRIOR_PRECOMPUTED:
        return PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED
    if value == GENERATED_PRIOR_ONLINE:
        return "dataset_image_online"
    if value == PRIOR_MODE_TEXT_ONLY:
        return PRIOR_MODE_TEXT_ONLY
    raise ValueError(f"Unsupported generated-image prior mode: {value!r}")


TASKS = {
    "flickr": "ir", "coco": "ir",
    "CUHK-PEDES": "tbpr", "ICFG-PEDES": "tbpr", "RSTPReid": "tbpr",
    "webqa": "t2it", "remuq": "it2t", "llava": "it2t",
}
QUERY_TYPES = {"ir": ("image", "text"), "tbpr": ("text",), "t2it": ("text",), "it2t": ("image",)}
DEFAULT_TBPR_TYPE = "type"
TEXT_ENCODING_VERSION = 1
IMAGE_ENCODING_VERSION = 2
STAGE1_RAW_BUNDLE_VERSION = 1
STAGE2_ENCODING_BUNDLE_VERSION = 1
STAGE2_VIEWS_FILE = "views.npy"
STAGE2_VIEW_SUMS_FILE = "view_sums.npy"
STAGE2_PACKED_WHOLE_FILE = "packed_whole_raw.npy"
WHOLE_SOURCE_NONE = "none"
WHOLE_SOURCE_STAGE1 = "stage1_whole"
WHOLE_SOURCE_STAGE2 = "stage2_packed_whole"
MEAN_WITH_WHOLE = "mean_views_with_whole"
MEAN_SCORERS = ("mean_views", MEAN_WITH_WHOLE)
THREE_STAGE = "three_stage"
MEAN_FIRST = "mean_first"
RETRIEVAL_ORDERS = (THREE_STAGE, MEAN_FIRST)
VIEW_SCORERS_WITH_WHOLE = {"aligned_with_whole": "aligned", "maxsim_with_whole": "maxsim"}
STAGE2_SCORERS = ("aligned", "maxsim", *VIEW_SCORERS_WITH_WHOLE, *MEAN_SCORERS)
WHOLE_SCORERS = (MEAN_WITH_WHOLE, *VIEW_SCORERS_WITH_WHOLE)
RETRIEVAL_ACTIONS = ("encode", "prepare", "search", "all")
VIEW_SELECTION_MODES = ("probability_mass", "all")
VIEW_SELECTION_SAMPLING_POLICIES = (
    "legacy",
    "corpus_multiround",
    "corpus_single_fixed",
    "corpus_single_auto",
)
ALL_VIEWS_STRATEGY = "all_hierarchical_views"
ResultT = TypeVar("ResultT")

# Server deployment layout:
#   <deployment>/mllm_cross_modal_retrieval/src/<this file>
#   <deployment>/checkpoints/
#   <deployment>/data/
#
# The existing dataset loader historically names its parent container
# ``data_root`` and appends ``data/`` itself.  Keep that contract so all shared
# loading and artifact code stays untouched.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEPLOYMENT_ROOT = _PROJECT_ROOT.parent
DEFAULT_DATA_ROOT = _DEPLOYMENT_ROOT
DEFAULT_RETRIEVAL_MODEL = (
    _DEPLOYMENT_ROOT / "checkpoints" / "llava-hf-llava-v1.6-mistral-7b-hf"
)
DEFAULT_DATASET_NAME = "flickr"


@dataclass(frozen=True)
class Stage2BatchEncoding:
    """All corpus/query representations derived from one packed Stage 2 forward."""

    views: np.ndarray
    view_sums: np.ndarray
    packed_whole: np.ndarray


def absolute_path_without_resolving(path):
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else (Path.cwd() / expanded).absolute()


def stage2_scorer_names(args) -> tuple[str, ...]:
    """Return the ordered scorer list while accepting legacy single-scorer namespaces."""
    configured = getattr(args, "stage2_scorers", None)
    if configured:
        scorers = tuple(str(scorer) for scorer in configured)
    else:
        legacy = getattr(args, "stage2_scorer", "aligned")
        scorers = (str(legacy or "aligned"),)
    if len(set(scorers)) != len(scorers):
        raise ValueError("Stage 2 scorer values must be unique")
    return scorers


def stage2_scorer_namespaces(args) -> list[argparse.Namespace]:
    """Build isolated argument namespaces in the requested execution order."""
    scorers = stage2_scorer_names(args)
    if len(scorers) == 1:
        args.stage2_scorer = scorers[0]
        args.stage2_scorers = scorers
        return [args]
    result = []
    for scorer in scorers:
        invocation = copy.deepcopy(args)
        invocation.stage2_scorer = scorer
        invocation.stage2_scorers = (scorer,)
        result.append(invocation)
    return result


def ranker_model_names(args) -> tuple[str, ...]:
    """Return the ordered ranker checkpoint list."""
    configured = getattr(args, "ranker_model_name_or_paths", None)
    if configured:
        rankers = tuple(str(path) for path in configured)
    else:
        ranker = (
            getattr(args, "ranker_model_name_or_path", None)
            or getattr(args, "retrieval_model_name_or_path", None)
        )
        if ranker is None:
            raise ValueError("No ranker or retrieval model path is configured")
        rankers = (str(ranker),)
    if len(set(rankers)) != len(rankers):
        raise ValueError("Ranker model paths must be unique")
    return rankers


def ranker_model_namespaces(args) -> list[argparse.Namespace]:
    """Build isolated ranker namespaces while retaining scorer-specific settings."""
    rankers = ranker_model_names(args)
    if len(rankers) == 1:
        args.ranker_model_name_or_path = rankers[0]
        args.ranker_model_name_or_paths = rankers
        return [args]
    result = []
    for ranker in rankers:
        invocation = copy.deepcopy(args)
        invocation.ranker_model_name_or_path = ranker
        invocation.ranker_model_name_or_paths = (ranker,)
        result.append(invocation)
    return result


def generated_image_model_names(args) -> tuple[str, ...]:
    configured = getattr(args, "rerank_prior_image_model_name_or_paths", None)
    if configured:
        models = tuple(str(path) for path in configured)
    else:
        model = getattr(args, "rerank_prior_image_model_name_or_path", None)
        if model is None:
            raise ValueError(
                "Generated-image prior modes require "
                "--rerank-prior-image-model-name-or-path or its plural form"
            )
        models = (str(model),)
    if len(set(models)) != len(models):
        raise ValueError("Generated-prior image model paths must be unique")
    return models


def capture_requested_image_generation_settings(args) -> dict[str, Any]:
    requested = getattr(args, _REQUESTED_IMAGE_SETTINGS_ATTR, None)
    if requested is None:
        requested = {
            "model_kind": getattr(args, "rerank_prior_image_model_kind", "auto"),
            "dtype": getattr(args, "rerank_prior_image_dtype", "auto"),
            "variant": getattr(args, "rerank_prior_image_variant", "auto"),
            "steps": getattr(args, "rerank_prior_image_steps", None),
            "guidance_scale": getattr(
                args, "rerank_prior_image_guidance_scale", None
            ),
        }
        setattr(args, _REQUESTED_IMAGE_SETTINGS_ATTR, requested)
    return requested


def apply_generated_image_model_profile(args, model_path) -> None:
    requested = capture_requested_image_generation_settings(args)
    profile, settings = resolve_image_generation_settings(
        model_path,
        model_kind=requested["model_kind"],
        dtype=requested["dtype"],
        variant=requested["variant"],
        steps=requested["steps"],
        guidance_scale=requested["guidance_scale"],
    )
    args.rerank_prior_image_dtype = settings["dtype"]
    args.rerank_prior_image_variant = settings["variant"]
    args.rerank_prior_image_steps = settings["steps"]
    args.rerank_prior_image_guidance_scale = settings["guidance_scale"]
    setattr(args, _RESOLVED_IMAGE_KIND_ATTR, profile.kind)


def generated_image_model_namespaces(args) -> list[argparse.Namespace]:
    models = generated_image_model_names(args)
    if len(models) == 1:
        args.rerank_prior_image_model_name_or_path = models[0]
        args.rerank_prior_image_model_name_or_paths = models
        apply_generated_image_model_profile(args, models[0])
        return [args]
    result = []
    for model in models:
        invocation = copy.deepcopy(args)
        invocation.rerank_prior_image_model_name_or_path = model
        invocation.rerank_prior_image_model_name_or_paths = (model,)
        apply_generated_image_model_profile(invocation, model)
        result.append(invocation)
    return result


def ranker_directory_name(path: str) -> str:
    """Return a stable human-readable directory name for one ranker checkpoint."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(path).name).strip("-._") or "ranker"
    fingerprint = sha256(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{base[:64]}-{fingerprint}"


def generated_image_directory_name(path: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(path).name).strip("-._") or "generator"
    fingerprint = sha256(str(Path(path).expanduser().resolve()).encode("utf-8")).hexdigest()[:12]
    return f"{base[:56]}-{fingerprint}"


def json_configuration_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [json_configuration_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_configuration_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported multi-scorer configuration value: {type(value).__name__}")


def question_demonstration_configuration(args) -> dict[str, bool]:
    """Identify the it2t question mode without changing historical true paths."""
    if getattr(args, "rerank_prior_mode", PRIOR_MODE_TEXT_ONLY) == PRIOR_MODE_TEXT_ONLY:
        return {}
    if getattr(args, "rerank_prior_question_use_demonstrations", True):
        return {}
    return {"rerank_prior_question_use_demonstrations": False}


def multi_scorer_configuration(args, *, include_rankers=True) -> dict[str, Any]:
    """Stable configuration used to identify one comparison output directory."""
    ignored = {
        "local_rank", "recover_stage2",
        "stage2_scorer", "stage2_scorers",
        "ranker_model_name_or_path", "ranker_model_name_or_paths",
        _REQUESTED_IMAGE_SETTINGS_ATTR,
        _RESOLVED_IMAGE_KIND_ATTR,
        "rerank_prior_image_model_kind",
    }
    if not getattr(args, "view_probability_mass_include_crossing", False):
        # Preserve historical comparison output paths when the option is off.
        ignored.add("view_probability_mass_include_crossing")
    if getattr(args, "rerank_prior_mode", "text_only") == "text_only":
        ignored.update({
            "rerank_prior_mode",
            "rerank_prior_example_mode",
            "rerank_prior_examples",
            "rerank_prior_example_max_tokens",
            "rerank_prior_seed",
            "rerank_prior_cache_dir",
            "rerank_prior_image_model_name_or_path",
            "rerank_prior_image_model_name_or_paths",
            "rerank_prior_image_device",
            "rerank_prior_image_dtype",
            "rerank_prior_image_variant",
            "rerank_prior_image_width",
            "rerank_prior_image_height",
            "rerank_prior_image_steps",
            "rerank_prior_image_guidance_scale",
            "rerank_prior_image_batch_size",
            "rerank_prior_image_seed",
            "rerank_prior_image_negative_prompt",
            "rerank_prior_image_prompt_template",
            "rerank_prior_question_use_demonstrations",
            "rerank_prior_generated_cache_dir",
        })
    arguments_config = {
        name: json_configuration_value(value)
        for name, value in vars(args).items()
        if name not in ignored
    }
    arguments_config.pop("rerank_prior_question_use_demonstrations", None)
    arguments_config.update(question_demonstration_configuration(args))
    result = {
        "multi_scorer_version": 1,
        "stage2_scorers": list(stage2_scorer_names(args)),
        "arguments": arguments_config,
    }
    if include_rankers:
        result["ranker_model_name_or_paths"] = list(ranker_model_names(args))
    if getattr(args, "rerank_prior_mode", PRIOR_MODE_TEXT_ONLY) != PRIOR_MODE_TEXT_ONLY:
        result["rerank_prior_image_model_name_or_paths"] = list(
            generated_image_model_names(args)
        )
    return result


def prior_source_path_component(args) -> str | None:
    mode = getattr(args, "rerank_prior_mode", PRIOR_MODE_TEXT_ONLY)
    if mode == PRIOR_MODE_TEXT_ONLY:
        return None
    model = getattr(args, "rerank_prior_image_model_name_or_path", None)
    if model is None:
        return None
    return (
        f"generated-{generated_image_directory_name(str(model))}"
        f"-n{getattr(args, 'rerank_prior_examples', 0)}"
        f"-s{getattr(args, 'rerank_prior_image_seed', 0)}"
    )


def write_prior_source_manifest(
    output_dir: Path,
    prior_report: dict[str, Any],
    source_report: dict[str, Any],
    source_records: list[dict[str, Any]] | None,
) -> Path:
    from adaptive_views import atomic_json

    manifest_path = output_dir / "prior_source_manifest.json"
    atomic_json(
        manifest_path,
        {
            "schema_version": 1,
            "source": source_report,
            "example_sampling": prior_report.get("example_sampling"),
            "selected_examples": prior_report.get("example_manifest"),
            "source_records": source_records,
        },
    )
    return manifest_path


def multi_scorer_output_path(args, *, include_rankers=True) -> Path:
    from adaptive_views import digest

    configuration = multi_scorer_configuration(args, include_rankers=include_rankers)
    path = (
        args.output_root / args.dataset_name / args.dataset_split
    )
    generated_models = getattr(
        args, "rerank_prior_image_model_name_or_paths", None
    ) or ()
    if len(generated_models) <= 1:
        source_component = prior_source_path_component(args)
        if source_component:
            path /= source_component
    return path / f"multi-{digest(configuration)[:16]}"


def arguments(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "index":
        parser = argparse.ArgumentParser(
            prog=f"{Path(sys.argv[0]).name} index",
            description="Build the Stage 1 Lucene index from a completed multiview sparse encoding.",
        )
        parser.add_argument("--sparse-root", type=Path, required=True, help="Stage 1 directory printed by encode.")
        parser.add_argument("--threads", type=int, default=16)
        parser.set_defaults(action="index")
        args = parser.parse_args(argv[1:])
        if args.threads < 1:
            parser.error("--threads must be positive.")
        return args

    recover_stage2 = bool(argv and argv[0] == "recover-stage2")
    if recover_stage2:
        argv = ["encode", *argv[1:]]
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use index --sparse-root DIR to build a sparse index, or recover-stage2 "
               "--staging-root DIR with the original encoding arguments to publish completed rank shards.",
    )
    parser.add_argument("action", nargs="?", choices=RETRIEVAL_ACTIONS, default="all",
                        help="encode writes candidate representations, prepare also builds the sparse index, "
                             "search reuses both, and all prepares before searching.")
    parser.add_argument("--dataset-name", choices=TASKS, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--query-type", choices=("image", "text"),
                        help="Flickr/COCO default to image queries. Other datasets select their task's direction.")
    parser.add_argument("--tbpr-type", choices=("type", "origin_type"), default=DEFAULT_TBPR_TYPE,
                        help="Use person-focused whole and view prompts for TBPR (default: type).")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Parent of the server's data directory; the loader appends '/data'.",
    )
    parser.add_argument(
        "--retrieval-model-name-or-path",
        type=Path,
        default=DEFAULT_RETRIEVAL_MODEL,
    )
    parser.add_argument("--ranker-model-name-or-path", type=Path)
    parser.add_argument("--ranker-model-name-or-paths", type=Path, nargs="+",
                        help="Run reranking sequentially with a space-separated list of models.")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=-1,
                        help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda", help="PyTorch device, for example cuda:0 or cpu.")
    parser.add_argument("--view-position-mode", "--view_position_mode", dest="view_position_mode",
                        choices=("default", "restart_per_view"), default="default",
                        help="LLaVA packed-view position encoding; default keeps cumulative positions")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--llava-image-mode", choices=("anyres", "base"), default="anyres",
                        help="LLaVA-NeXT image mode. Qwen-VL uses its native processor.")
    parser.add_argument("--artifact-root", type=Path, default=Path("multiview_artifacts"))
    parser.add_argument("--selection-cache-root", type=Path, default=Path("sparse_output"))
    parser.add_argument("--output-root", type=Path, default=Path("three_stage_multiview_results"))
    parser.add_argument("--staging-root", type=Path,
                        help="Completed .views-* staging directory used by recover-stage2.")
    parser.add_argument("--stage1-method", choices=("dense", "sparse"), default="dense")
    parser.add_argument("--stage1-depth", default=200, type=int)
    parser.add_argument("--sparse-length", default=30, type=int)
    parser.add_argument("--sparse-threads", default=16, type=int)
    parser.add_argument("--stage2-scorer", choices=STAGE2_SCORERS,
                        help="Run one Stage 2 multiview method. "
                             "Use --stage2-scorers for a space-separated list.")
    parser.add_argument("--stage2-scorers", nargs="+", choices=STAGE2_SCORERS,
                        help="Run multiple Stage 2 multiview methods in one distributed job. "
                             "Three-stage with-whole modes use Stage 1 whole vectors; "
                             "mean_first mean_views_with_whole uses the packed whole component. "
                             "Mean modes average raw vectors before L2 normalization.")
    parser.add_argument("--retrieval-order", choices=RETRIEVAL_ORDERS, default=THREE_STAGE,
                        help="three_stage keeps whole-vector retrieval then view reranking; "
                             "mean_first retrieves with mean_views/mean_views_with_whole and then reranks.")
    parser.add_argument("--stage2-depth", default=20, type=int,
                        help="three_stage second-stage depth; ignored by mean_first, which reranks RERANK_NUM.")
    parser.add_argument("--view-probability-mass-threshold", default=0.95, type=float)
    parser.add_argument(
        "--view-probability-mass-include-crossing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the first view whose cumulative probability exceeds the threshold, then stop.",
    )
    parser.add_argument("--view-selection-mode", choices=VIEW_SELECTION_MODES, default="probability_mass",
                        help="probability_mass selects a cumulative-probability prefix; "
                             "all encodes all ten hierarchical A-J views")
    parser.add_argument("--view-selection-sampling-policy",
                        choices=VIEW_SELECTION_SAMPLING_POLICIES, default=None,
                        help="legacy preserves current sampling; corpus_* policies sample corpus-only "
                             "multiround or one fixed/auto-filled round")
    parser.add_argument("--view-selection-pmi", action=argparse.BooleanOptionalAction, default=False,
                        help="Correct view probabilities with the no-example prior before cumulative selection.")
    parser.add_argument("--view-pmi-prior-prompt-mode", choices=("false", "instruction_only"), default="false",
                        help="Use 'instruction_only' to omit the candidate list from the PMI prior prompt.")
    parser.add_argument("--use-hierarchical-views", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--view-selection-split", help="Defaults to the retrieval split.")
    parser.add_argument("--view-selection-rounds", type=int, default=20)
    parser.add_argument("--view-selection-seed", type=int, default=42)
    parser.add_argument("--view-example-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--view-texts-per-round", type=int, default=8)
    parser.add_argument("--view-images-per-round", type=int, default=2)
    parser.add_argument("--view-example-max-tokens", default=16384, type=int)
    parser.add_argument("--retrieval-batch-size", default=1, type=int)
    parser.add_argument("--stop-after-stage2", action="store_true",
                        help="For all/search, save both retrieval stages and skip reranking.")
    parser.add_argument("--rerank-template", default="what_caption_generation",
                        help="Stage 3 prompt type supported by the ranker (default: what_caption_generation).")
    parser.add_argument("--modify-type", choices=("no", "modify_single"),
                        help="Stage 3 score correction. Defaults to modify_single for caption generation with text candidates.")
    parser.add_argument("--rerank-num", default=20, type=int)
    parser.add_argument("--rerank-batch-size", default=1, type=int)
    parser.add_argument("--rerank-prior-mode", choices=GENERATED_RERANK_PRIOR_MODES,
                        default=PRIOR_MODE_TEXT_ONLY,
                        help="text_only preserves the no-image prior; generated_image_* "
                             "uses corpus-conditioned synthetic image examples")
    parser.add_argument("--rerank-prior-example-mode", choices=("fixed", "auto"),
                        default="fixed",
                        help="fixed uses --rerank-prior-examples; auto fills the sampling-set "
                             "token budget with one deterministic shuffle")
    parser.add_argument("--rerank-prior-examples", type=int, default=2)
    parser.add_argument(
        "--rerank-prior-average-examples",
        type=int,
        default=0,
        help="aggregate only this many first selected examples; 0 uses all",
    )
    parser.add_argument(
        "--rerank-prior-average-sweep",
        action="store_true",
        help="evaluate fixed prefixes 10,20,... up to rerank-prior-examples",
    )
    parser.add_argument("--rerank-prior-example-max-tokens", type=int, default=0)
    parser.add_argument("--rerank-prior-seed", type=int, default=42)
    parser.add_argument("--rerank-prior-cache-dir", type=Path)
    parser.add_argument("--rerank-prior-image-model-name-or-path", type=Path)
    parser.add_argument(
        "--rerank-prior-image-model-name-or-paths",
        type=Path,
        nargs="+",
        help="one or more local Diffusers text-to-image model directories",
    )
    parser.add_argument(
        "--rerank-prior-image-model-kind",
        choices=IMAGE_MODEL_KINDS,
        default="auto",
        help=(
            "generation profile; auto detects SDXL/RealVisXL and Z-Image-Turbo "
            "from model_index.json"
        ),
    )
    parser.add_argument("--rerank-prior-image-device", default=None)
    parser.add_argument(
        "--rerank-prior-image-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--rerank-prior-image-variant", default="auto")
    parser.add_argument("--rerank-prior-image-width", type=int, default=1024)
    parser.add_argument("--rerank-prior-image-height", type=int, default=1024)
    parser.add_argument("--rerank-prior-image-steps", type=_auto_or_int, default=None)
    parser.add_argument(
        "--rerank-prior-image-guidance-scale",
        type=_auto_or_float,
        default=None,
    )
    parser.add_argument("--rerank-prior-image-batch-size", type=int, default=1)
    parser.add_argument("--rerank-prior-image-seed", type=int, default=42)
    parser.add_argument("--rerank-prior-image-negative-prompt", default="")
    parser.add_argument("--rerank-prior-image-prompt-template", default="{caption}")
    parser.add_argument(
        "--rerank-prior-question-use-demonstrations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "include up to four real dataset questions as it2t question-generation "
            "demonstrations; disable to use style statistics without examples"
        ),
    )
    parser.add_argument(
        "--rerank-prior-generated-cache-dir",
        type=Path,
        default=Path("cache/generated_image_prior"),
    )
    args = parser.parse_args(argv)
    singular_occurrences = sum(
        argument == "--stage2-scorer" or argument.startswith("--stage2-scorer=")
        for argument in argv
    )
    plural_occurrences = sum(
        argument == "--stage2-scorers" or argument.startswith("--stage2-scorers=")
        for argument in argv
    )
    if singular_occurrences > 1:
        parser.error("--stage2-scorer may appear only once; use --stage2-scorers for multiple methods.")
    if plural_occurrences > 1:
        parser.error("--stage2-scorers may appear only once.")
    if args.stage2_scorer is not None and args.stage2_scorers is not None:
        parser.error("--stage2-scorer and --stage2-scorers cannot be used together.")
    stage2_scorers = tuple(
        args.stage2_scorers
        or ((args.stage2_scorer,) if args.stage2_scorer is not None else ("aligned",))
    )
    if len(set(stage2_scorers)) != len(stage2_scorers):
        parser.error("--stage2-scorers values must be unique.")
    args.stage2_scorers = stage2_scorers
    args.stage2_scorer = stage2_scorers[0]
    ranker_singular_occurrences = sum(
        argument == "--ranker-model-name-or-path"
        or argument.startswith("--ranker-model-name-or-path=")
        for argument in argv
    )
    ranker_plural_occurrences = sum(
        argument == "--ranker-model-name-or-paths"
        or argument.startswith("--ranker-model-name-or-paths=")
        for argument in argv
    )
    if ranker_singular_occurrences > 1:
        parser.error("--ranker-model-name-or-path may appear only once; "
                     "use --ranker-model-name-or-paths for multiple models.")
    if ranker_plural_occurrences > 1:
        parser.error("--ranker-model-name-or-paths may appear only once.")
    if args.ranker_model_name_or_path is not None and args.ranker_model_name_or_paths is not None:
        parser.error("--ranker-model-name-or-path and --ranker-model-name-or-paths "
                     "cannot be used together.")
    if recover_stage2 and args.staging_root is None:
        parser.error("recover-stage2 requires --staging-root.")
    if recover_stage2 and len(stage2_scorers) != 1:
        parser.error("recover-stage2 requires exactly one Stage 2 scorer.")
    args.recover_stage2 = recover_stage2
    will_rerank = args.action in ("all", "search") and not args.stop_after_stage2
    mean_first = args.retrieval_order == MEAN_FIRST
    if mean_first:
        if any(scorer not in MEAN_SCORERS for scorer in stage2_scorers):
            parser.error("--retrieval-order mean_first requires every Stage 2 scorer "
                         "to be mean_views or mean_views_with_whole.")
        if args.stage1_method != "dense":
            parser.error("--retrieval-order mean_first supports dense retrieval only.")
        if args.stop_after_stage2:
            parser.error("--stop-after-stage2 is incompatible with --retrieval-order mean_first.")
        if args.stage1_depth < 1:
            parser.error("Require positive --stage1-depth for mean_first.")
        if will_rerank and not 0 < args.rerank_num <= args.stage1_depth:
            parser.error("Require 0 < --rerank-num <= --stage1-depth for mean_first.")
    else:
        if not 0 < args.stage2_depth <= args.stage1_depth:
            parser.error("Require 0 < --stage2-depth <= --stage1-depth.")
        if will_rerank and not 0 < args.rerank_num <= args.stage2_depth:
            parser.error("Require 0 < --rerank-num <= --stage2-depth.")
    if not 0 <= args.view_probability_mass_threshold <= 1:
        parser.error("--view-probability-mass-threshold must be in [0, 1].")
    if args.view_selection_mode == "all" and not args.use_hierarchical_views:
        parser.error("--view-selection-mode all requires --use-hierarchical-views.")
    sampling_policy = (
        args.view_selection_sampling_policy
        or os.environ.get("VIEW_SELECTION_SAMPLING_POLICY")
        or "legacy"
    )
    if sampling_policy not in VIEW_SELECTION_SAMPLING_POLICIES:
        parser.error(
            "VIEW_SELECTION_SAMPLING_POLICY must be one of "
            + ", ".join(VIEW_SELECTION_SAMPLING_POLICIES)
        )
    if args.view_selection_mode == "all" and sampling_policy != "legacy":
        parser.error("VIEW_SELECTION_SAMPLING_POLICY requires probability_mass view selection.")
    args.view_selection_sampling_policy = sampling_policy
    if args.view_pmi_prior_prompt_mode == "instruction_only" and not args.view_selection_pmi:
        parser.error("--view-pmi-prior-prompt-mode instruction_only requires --view-selection-pmi.")
    if args.view_example_max_tokens < 0 or min(
        args.sparse_length, args.sparse_threads, args.retrieval_batch_size,
    ) < 1:
        parser.error("Batch sizes, sparse length and threads must be positive; token budget must be nonnegative.")
    if min(args.view_selection_rounds, args.view_texts_per_round,
           args.view_images_per_round) < 1:
        parser.error("View-selection rounds and fixed per-modality counts must be positive.")
    if will_rerank and args.rerank_batch_size < 1:
        parser.error("--rerank-batch-size must be positive.")
    for name in (
        "data_root", "retrieval_model_name_or_path", "artifact_root",
        "selection_cache_root", "output_root",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if args.staging_root is not None:
        args.staging_root = absolute_path_without_resolving(args.staging_root)
    ranker_values = args.ranker_model_name_or_paths or (
        (args.ranker_model_name_or_path,)
        if args.ranker_model_name_or_path is not None
        else (args.retrieval_model_name_or_path,)
    )
    resolved_rankers = []
    for path in ranker_values:
        if not isinstance(path, Path):
            parser.error("Ranker model paths must be local filesystem paths.")
        resolved_rankers.append(str(Path(str(path)).expanduser().resolve()))
    ranker_paths = tuple(resolved_rankers)
    ranker_keys = {os.path.normcase(path) for path in ranker_paths}
    if len(ranker_keys) != len(ranker_paths):
        parser.error("--ranker-model-name-or-paths values must resolve to unique paths.")
    args.ranker_model_name_or_paths = ranker_paths
    args.ranker_model_name_or_path = ranker_paths[0]
    args.task_type = TASKS[args.dataset_name]
    allowed_queries = QUERY_TYPES[args.task_type]
    args.query_type = args.query_type or allowed_queries[0]
    if args.query_type not in allowed_queries:
        parser.error(f"{args.dataset_name} requires --query-type {allowed_queries[0]}.")
    args.dtype = args.dtype or ("float32" if args.device == "cpu" else "float16")
    if will_rerank:
        if not args.rerank_template.strip():
            parser.error("--rerank-template must be nonempty.")
        caption_generation = "caption_generation" in args.rerank_template
        text_candidates = corpus_modality(args.task_type, args.query_type) == "text"
        if args.modify_type is None:
            args.modify_type = "modify_single" if caption_generation and text_candidates else "no"
        elif args.modify_type == "modify_single":
            if not caption_generation:
                parser.error("--modify-type modify_single requires a caption-generation rerank template.")
            if not text_candidates:
                parser.error("--modify-type modify_single requires image-to-text or image-text-to-text retrieval.")
        args.rerank_type = "pointwise"
        try:
            validate_rerank_prior_options(
                shared_prior_mode(args.rerank_prior_mode),
                args.modify_type,
                args.rerank_template,
                args.task_type,
                args.query_type,
                args.rerank_type,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.rerank_prior_mode != PRIOR_MODE_TEXT_ONLY:
            try:
                image_models = generated_image_model_names(args)
            except ValueError as exc:
                parser.error(str(exc))
            resolved_image_models = []
            for path in image_models:
                resolved = Path(path).expanduser().resolve()
                if not resolved.exists():
                    parser.error(f"Generated-prior image model does not exist: {resolved}")
                resolved_image_models.append(resolved)
            args.rerank_prior_image_model_name_or_paths = tuple(resolved_image_models)
            args.rerank_prior_image_model_name_or_path = resolved_image_models[0]
            args.rerank_prior_image_device = (
                args.rerank_prior_image_device or args.device
            )
            args.rerank_prior_generated_cache_dir = (
                args.rerank_prior_generated_cache_dir.expanduser().resolve()
            )
            capture_requested_image_generation_settings(args)
            try:
                apply_generated_image_model_profile(
                    args, args.rerank_prior_image_model_name_or_path
                )
            except (TypeError, ValueError) as exc:
                parser.error(str(exc))
            try:
                ImageGenerationConfig(
                    width=args.rerank_prior_image_width,
                    height=args.rerank_prior_image_height,
                    steps=args.rerank_prior_image_steps,
                    guidance_scale=args.rerank_prior_image_guidance_scale,
                    dtype=args.rerank_prior_image_dtype,
                    variant=args.rerank_prior_image_variant,
                    device=args.rerank_prior_image_device,
                    batch_size=args.rerank_prior_image_batch_size,
                    negative_prompt=args.rerank_prior_image_negative_prompt,
                    prompt_template=args.rerank_prior_image_prompt_template,
                    seed=args.rerank_prior_image_seed,
                ).validate()
            except ValueError as exc:
                parser.error(str(exc))
        if args.rerank_prior_examples < 1:
            parser.error("--rerank-prior-examples must be positive.")
        if args.rerank_prior_average_examples < 0:
            parser.error("--rerank-prior-average-examples must be nonnegative.")
        if args.rerank_prior_average_sweep:
            if args.rerank_prior_average_examples != 0:
                parser.error(
                    "--rerank-prior-average-sweep conflicts with --rerank-prior-average-examples"
                )
            if args.rerank_prior_mode not in {
                "dataset_image_precomputed", "generated_image_precomputed"
            }:
                parser.error(
                    "--rerank-prior-average-sweep requires a precomputed image prior"
                )
            if args.rerank_prior_example_mode != "fixed":
                parser.error(
                    "--rerank-prior-average-sweep requires --rerank-prior-example-mode fixed"
                )
            if args.rerank_prior_examples < 10:
                parser.error(
                    "--rerank-prior-average-sweep requires at least 10 selected examples"
                )
        if args.rerank_prior_example_max_tokens < 0:
            parser.error("--rerank-prior-example-max-tokens must be nonnegative.")
        if args.rerank_prior_cache_dir is not None:
            args.rerank_prior_cache_dir = args.rerank_prior_cache_dir.expanduser().resolve()

        args.ranker_dtype = args.dtype
        args.ranker_device_map = "none" if args.device == "cpu" else args.device
        args.ranker_llava_image_mode = args.llava_image_mode
        args.ranker_run = None
        args.rerank_reps_loc = "after_pad"
        args.use_rerank_prior_cache = (
            args.rerank_prior_mode == GENERATED_PRIOR_PRECOMPUTED
        )
    return args


def corpus_modality(task_type, query_type):
    if task_type == "t2it":
        return "image_text"
    return "text" if query_type == "image" else "image"


def last_cli_option_value(argv, option, default=None):
    value = default
    index = 0
    prefix = f"{option}="
    while index < len(argv):
        argument = argv[index]
        if argument == option:
            if index + 1 < len(argv):
                value = argv[index + 1]
            index += 2
            continue
        if argument.startswith(prefix):
            value = argument[len(prefix):]
        index += 1
    return value


def batch_jobs(argv, env=None):
    from adaptive_encode_batch import CHECKPOINTS, configured_list, resolved_path

    if not argv or argv[0] not in RETRIEVAL_ACTIONS:
        raise ValueError("Batch action must be encode, prepare, search or all.")
    action, *shared_args = argv
    env = os.environ if env is None else env
    datasets = configured_list(env, "DATASET", "DATASETS", ("flickr",), TASKS)
    families = configured_list(env, "MODEL_FAMILY", "MODEL_FAMILIES", ("llava_mistral",), CHECKPOINTS)
    if len(families) > 1 and env.get("MODEL_PATH"):
        raise ValueError("MODEL_PATH requires one model family. Use MODEL_PATH_<FAMILY> for multiple families.")

    ir_directions = QUERY_TYPES["ir"]
    if any(TASKS[dataset] == "ir" for dataset in datasets):
        default_ir = ir_directions if env.get("DATASETS") or env.get("MODEL_FAMILIES") else ir_directions[:1]
        ir_directions = configured_list(env, "QUERY_TYPE", "IR_QUERY_TYPES", default_ir, ir_directions)
    rerank_prior_mode = last_cli_option_value(
        shared_args,
        "--rerank-prior-mode",
        GENERATED_PRIOR_PRECOMPUTED,
    )
    image_prior_batch = (
        action in {"all", "search"}
        and "--stop-after-stage2" not in shared_args
        and rerank_prior_mode in GENERATED_PRIOR_MODES
    )

    project = Path.cwd()
    root = resolved_path(
        env.get("CHECKPOINT_ROOT") or str(_DEPLOYMENT_ROOT / "checkpoints"), project, "CHECKPOINT_ROOT"
    )
    explicit_ranker_args = any(
        argument == "--ranker-model-name-or-path"
        or argument.startswith("--ranker-model-name-or-path=")
        or argument == "--ranker-model-name-or-paths"
        or argument.startswith("--ranker-model-name-or-paths=")
        for argument in shared_args
    )
    ranker_family_value = env.get("RANKER_FAMILY") or env.get("RANKER_FAMILIES", "")
    ranker_families = tuple(family.lower() for family in ranker_family_value.split())
    if len(set(ranker_families)) != len(ranker_families):
        raise ValueError(f"Duplicate ranker families: {ranker_families}")
    unsupported_rankers = [family for family in ranker_families if family not in CHECKPOINTS]
    if unsupported_rankers:
        raise ValueError(
            f"Unsupported RANKER_FAMILIES: {unsupported_rankers}; "
            f"choose from {', '.join(CHECKPOINTS)}"
        )
    global_rankers = tuple(env.get("RANKER_MODEL_PATHS", "").split())
    jobs = []
    for family in families:
        suffix = family.upper()
        model = resolved_path(
            env.get("MODEL_PATH") or env.get(f"MODEL_PATH_{suffix}") or str(root / CHECKPOINTS[family]),
            project, f"MODEL_PATH_{suffix}",
        )
        ranker_args = []
        if not explicit_ranker_args:
            if ranker_families:
                resolved_rankers = [
                    str(resolved_path(
                        env.get(f"RANKER_PATH_{family.upper()}")
                        or str(root / CHECKPOINTS[family]),
                        project,
                        f"RANKER_PATH_{family.upper()}",
                    ))
                    for family in ranker_families
                ]
                ranker_args = [
                    "--ranker-model-name-or-paths",
                    *resolved_rankers,
                ]
            elif global_rankers:
                resolved_rankers = [
                    str(resolved_path(ranker, project, "RANKER_MODEL_PATHS"))
                    for ranker in global_rankers
                ]
                ranker_args = ["--ranker-model-name-or-paths", *resolved_rankers]
            else:
                ranker = env.get("RANKER_MODEL_PATH") or env.get(f"RANKER_MODEL_PATH_{suffix}")
                ranker_args = ["--ranker-model-name-or-path", ranker] if ranker else []
        for dataset in datasets:
            task = TASKS[dataset]
            query_types = ir_directions if task == "ir" else QUERY_TYPES[task]
            if image_prior_batch and task == "ir":
                query_types = ("image",)
            for query_type in query_types:
                job_argv = [action, "--dataset-name", dataset, "--query-type", query_type,
                            "--retrieval-model-name-or-path", str(model), *ranker_args, *shared_args]
                args = arguments(job_argv)
                if (args.dataset_name, args.query_type, args.retrieval_model_name_or_path) != (dataset, query_type, model):
                    raise ValueError("Extra arguments cannot override the dataset, query direction or retrieval model of a batch job. "
                                     "Use DATASETS, IR_QUERY_TYPES and MODEL_FAMILIES to select jobs.")
                jobs.append((family, args, job_argv))
    return jobs


def batch_worker_command(env, job_argv):
    """Build one sequential batch worker using all requested NPUs."""
    try:
        npus = int(env.get("NPUS", "1"))
        nodes = int(env.get("NUM_NODES", "1"))
        master_port = int(env.get("MASTER_PORT", "29501"))
    except (TypeError, ValueError) as exc:
        raise ValueError("NPUS, NUM_NODES and MASTER_PORT must be integers") from exc
    if npus < 1 or nodes < 1 or not 1 <= master_port <= 65535:
        raise ValueError("Require positive NPUS/NUM_NODES and a valid MASTER_PORT")
    launcher = str(env.get("LAUNCHER", "deepspeed")).lower()
    if launcher not in {"deepspeed", "torchrun"}:
        raise ValueError("LAUNCHER must be deepspeed or torchrun")
    script = str(Path(__file__).resolve())
    if npus == 1:
        return [sys.executable, "-B", script, *job_argv]
    if launcher == "deepspeed":
        deepspeed = str(
            env.get("DEEPSPEED_BIN")
            or Path(sys.executable).with_name("deepspeed")
        )
        if shutil.which(deepspeed) is None:
            raise ValueError(f"deepspeed executable not found: {deepspeed}")
        return [
            deepspeed,
            f"--num_gpus={npus}",
            f"--num_nodes={nodes}",
            f"--master_port={master_port}",
            script,
            *job_argv,
        ]
    torchrun = str(env.get("TORCHRUN_BIN", "torchrun"))
    if shutil.which(torchrun) is None:
        raise ValueError(f"torchrun executable not found: {torchrun}")
    return [
        torchrun,
        f"--nnodes={nodes}",
        f"--nproc-per-node={npus}",
        f"--master-port={master_port}",
        script,
        *job_argv,
    ]


def run_batch(argv, env=None):
    env = os.environ if env is None else env
    jobs = batch_jobs(argv, env)
    launcher = str(env.get("LAUNCHER", "deepspeed")).lower()
    if launcher not in {"deepspeed", "torchrun"}:
        raise ValueError("LAUNCHER must be deepspeed or torchrun")
    try:
        npus = int(env.get("NPUS", "1"))
        nodes = int(env.get("NUM_NODES", "1"))
    except (TypeError, ValueError) as exc:
        raise ValueError("NPUS and NUM_NODES must be integers") from exc
    if npus < 1 or nodes < 1:
        raise ValueError("NPUS and NUM_NODES must be positive")

    print(
        f"Multiview batch: jobs={len(jobs)} npus_per_job={npus} "
        f"nodes={nodes} launcher={launcher if npus > 1 else 'python'}; "
        "jobs run sequentially",
        flush=True,
    )

    for number, (family, args, job_argv) in enumerate(jobs, 1):
        label = (
            f"{family} {args.dataset_name} query={args.query_type} "
            f"model={Path(args.retrieval_model_name_or_path).name}"
        )
        child_env = env.copy()
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        for name in (
            "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
            "MASTER_ADDR", "MASTER_PORT",
        ):
            child_env.pop(name, None)
        command = batch_worker_command(env, job_argv)
        print(
            f"Multiview batch start [{number}/{len(jobs)}] {label} "
            f"npus={npus} launcher={launcher if npus > 1 else 'python'}",
            flush=True,
        )
        status = subprocess.run(command, env=child_env).returncode
        if status:
            print(
                f"Multiview batch failed (exit {status}) [{number}/{len(jobs)}] {label}",
                file=sys.stderr,
                flush=True,
            )
            return status if status > 0 else 128 - status
        print(f"Multiview batch done [{number}/{len(jobs)}] {label}", flush=True)
    print(f"Multiview batch completed: {len(jobs)}/{len(jobs)}", flush=True)
    return 0


def whole_prompt(family, task, record, *, processor=None, tbpr_type=DEFAULT_TBPR_TYPE):
    if family.startswith("qwen"):
        from qwen_vl_prompts import render_user, retrieval_prompt

        context, instruction, _ = retrieval_prompt(
            record, task, SimpleNamespace(tbpr_type=tbpr_type), processor, include_views=False,
        )
        return render_user(processor, context + instruction)

    import template

    mistral = family == "llava_mistral"
    has_image = record.get("image") is not None
    if task == "t2it":
        if has_image:
            pattern = template.mistral_t2it_corpus_prompt if mistral else template.t2it_corpus_prompt
        else:
            pattern = template.mistral_t2it_query_prompt if mistral else template.t2it_query_prompt
    elif task == "it2t":
        if has_image:
            pattern = template.mistral_it2t_query_prompt if mistral else template.it2t_query_prompt
        else:
            pattern = template.mistral_it2t_corpus_prompt if mistral else template.it2t_corpus_prompt
    elif task == "tbpr" and tbpr_type == "type":
        if has_image:
            pattern = template.mistral_person_retrieval_img_prompt if mistral else template.person_retrieval_img_prompt
        else:
            pattern = template.mistral_person_retrieval_text_prompt if mistral else template.person_retrieval_text_prompt
    elif has_image:
        pattern = template.mistral_img_prompt if mistral else template.img_prompt
    else:
        pattern = template.mistral_text_prompt if mistral else template.text_prompt
    return pattern.replace("<sent>", record.get("text", ""), 1)


class WholeEncoder:
    def __init__(self, model, processor, family, args):
        self.model, self.processor, self.family, self.args = model, processor, family, args
        self.sparse = args.stage1_method == "sparse"
        if self.sparse:
            from qwen_vl_encoding import SparseEncoder

            self.sparse_encoder = SparseEncoder(processor.tokenizer, SimpleNamespace(
                sparse_manual=True, sparse_length=args.sparse_length, text_sparse_length=args.sparse_length,
                image_sparse_length=args.sparse_length, sparse_lower_or_upper="lower", is_filtered=False,
                num_expended_tokens=0, sparse_value_type="sum",
            ), concat=False)

    def encode(self, records, *, return_raw=False):
        import torch
        import torch.nn.functional as F
        from dense_encoding import last_token_pool
        from qwen_vl_encoding import read_image

        prompts = [
            whole_prompt(self.family, self.args.task_type, item, processor=self.processor, tbpr_type=self.args.tbpr_type)
            for item in records
        ]
        images = [read_image(item["image"]) for item in records if item.get("image") is not None]
        kwargs = {"images": images} if images else {}
        device = self.model.get_input_embeddings().weight.device
        inputs = self.processor(
            text=prompts, return_tensors="pt", padding=True,
            add_special_tokens=self.family == "llava_mistral", **kwargs,
        ).to(device)
        if self.family.startswith("qwen"):
            from qwen_vl_encoding import _forward_inputs

            inputs = _forward_inputs(self.model, inputs)
        options = {"use_cache": False, "output_hidden_states": return_raw or not self.sparse, "return_dict": True}
        if not self.sparse and "logits_to_keep" in inspect.signature(self.model.forward).parameters:
            options["logits_to_keep"] = 1
        with torch.inference_mode():
            output = self.model(**inputs, **options)
            if self.sparse:
                logits = last_token_pool(output.logits, inputs["attention_mask"])
                logits = torch.log1p(torch.relu(logits.float()))
                vectors = [self.sparse_encoder.vector(row[None], record) for row, record in zip(logits, records)]
                if not return_raw:
                    return vectors
            hidden = last_token_pool(output.hidden_states[-1], inputs["attention_mask"])
            hidden = hidden.float()
            if not self.sparse:
                vectors = F.normalize(hidden, dim=-1).cpu().numpy()
            return (vectors, hidden.cpu().numpy()) if return_raw else vectors


def batches(records, size):
    return (records[start:start + size] for start in range(0, len(records), size))


def checked_finite(values, shape):
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite embedding array of shape {shape}, got {values.shape}")
    return values


def checked_vectors(values, shape):
    checked_finite(values, shape)
    if not np.allclose(np.linalg.norm(values, axis=-1), 1, rtol=1e-3, atol=1e-3):
        raise ValueError("Expected unit-normalized embeddings; check for zero vectors")
    return values


def artifact(path, config, *, prepare, build):
    from adaptive_views import atomic_json

    if not path.exists():
        if not prepare:
            raise FileNotFoundError(f"Missing corpus artifact {path}. Run encode, prepare or all first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".multiview-", dir=path.parent) as temporary:
            work = Path(temporary) / "artifact"
            work.mkdir()
            build(work)
            atomic_json(work / "manifest.json", config)
            try:
                work.rename(path)
            except OSError:
                if not path.is_dir():  # Another process may have published the same artifact.
                    raise
    if json.loads((path / "manifest.json").read_text(encoding="utf-8")) != config:
        raise ValueError(f"Corpus artifact configuration mismatch: {path}")
    return path


def distributed_artifact(context, path, config, *, prepare, build, finalize):
    """Build corpus shards on every rank, then publish one shared artifact."""
    from adaptive_views import atomic_json

    if not context.is_distributed:
        return artifact(
            path,
            config,
            prepare=prepare,
            build=lambda work: (build(work), finalize(work)),
        )
    if _main_process_result(context, lambda: path.exists()):
        if json.loads((path / "manifest.json").read_text(encoding="utf-8")) != config:
            raise ValueError(f"Corpus artifact configuration mismatch: {path}")
        return path
    if not prepare:
        raise FileNotFoundError(f"Missing corpus artifact {path}. Run encode, prepare or all first.")

    def make_staging():
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(Path(mkdtemp(prefix=f".{path.name}-", dir=path.parent)))

    staging = Path(_main_process_result(context, make_staging))
    try:
        _collective_local_result(context, lambda: build(staging))

        def publish():
            finalize(staging)
            atomic_json(staging / "manifest.json", config)
            try:
                staging.rename(path)
            except OSError:
                if not path.is_dir():
                    raise

        _main_process_result(context, publish)
    except Exception:
        _main_process_result(context, lambda: shutil.rmtree(staging, ignore_errors=True))
        raise
    if json.loads((path / "manifest.json").read_text(encoding="utf-8")) != config:
        raise ValueError(f"Corpus artifact configuration mismatch: {path}")
    return path


def write_ids(path, records):
    (path / "ids.json").write_text(json.dumps([record["id"] for record in records], ensure_ascii=False), encoding="utf-8")


def rank_shard_paths(path, filename, *, world=None):
    stem = Path(filename).stem
    pattern = re.compile(rf"^{re.escape(stem)}_rank(\d{{4}})\.npy$")
    ranked = []
    for shard_path in path.glob(f"{stem}_rank*.npy"):
        match = pattern.match(shard_path.name)
        if match is None:
            raise ValueError(f"Invalid rank shard filename: {shard_path.name}")
        ranked.append((int(match.group(1)), shard_path))
    ranked.sort()
    ranks = [rank for rank, _ in ranked]
    if not ranked or ranks != list(range(len(ranked))):
        raise ValueError(f"Expected contiguous {stem} rank shards, found ranks={ranks}")
    if world is not None and len(ranked) != world:
        raise ValueError(f"Expected {world} {stem} rank shards, found {len(ranked)}")
    return [shard_path for _, shard_path in ranked]


def load_rank_shards(path, filename, shape, dtype, *, world=None, total_rows=None):
    shards = []
    row_shape = tuple(shape[1:])
    try:
        for rank, shard_path in enumerate(rank_shard_paths(path, filename, world=world)):
            shard = np.load(shard_path, mmap_mode="r", allow_pickle=False)
            expected_rows = None
            if world is not None and total_rows is not None:
                start = total_rows * rank // world
                end = total_rows * (rank + 1) // world
                expected_rows = end - start
            expected_shape = (
                (expected_rows, *row_shape) if expected_rows is not None else
                (shard.shape[0], *row_shape)
            )
            if shard.ndim != len(shape) or shard.shape != expected_shape or shard.dtype != np.dtype(dtype):
                raise ValueError(
                    f"Expected {shard_path.name} with dtype={np.dtype(dtype)} and shape={expected_shape}, "
                    f"got dtype={shard.dtype} and shape={shard.shape}"
                )
            shards.append(shard)
    except Exception:
        close_rank_shards(shards)
        raise
    if sum(shard.shape[0] for shard in shards) != shape[0]:
        raise ValueError(
            f"Rank shards for {filename} contain {sum(shard.shape[0] for shard in shards)} rows; "
            f"expected {shape[0]}"
        )
    return shards


def close_rank_shards(shards):
    for shard in shards:
        mmap = getattr(shard, "_mmap", None)
        if mmap is not None:
            mmap.close()


def encode_stage1_batch(encoder, batch, dimension, *, keep_raw):
    shape = (len(batch), dimension)
    if keep_raw:
        values, raw = encoder.encode(batch, return_raw=True)
        checked_finite(raw, shape)
    else:
        values, raw = encoder.encode(batch), None
    if not encoder.sparse:
        checked_vectors(values, shape)
    return values, raw


def record_shard(records, rank, world):
    if world <= 1:
        return records, 0, 0
    start = len(records) * rank // world
    end = len(records) * (rank + 1) // world
    return records[start:end], start, end


def build_stage1(path, encoder, records, dimension, *, keep_raw=False, rank=0, world=1):
    from tqdm import tqdm

    size = encoder.args.retrieval_batch_size
    raw_name = f"whole_raw_rank{rank:04d}.npy" if world > 1 else "whole_raw.npy"
    raw_vectors = np.lib.format.open_memmap(
        path / raw_name, mode="w+", dtype=np.float32, shape=(len(records), dimension),
    ) if keep_raw else None
    offset = 0

    def encode(batch):
        nonlocal offset
        values, raw = encode_stage1_batch(encoder, batch, dimension, keep_raw=keep_raw)
        if raw_vectors is not None:
            raw_vectors[offset:offset + len(batch)] = raw
            offset += len(batch)
        return values

    try:
        with tqdm(total=len(records), desc="Encode Stage 1 corpus", unit="item") as progress:
            if encoder.sparse:
                # Distributed workers share one staging directory; the first rank creates it.
                (path / "collection").mkdir(exist_ok=True)
                sparse_name = f"corpus_{rank:04d}.jsonl" if world > 1 else "corpus_0.jsonl"
                with (path / "collection" / sparse_name).open("w", encoding="utf-8") as stream:
                    for batch in batches(records, size):
                        for record, vector in zip(batch, encode(batch), strict=True):
                            stream.write(json.dumps(dict(id=record["id"], contents="", vector=vector), ensure_ascii=False) + "\n")
                        progress.update(len(batch))
            else:
                for index, shard in enumerate(batches(records, 4096)):
                    vectors = []
                    for batch in batches(shard, size):
                        vectors.append(encode(batch))
                        progress.update(len(batch))
                    filename = (
                        f"corpus_rank{rank:04d}_part{index:08}.pkl"
                        if world > 1 else f"corpus_{index:08}.pkl"
                    )
                    with (path / filename).open("wb") as stream:
                        pickle.dump((np.concatenate(vectors), [record["id"] for record in shard]), stream)
        if raw_vectors is not None:
            raw_vectors.flush()
    finally:
        del raw_vectors


def finalize_stage1(path, records, dimension, *, keep_raw=False, sparse=False, world=1):
    if sparse and world > 1:
        shards = sorted((path / "collection").glob("corpus_*.jsonl"))
        if len(shards) != world:
            raise ValueError(f"Expected {world} Stage 1 sparse shards, found {len(shards)}")
        merged = path / "collection" / "corpus_0.jsonl"
        staging = path / "collection" / "corpus_merged.jsonl"
        with staging.open("wb") as output:
            for shard in shards:
                with shard.open("rb") as source:
                    shutil.copyfileobj(source, output)
        staging.replace(merged)
        for shard in shards:
            if shard != merged:
                shard.unlink(missing_ok=True)
    if keep_raw:
        if world == 1:
            write_ids(path, records)
            return
        shards = load_rank_shards(
            path, "whole_raw.npy", (len(records), dimension), np.float32,
            world=world, total_rows=len(records),
        )
        close_rank_shards(shards)
        write_ids(path, records)
        print(f"Stage 1 raw artifact finalized with {world} rank shards: {path}", flush=True)


def is_sparse_encoding(config):
    if (not isinstance(config, dict) or config.get("method") != "sparse"
            or not isinstance(config.get("dataset"), str) or config["dataset"] not in TASKS
            or not isinstance(config.get("model"), dict) or not isinstance(config.get("corpus"), str)):
        return False

    task = TASKS[config["dataset"]]
    version = config.get("version")
    if version == TEXT_ENCODING_VERSION:
        return task in ("ir", "it2t")

    query_type = config.get("query_type")
    return (version == IMAGE_ENCODING_VERSION and config.get("task_type") == task
            and query_type in QUERY_TYPES[task] and query_type == "text"
            and config.get("corpus_modality") == corpus_modality(task, query_type))


def index_stage1(sparse_root, *, threads):
    from adaptive_sparse_index import canonical_index
    from qwen_sparse_index import build_sparse_index

    root = Path(sparse_root).expanduser().resolve()
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing multiview encoding manifest {manifest}. Run encode first.")
    config = json.loads(manifest.read_text(encoding="utf-8"))
    if not is_sparse_encoding(config):
        raise ValueError(f"Expected a multiview Stage 1 sparse encoding directory: {root}")
    collection = root / "collection"
    shard = collection / "corpus_0.jsonl"
    if (collection.resolve() != collection or shard.resolve() != shard or not shard.is_file()
            or not shard.stat().st_size or set(collection.glob("corpus_*.jsonl")) != {shard}):
        raise ValueError(f"Expected one completed multiview sparse shard at {shard}.")
    index = canonical_index(root)
    if index is None:
        try:
            return build_sparse_index(root, threads=threads)
        except (FileExistsError, ValueError):
            # A concurrent builder may have completed the same index first.
            index = canonical_index(root)
            if index is None:
                raise
    print(f"Reuse existing Stage 1 Lucene index: {index}", flush=True)
    return index


def encode_stage2_bundle_batch(encoder, batch, dimension):
    import torch.nn.functional as F

    batch_size = len(batch)
    view_count = len(encoder.selected)
    view_shape = (batch_size, view_count, dimension)
    whole_shape = (batch_size, dimension)
    raw_views, packed_whole = encoder.encode_dense_view_bundle(batch)
    if tuple(raw_views.shape) != view_shape:
        raise ValueError(
            f"Expected raw view embeddings of shape {view_shape}, got {tuple(raw_views.shape)}"
        )
    if tuple(packed_whole.shape) != whole_shape:
        raise ValueError(
            f"Expected packed whole embeddings of shape {whole_shape}, got {tuple(packed_whole.shape)}"
        )
    raw_views = raw_views.float()
    packed_whole = packed_whole.float()
    views = checked_vectors(F.normalize(raw_views, dim=-1).cpu().numpy(), view_shape)
    view_sums = checked_finite(raw_views.sum(dim=1).cpu().numpy(), whole_shape)
    packed_whole = checked_finite(packed_whole.cpu().numpy(), whole_shape)
    return Stage2BatchEncoding(views=views, view_sums=view_sums, packed_whole=packed_whole)


def encode_stage2_batch(encoder, batch, dimension, *, pooled):
    """Compatibility wrapper for callers that need one legacy representation."""
    encoding = encode_stage2_bundle_batch(encoder, batch, dimension)
    return encoding.view_sums if pooled else encoding.views


def build_stage2(path, encoder, records, dimension, batch_size, *, rank=0, world=1):
    from tqdm import tqdm

    row_count = len(records)
    view_count = len(encoder.selected)
    specifications = (
        (STAGE2_VIEWS_FILE, np.float16, (row_count, view_count, dimension)),
        (STAGE2_VIEW_SUMS_FILE, np.float32, (row_count, dimension)),
        (STAGE2_PACKED_WHOLE_FILE, np.float32, (row_count, dimension)),
    )
    arrays = {}
    for filename, dtype, shape in specifications:
        shard_name = (
            f"{Path(filename).stem}_rank{rank:04d}.npy"
            if world > 1 else filename
        )
        arrays[filename] = np.lib.format.open_memmap(
            path / shard_name, mode="w+", dtype=dtype, shape=shape,
        )
    offset = 0
    parts = batches(records, batch_size)
    try:
        for batch in tqdm(parts, total=(len(records) + batch_size - 1) // batch_size, desc="Encode Stage 2 corpus"):
            encoding = encode_stage2_bundle_batch(encoder, batch, dimension)
            stop = offset + len(batch)
            arrays[STAGE2_VIEWS_FILE][offset:stop] = encoding.views
            arrays[STAGE2_VIEW_SUMS_FILE][offset:stop] = encoding.view_sums
            arrays[STAGE2_PACKED_WHOLE_FILE][offset:stop] = encoding.packed_whole
            offset += len(batch)
        for array in arrays.values():
            array.flush()
    finally:
        del arrays


def finalize_stage2(path, records, dimension, view_count, world):
    if world == 1:
        write_ids(path, records)
        return
    specifications = (
        (STAGE2_VIEWS_FILE, np.float16, (len(records), view_count, dimension)),
        (STAGE2_VIEW_SUMS_FILE, np.float32, (len(records), dimension)),
        (STAGE2_PACKED_WHOLE_FILE, np.float32, (len(records), dimension)),
    )
    for filename, dtype, shape in specifications:
        shards = load_rank_shards(
            path, filename, shape, dtype,
            world=world, total_rows=len(records),
        )
        close_rank_shards(shards)
    write_ids(path, records)
    print(
        f"Stage 2 bundle finalized with {world} rank shards and three representations: {path}",
        flush=True,
    )


def all_hierarchical_views_selection():
    """Build the static ten-view selection used by the all-views mode."""
    import adaptive_views as views

    pool_mode = views.HIERARCHICAL_POOL
    pool = views.view_pool(pool_mode)
    selected = [dict(label=row["label"], aspect=row["aspect"]) for row in pool]
    expected_labels = list("ABCDEFGHIJ")
    if ([row["label"] for row in selected] != expected_labels or len(selected) != 10):
        raise ValueError("All-views mode requires the ten hierarchical A-J perspectives")
    mode = views.resolve_modality(None)
    selection = views.add_pool_mode(dict(
        selection_strategy=ALL_VIEWS_STRATEGY,
        selection_modality=mode,
        selected_count=len(selected),
        pool=pool,
        selected=selected,
    ), pool_mode)
    selection["views_fingerprint"] = views.views_fingerprint(selected, mode, pool_mode=pool_mode)
    selection["fingerprint"] = views.digest(selection)
    return selection


def select_views(args, model, processor, identity, *, prepare):
    if args.view_selection_mode == "all":
        selection = all_hierarchical_views_selection()
        print(f"View selection mode: all ({selection['selected_count']} hierarchical A-J views)", flush=True)
        return selection

    import adaptive_views as views
    from adaptive_view_encoding import selection_source_pools, source_pools
    from adaptive_view_probability_mass import ProbabilityMassStrategy
    import three_stage_retrieval_pipeline_adaptive_views as api

    options = views.AdaptiveViewArguments(
        view_probability_mass=True,
        view_probability_mass_threshold=args.view_probability_mass_threshold,
        view_probability_mass_include_crossing=args.view_probability_mass_include_crossing,
        view_selection_pmi=args.view_selection_pmi, view_pmi_prior_prompt_mode=args.view_pmi_prior_prompt_mode,
        view_selection_hierarchical=args.use_hierarchical_views, view_example_max_tokens=args.view_example_max_tokens,
        view_selection_rounds=args.view_selection_rounds, view_selection_seed=args.view_selection_seed,
        view_example_mode=args.view_example_mode,
        view_texts_per_round=args.view_texts_per_round,
        view_images_per_round=args.view_images_per_round,
        view_selection_sampling_policy=args.view_selection_sampling_policy,
        adaptive_data_root=str(args.data_root),
    )
    strategy = ProbabilityMassStrategy(
        options, SimpleNamespace(model_name_or_path=str(args.retrieval_model_name_or_path)),
        SimpleNamespace(sparse_output_dir=args.selection_cache_root), args.task_type,
    )
    split = args.view_selection_split or args.dataset_split
    mode = views.resolve_modality(options.view_selection_modality)
    preloaded_source = None
    source_fingerprint = None
    if options.view_selection_sampling_policy != "legacy":
        selection_args = SimpleNamespace(**{**vars(args), "dataset_split": split})
        texts, images, mode, source_fingerprint = selection_source_pools(
            selection_args,
            api,
            mode,
            sampling_policy=options.view_selection_sampling_policy,
        )
        options.view_selection_modality = mode
        options.view_selection_source_fingerprint = source_fingerprint
        preloaded_source = (texts, images)
    options.retrieval_query_type = (
        args.query_type if args.task_type == "ir" else None
    )
    sampling = views.selection_sampling(options, mode, model_config=model.config)
    key = views.selection_cache_key(
        identity, args.dataset_name, split, mode, sampling, args.data_root,
        pmi=options.view_selection_pmi, prior_prompt_mode=options.view_pmi_prior_prompt_mode,
        strategy=strategy.configuration, pool_mode=views.options_pool_mode(options),
        source_fingerprint=source_fingerprint,
        retrieval_query_type=options.retrieval_query_type,
    )
    path = views.selection_cache_path(args.selection_cache_root, args.retrieval_model_name_or_path, args.dataset_name, key)
    if path.is_file():
        selection = views.load_selection(
            path, identity=identity, dataset=args.dataset_name, selection_modality=mode,
            view_selection_pmi=options.view_selection_pmi,
            view_pmi_prior_prompt_mode=options.view_pmi_prior_prompt_mode,
            view_selection_sampling_policy=options.view_selection_sampling_policy,
            view_selection_hierarchical=args.use_hierarchical_views, view_probability_mass=True,
            view_probability_mass_threshold=args.view_probability_mass_threshold,
            view_probability_mass_include_crossing=args.view_probability_mass_include_crossing,
        )
        views.require_equal(selection["sampling"], sampling, "View selection sampling")
        strategy.report(selection, reused=True)
        return selection
    if not prepare:
        raise FileNotFoundError(
            f"Missing cumulative view selection {path}. Run encode, prepare or all with the same view-selection settings."
        )
    if preloaded_source is None:
        texts, images = source_pools(
            SimpleNamespace(**{**vars(args), "dataset_split": split}), api, mode,
        )
    else:
        texts, images = preloaded_source
    selection = strategy.choose(
        model, processor, identity, args.dataset_name, split, texts, images, options,
        report_path=path.with_name("view_selection_diagnostics.json"),
    )
    views.atomic_json(path, selection)
    return selection


def _main_process_result(context, action: Callable[[], ResultT]) -> ResultT:
    """Run a shared preparation action once and broadcast its result or error."""
    if not context.is_distributed:
        return action()
    import torch.distributed as dist

    packet: list[dict[str, Any]] = [{}]
    if context.is_main:
        try:
            packet[0] = {"result": action(), "error": None}
        except Exception as exc:
            packet[0] = {"result": None, "error": f"{type(exc).__name__}: {exc}"}
    dist.broadcast_object_list(packet, src=0)
    payload = packet[0]
    if payload.get("error") is not None:
        raise RuntimeError(f"Rank-0 preparation failed: {payload['error']}")
    return payload["result"]


def _collective_local_result(context, action: Callable[[], ResultT]) -> ResultT:
    """Keep ranks synchronized when one rank-local stage raises an exception."""
    result, failure = None, None
    try:
        result = action()
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    if not context.is_distributed:
        if failure is not None:
            raise RuntimeError(failure)
        return result
    import torch.distributed as dist

    failures = cast(list[str | None], [None for _ in range(context.world_size)])
    dist.all_gather_object(failures, failure)
    errors = [error for error in failures if error is not None]
    if errors:
        raise RuntimeError(f"Rank-local stage failed: {errors[0]}")
    return result


def _query_shard(queries, context):
    return queries[context.rank::context.world_size]


def query_progress_label(stage, rank, world):
    label = f"{stage} queries"
    return f"{label} rank={rank}/{world}" if world > 1 else label


def query_progress(total, stage, rank, world):
    from tqdm import tqdm

    return tqdm(
        total=total,
        desc=query_progress_label(stage, rank, world),
        unit="query",
        dynamic_ncols=True,
    )


class QueryProgressObserver:
    """Adapt reranker query iteration to a stage-labelled tqdm bar."""

    def __init__(self, stage, rank, world):
        self.description = query_progress_label(stage, rank, world)

    def progress(
        self, items, *, total, total_items, item_count, progress_factory, desc, unit,
    ):
        del total, desc
        with progress_factory(
            total=total_items,
            desc=self.description,
            unit=unit,
            dynamic_ncols=True,
        ) as progress:
            for item in items:
                yield item
                progress.update(item_count(item))

    def iterate(self, items, *, total_items, item_count):
        from tqdm import tqdm

        yield from self.progress(
            items,
            total=total_items,
            total_items=total_items,
            item_count=item_count,
            progress_factory=tqdm,
            desc=self.description,
            unit="item",
        )


def _max_stage_seconds(seconds, context):
    if not context.is_distributed:
        return seconds
    import torch.distributed as dist

    values = cast(list[float | None], [None for _ in range(context.world_size)])
    dist.all_gather_object(values, float(seconds))
    return max(value for value in values if value is not None)


def synchronize_multi_scorers(context):
    """Keep every rank on the same scorer before starting the next one."""
    if context.is_distributed:
        import torch.distributed as dist

        dist.barrier()


def recall_stage1(
    args, path, encoder, queries, corpus_ids, dimension, *,
    keep_raw=False, rank=0, world=1,
):
    import three_stage_retrieval_pipeline_adaptive_views as api

    ids = [query["id"] for query in queries]
    raw_queries = {} if keep_raw else None

    def encode(batch):
        values, raw = encode_stage1_batch(encoder, batch, dimension, keep_raw=keep_raw)
        if raw_queries is not None:
            raw_queries.update(zip((row["id"] for row in batch), raw, strict=True))
        return values

    if encoder.sparse:
        from adaptive_sparse_index import canonical_index

        index = canonical_index(path)
        if index is None:
            raise FileNotFoundError(
                f'Missing Stage 1 Lucene index at {path / "collection" / "index"}. '
                f'Run index --sparse-root "{path}", or use prepare or all.'
            )
        topics = {}
        with query_progress(len(queries), "Stage 1", rank, world) as progress:
            for batch in batches(queries, args.retrieval_batch_size):
                topics.update((row["id"], api._vector_to_topic(vector))
                              for row, vector in zip(batch, encode(batch), strict=True))
                progress.update(len(batch))
        if ids:
            from tqdm import tqdm

            with tqdm(
                total=None,
                desc=query_progress_label("Stage 1 Lucene search", rank, world),
                unit="query",
                dynamic_ncols=True,
            ) as progress:
                run = api.retrieve_sparse_topics_from_lucene(
                    index, topics, ids, args.stage1_depth, args.sparse_threads,
                )
                progress.update(len(ids))
        else:
            run = {}
        return run, raw_queries
    from dense_search import load_dense_index, search_batch

    index, lookup, resources = load_dense_index(path, dimension)
    if lookup != corpus_ids:
        raise ValueError("Stage 1 dense candidate IDs do not match the current corpus")
    run = {}
    with query_progress(len(queries), "Stage 1", rank, world) as progress:
        for batch in batches(queries, args.retrieval_batch_size):
            values = encode(batch)
            run.update(search_batch(index, values, lookup, [row["id"] for row in batch], args.stage1_depth))
            progress.update(len(batch))
    return run, raw_queries


def score_views(query, candidates, scorer):
    """Score one V×D query against a batch of N×V×D candidates."""
    if scorer == "aligned":
        return np.einsum("vd,nvd->nv", query, candidates).mean(axis=1)
    if scorer == "maxsim":
        return np.einsum("vd,nwd->nvw", query, candidates).max(axis=2).mean(axis=1)
    raise ValueError(f"Unknown Stage 2 scorer: {scorer}")


class ShardedCorpusVectors:
    """Read global corpus rows from rank shards without merging them."""

    def __init__(self, shards):
        if not shards:
            raise ValueError("Sharded corpus vectors require at least one shard")
        self.shards = tuple(shards)
        self.dtype = self.shards[0].dtype
        self.row_shape = tuple(self.shards[0].shape[1:])
        self.starts = np.cumsum([0, *(shard.shape[0] for shard in self.shards[:-1])])
        self.lengths = np.asarray([shard.shape[0] for shard in self.shards])
        self.shape = (sum(self.lengths.tolist()), *self.row_shape)

    def __len__(self):
        return self.shape[0]

    def close(self):
        close_rank_shards(self.shards)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getitem__(self, key):
        scalar = not isinstance(key, slice) and np.asarray(key).ndim == 0
        if isinstance(key, slice):
            indices = np.arange(self.shape[0], dtype=np.int64)[key]
        else:
            indices = np.atleast_1d(np.asarray(key, dtype=np.int64))
        if indices.ndim != 1:
            raise TypeError("Corpus vector indices must be one-dimensional")
        indices = np.where(indices < 0, indices + self.shape[0], indices)
        if ((indices < 0) | (indices >= self.shape[0])).any():
            raise IndexError("Corpus vector index out of range")
        result = np.empty((len(indices), *self.row_shape), dtype=self.dtype)
        for shard, start, length in zip(self.shards, self.starts, self.lengths, strict=True):
            end = start + length
            mask = (indices >= start) & (indices < end)
            if mask.any():
                result[mask] = shard[indices[mask] - start]
        return result[0] if scalar else result


def load_corpus_vectors(path, filename, corpus_ids, shape, dtype):
    ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
    if ids != corpus_ids:
        raise ValueError(f"Candidate IDs for {path / filename} do not match the current corpus")
    global_path = path / filename
    if global_path.is_file():
        vectors = np.load(global_path, mmap_mode="r", allow_pickle=False)
        if vectors.shape != shape or vectors.dtype != dtype:
            raise ValueError(f"Expected {global_path} to have dtype={np.dtype(dtype)} and shape={shape}")
        return vectors
    shard_paths = rank_shard_paths(path, filename)
    return ShardedCorpusVectors(load_rank_shards(
        path, filename, shape, dtype,
        world=len(shard_paths), total_rows=shape[0],
    ))


def normalized_rows(vectors, ids, label):
    norms = np.linalg.norm(vectors, axis=-1)
    invalid = np.flatnonzero(~np.isfinite(norms) | (norms == 0))
    if invalid.size:
        raise ValueError(f"Cannot normalize {label} {ids[invalid[0]]!r}: zero or non-finite norm")
    return vectors / norms[:, None]


def normalized_means(sums, count, ids, kind):
    return normalized_rows(sums / np.float32(count), ids, f"the mean for {kind}")


def mean_vectors(view_sums, whole_vectors, selected_count, ids, kind) -> np.ndarray:
    """Normalize the exact component mean used by the existing pooled scorer."""
    vectors = np.asarray(view_sums, dtype=np.float32)
    count = int(selected_count)
    if count < 1:
        raise ValueError("Mean retrieval requires at least one selected view")
    if whole_vectors is not None:
        whole_vectors = np.asarray(whole_vectors, dtype=np.float32)
        if whole_vectors.shape != vectors.shape:
            raise ValueError(
                f"Whole-vector shape {whole_vectors.shape} differs from view-sum shape {vectors.shape}"
            )
        vectors = vectors + whole_vectors
        count += 1
    if vectors.shape[0] != len(ids):
        raise ValueError(f"Mean vectors {vectors.shape[0]} do not align with {len(ids)} IDs")
    return normalized_means(vectors, count, ids, kind)


def build_mean_index(
    path: Path,
    stage2_path: Path,
    corpus_ids: list[str],
    dimension: int,
    selected_count: int,
    whole_source: str,
    rank: int,
    world: int,
) -> None:
    """Write one normalized corpus-mean shard for the distributed rank."""
    shape = (len(corpus_ids), dimension)
    view_sums = load_corpus_vectors(
        stage2_path, STAGE2_VIEW_SUMS_FILE, corpus_ids, shape, np.float32,
    )
    whole_vectors = None
    if whole_source == WHOLE_SOURCE_STAGE2:
        whole_vectors = load_corpus_vectors(
            stage2_path, STAGE2_PACKED_WHOLE_FILE, corpus_ids, shape, np.float32,
        )
    elif whole_source != WHOLE_SOURCE_NONE:
        raise ValueError(f"Unsupported mean-index whole source: {whole_source}")
    start = len(corpus_ids) * rank // world
    end = len(corpus_ids) * (rank + 1) // world
    local_ids = corpus_ids[start:end]
    vectors = mean_vectors(
        view_sums[start:end],
        None if whole_vectors is None else whole_vectors[start:end],
        selected_count,
        local_ids,
        "corpus",
    )
    filename = f"corpus_rank{rank:08d}.pkl"
    with (path / filename).open("wb") as stream:
        pickle.dump((vectors, local_ids), stream)


def finalize_mean_index(path: Path, corpus_ids: list[str], world: int) -> None:
    expected = [path / f"corpus_rank{rank:08d}.pkl" for rank in range(world)]
    actual = sorted(path.glob("corpus_*.pkl"))
    if actual != expected:
        raise ValueError(f"Expected {world} completed mean-index shards, found {len(actual)}")
    write_ids(path, [{"id": identifier} for identifier in corpus_ids])


def encode_mean_query_batch(args, aspect, batch, dimension) -> np.ndarray:
    ids = [row["id"] for row in batch]
    encoding = encode_stage2_bundle_batch(aspect, batch, dimension)
    whole_vectors = None
    if args.stage2_scorer == MEAN_WITH_WHOLE:
        whole_vectors = encoding.packed_whole
    return mean_vectors(
        encoding.view_sums, whole_vectors, len(aspect.selected), ids, "query",
    )


def recall_mean_stage1(
    args, path, aspect, queries, corpus_ids, dimension, *,
    rank=0, world=1,
):
    """Retrieve the complete corpus with normalized mean vectors."""
    from dense_search import load_dense_index, search_batch

    index, lookup, resources = load_dense_index(path, dimension)
    if lookup != corpus_ids:
        raise ValueError("Stage 1 mean candidate IDs do not match the current corpus")
    run = {}
    with query_progress(len(queries), "Stage 1", rank, world) as progress:
        for batch in batches(queries, args.retrieval_batch_size):
            values = encode_mean_query_batch(args, aspect, batch, dimension)
            run.update(search_batch(
                index, values, lookup, [row["id"] for row in batch], args.stage1_depth,
            ))
            progress.update(len(batch))
    return run


def mean_index_configuration(
    config: dict[str, Any],
    scorer: str,
    selected_count: int,
    stage2_artifact_fingerprint: str,
    whole_source: str,
) -> dict[str, Any]:
    if whole_source not in (WHOLE_SOURCE_NONE, WHOLE_SOURCE_STAGE2):
        raise ValueError(f"Unsupported mean-index whole source: {whole_source}")
    result = dict(
        config,
        mean_index_version=2,
        retrieval_order=MEAN_FIRST,
        scorer=scorer,
        selected_count=selected_count,
        representation="l2_normalized_component_mean",
        stage2_artifact_fingerprint=stage2_artifact_fingerprint,
        whole_source=whole_source,
    )
    return result


def mean_first_metadata(
    config: dict[str, Any],
    *,
    mean_index_path: Path,
    views_path: Path,
    selection: dict[str, Any],
    scorer: str,
    whole_source: str,
    stage2_artifact_fingerprint: str,
    stage1_depth: int,
    device: str,
    retrieval_batch_size: int,
) -> dict[str, Any]:
    result = dict(
        config,
        retrieval_order=MEAN_FIRST,
        stage1_scorer=scorer,
        stage1_artifact=str(mean_index_path),
        views_artifact=str(views_path),
        stage2_artifact_fingerprint=stage2_artifact_fingerprint,
        selection=selection,
        stage1_depth=stage1_depth,
        device=device,
        retrieval_batch_size=retrieval_batch_size,
        sparse_threads=None,
        whole_source=whole_source,
    )
    if whole_source == WHOLE_SOURCE_STAGE2:
        result["packed_whole_artifact"] = str(views_path / STAGE2_PACKED_WHOLE_FILE)
    return result


def rank_stage2(args, stage1, path, encoder, queries, corpus_ids, dimension, *,
                whole_path=None, whole_queries=None, rank=0, world=1):
    from three_stage_retrieval_pipeline_adaptive_views import _top_ids

    view_count = len(encoder.selected)
    scorer = args.stage2_scorer
    pooled = scorer in MEAN_SCORERS
    view_scorer = VIEW_SCORERS_WITH_WHOLE.get(scorer, scorer)
    whole_shape = (len(corpus_ids), dimension)
    shape = whole_shape if pooled else (len(corpus_ids), view_count, dimension)
    filename, dtype = (
        (STAGE2_VIEW_SUMS_FILE, np.float32)
        if pooled else (STAGE2_VIEWS_FILE, np.float16)
    )
    candidates = load_corpus_vectors(path, filename, corpus_ids, shape, dtype)
    offsets = {doc: index for index, doc in enumerate(corpus_ids)}
    whole_candidates = None
    if scorer in WHOLE_SCORERS:
        if whole_path is None or whole_queries is None:
            raise ValueError(f"{scorer} requires raw Stage 1 corpus and query vectors")
        whole_candidates = load_corpus_vectors(whole_path, "whole_raw.npy", corpus_ids, whole_shape, np.float32)

    rankings = {query["id"]: {} for query in queries}
    nonempty = [query for query in queries if stage1[query["id"]]]
    with query_progress(len(nonempty), "Stage 2", rank, world) as progress:
        for batch in batches(nonempty, args.retrieval_batch_size):
            encoding = encode_stage2_bundle_batch(encoder, batch, dimension)
            vectors = encoding.view_sums if pooled else encoding.views
            for query, vector in zip(batch, vectors, strict=True):
                qid = query["id"]
                docs = _top_ids(stage1[qid], args.stage1_depth)
                missing = next((doc for doc in docs if doc not in offsets), None)
                if missing is not None:
                    raise ValueError(f"Stage 1 candidate {missing!r} has no view vectors for query {qid!r}")
                rows = [offsets[doc] for doc in docs]
                block = candidates[rows].astype(np.float32, copy=False)
                if pooled:
                    count = view_count
                    if whole_candidates is not None:
                        block += whole_candidates[rows]
                        vector = vector + whole_queries[qid]
                        count += 1
                    pooled_query = normalized_means(vector[None], count, [qid], "query")[0]
                    pooled_candidates = normalized_means(block, count, docs, "candidate")
                    scores = pooled_candidates @ pooled_query
                else:
                    checked_vectors(block, (len(docs), *shape[1:]))
                    # Renormalize after decoding float16 so both scores are cosine similarities.
                    block /= np.linalg.norm(block, axis=-1, keepdims=True)
                    if whole_candidates is not None:
                        whole_block = normalized_rows(whole_candidates[rows], docs, "the whole vector for candidate")
                        whole_query = normalized_rows(whole_queries[qid][None], [qid], "the whole vector for query")
                        block = np.concatenate((block, whole_block[:, None]), axis=1)
                        vector = np.concatenate((vector, whole_query), axis=0)
                    scores = score_views(vector, block, view_scorer)
                order = np.argsort(-scores, kind="stable")[:args.stage2_depth]
                rankings[qid] = {docs[index]: float(scores[index]) for index in order}
            progress.update(len(batch))
    return rankings


def load_encoder(args, *, local_rank=-1):
    import torch
    from adaptive_views import family_of
    from adaptive_view_encoding import configure_processor
    from qwen_vl_prompts import is_native_qwen_checkpoint

    checkpoint = args.retrieval_model_name_or_path
    device = torch.device("cuda", local_rank) if local_rank >= 0 else torch.device(args.device)
    if device.type == "cpu" and args.dtype != "float32":
        raise ValueError("CPU retrieval requires float32.")
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Missing local checkpoint config.json at {checkpoint}")
    dtype = getattr(torch, args.dtype)
    if is_native_qwen_checkpoint(checkpoint):
        from qwen_vl_pipeline import load_native_qwen

        model, processor = load_native_qwen(checkpoint, dtype=dtype, device=device, local_files_only=True)
        return model, configure_processor(model.config, processor, "after_pad"), family_of(model.config)

    from transformers import AutoConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor
    from llava_resolution import configure, validate_checkpoint

    validate_checkpoint(checkpoint, args.llava_image_mode)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    family = family_of(config)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        checkpoint, config=config, attn_implementation="sdpa", torch_dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    processor = LlavaNextProcessor.from_pretrained(checkpoint, local_files_only=True)
    processor = configure(model, processor, args.llava_image_mode)
    return model, configure_processor(model.config, processor, "after_pad"), family


def image_source_identity(source):
    if isinstance(source, dict):
        source = source.get("bytes") or source.get("path")
    if isinstance(source, (bytes, bytearray, memoryview)):
        return {"sha256": sha256(source).hexdigest()}
    if isinstance(source, (str, Path)) and source:
        return {"path": str(Path(source).resolve())}
    raise ValueError("An image candidate must provide a file path or image bytes.")


def corpus_config(args, records, model_identity, dimension):
    from adaptive_views import digest

    config = dict(model=model_identity, dataset=args.dataset_name, split=args.dataset_split,
                  data_root=str(args.data_root), dimension=dimension)
    if args.task_type == "tbpr" and args.tbpr_type != "origin_type":
        # Legacy TBPR artifacts used origin_type without a manifest field.
        config["tbpr_type"] = args.tbpr_type
    modality = corpus_modality(args.task_type, args.query_type)
    if modality == "text":
        contents = [(row["id"], row["text"]) for row in records]
        return dict(config, version=TEXT_ENCODING_VERSION, corpus=digest(contents))

    contents = [(row["id"], row["text"], image_source_identity(row.get("image"))) for row in records]
    return dict(config, version=IMAGE_ENCODING_VERSION, task_type=args.task_type, query_type=args.query_type,
                corpus_modality=modality, corpus=digest(contents))


def encoding_execution_configuration(args, *, distributed=False):
    device_type = (
        "cuda"
        if distributed else
        str(getattr(args, "device", "cpu")).split(":", 1)[0]
    )
    return {
        "device_type": device_type,
        "retrieval_batch_size": int(args.retrieval_batch_size),
    }


def stage1_artifact_configuration(config, args, encoder, *, execution):
    return dict(
        config,
        method=args.stage1_method,
        sparse_length=args.sparse_length if encoder.sparse else None,
        stage1_encoding_bundle_version=STAGE1_RAW_BUNDLE_VERSION,
        stores_raw_whole=True,
        representation="whole_input_last_token_fp32",
        execution=execution,
    )


def aspect_artifact_configuration(
    config,
    family,
    selection,
    task_type,
    tbpr_type,
    view_position_mode,
    *,
    retrieval_batch_size,
    device_type,
):
    from adaptive_view_encoding import TBPR_PROMPT_5

    view_prompt_type = TBPR_PROMPT_5 if task_type == "tbpr" and tbpr_type == "type" else None
    result = dict(
        config,
        views=selection["selected"],
        views_fingerprint=selection["views_fingerprint"],
    )
    if view_prompt_type is not None:
        result["view_prompt_type"] = view_prompt_type
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        result["view_position_mode"] = view_position_mode
    result["stage2_encoding_bundle_version"] = STAGE2_ENCODING_BUNDLE_VERSION
    result["representations"] = {
        "views": "l2_normalized_per_view_fp16",
        "view_sums": "unnormalized_raw_view_sum_fp32",
        "packed_whole": "packed_row0_last_hidden_fp32",
    }
    result["execution"] = {
        "device_type": device_type,
        "retrieval_batch_size": int(retrieval_batch_size),
    }
    return result, view_prompt_type


def legacy_aspect_artifact_configuration(
    config,
    family,
    selection,
    task_type,
    tbpr_type,
    view_position_mode,
    *,
    pooled,
):
    """Reconstruct old manifests only for recover-stage2 compatibility."""
    from adaptive_view_encoding import TBPR_PROMPT_5

    view_prompt_type = TBPR_PROMPT_5 if task_type == "tbpr" and tbpr_type == "type" else None
    result = dict(
        config,
        views=selection["selected"],
        views_fingerprint=selection["views_fingerprint"],
    )
    if view_prompt_type is not None:
        result["view_prompt_type"] = view_prompt_type
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        result["view_position_mode"] = view_position_mode
    if pooled:
        result["representation"] = "raw_view_sum_fp32"
    return result


def recover_stage2_artifact(
    staging_root: Path,
    final_root: Path,
    records,
    dimension,
    view_count,
    pooled,
    configuration,
    bundle=None,
):
    from adaptive_views import atomic_json

    raw_staging = staging_root.expanduser()
    if raw_staging.is_symlink():
        raise ValueError(f"Staging root must not be a symbolic link: {raw_staging}")
    staging = raw_staging.resolve()
    final = final_root.expanduser().resolve()
    if not staging.is_dir():
        raise ValueError(f"Staging root must be a real directory: {staging}")
    if staging.parent != final.parent:
        raise ValueError(f"Staging and final artifact must share a parent directory: {staging} vs {final}")
    if final.exists():
        raise FileExistsError(f"Final Stage 2 artifact already exists: {final}")
    if bundle is None:
        bundle = (
            configuration.get("stage2_encoding_bundle_version")
            == STAGE2_ENCODING_BUNDLE_VERSION
        )
    if bundle:
        specifications = (
            (STAGE2_VIEWS_FILE, np.float16, (len(records), view_count, dimension)),
            (STAGE2_VIEW_SUMS_FILE, np.float32, (len(records), dimension)),
            (STAGE2_PACKED_WHOLE_FILE, np.float32, (len(records), dimension)),
        )
    else:
        filename, dtype, row_shape = (
            ("view_sums.npy", np.float32, (dimension,))
            if pooled else
            ("views.npy", np.float16, (view_count, dimension))
        )
        specifications = ((filename, dtype, (len(records), *row_shape)),)
    shard_count = None
    for filename, dtype, shape in specifications:
        shard_paths = rank_shard_paths(staging, filename)
        if shard_count is None:
            shard_count = len(shard_paths)
        elif len(shard_paths) != shard_count:
            raise ValueError("Stage 2 bundle files contain different rank-shard counts")
        shards = load_rank_shards(
            staging, filename, shape, dtype,
            world=shard_count, total_rows=len(records),
        )
        close_rank_shards(shards)
    for filename, _, _ in specifications:
        partial_global = staging / filename
        if partial_global.exists():
            archived_partial = staging / f"{partial_global.stem}.partial.npy"
            if archived_partial.exists():
                raise FileExistsError(f"Partial artifact backup already exists: {archived_partial}")
            partial_global.rename(archived_partial)
            print(f"Preserved interrupted global artifact: {archived_partial}", flush=True)
    write_ids(staging, records)
    atomic_json(staging / "manifest.json", configuration)
    staging.rename(final)
    print(
        f"Recovered Stage 2 artifact: {final} "
        f"({shard_count} rank shards, rows={len(records)})",
        flush=True,
    )
    return final


def recover_stage2(args):
    import adaptive_views as views
    from qwen_vl_pipeline import corpus_kind, dataset_records
    import three_stage_retrieval_pipeline_adaptive_views as api

    dataset = api.build_dataset(args)
    records = dataset_records(dataset, args.task_type, corpus_kind(args.task_type, args.query_type))
    for record in records:
        record["id"] = api._normalise_id(record["id"])
        record["text"] = api._plain_text(record.get("text", ""))
    ids = [record["id"] for record in records]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Recovery corpus IDs must be nonempty and unique")
    model, processor, family = load_encoder(args)
    identity = views.model_identity(str(args.retrieval_model_name_or_path), model.config, processor, dtype=args.dtype)
    dimension = model.config.text_config.hidden_size
    config = corpus_config(args, records, identity, dimension)
    selection = select_views(args, model, processor, identity, prepare=False)
    view_position_mode = normalize_view_position_mode(
        getattr(args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    pooled = args.stage2_scorer in MEAN_SCORERS
    aspect_config, _ = aspect_artifact_configuration(
        config, family, selection, args.task_type, args.tbpr_type, view_position_mode,
        retrieval_batch_size=args.retrieval_batch_size,
        device_type=str(getattr(args, "device", "cpu")).split(":", 1)[0],
    )
    fingerprint = views.digest(aspect_config)[:16]
    staging = args.staging_root
    is_bundle = staging.name.startswith(f".views-{fingerprint}-")
    if not is_bundle:
        legacy_config = legacy_aspect_artifact_configuration(
            config, family, selection, args.task_type, args.tbpr_type,
            view_position_mode, pooled=pooled,
        )
        fingerprint = views.digest(legacy_config)[:16]
        is_bundle = False
    if not staging.name.startswith(f".views-{fingerprint}-"):
        raise ValueError(
            f"Staging directory {staging} does not match any reconstructed artifact fingerprint; "
            "use the original dataset, model, prompts, selection and position settings"
        )
    if not is_bundle:
        aspect_config = legacy_config
    final = args.artifact_root / args.dataset_name / f"views-{fingerprint}"
    return recover_stage2_artifact(
        staging, final, records, dimension, len(selection["selected"]), pooled,
        aspect_config, bundle=is_bundle,
    )


def retrieve(args, distributed_context=None) -> dict[str, Any]:
    import adaptive_views as views
    from adaptive_view_encoding import AdaptiveEncoder
    from qwen_vl_pipeline import corpus_kind, dataset_records, query_kind
    import three_stage_retrieval_pipeline_adaptive_views as api
    import torch.distributed as dist

    context = distributed_context or api.DistributedContext()
    will_prepare = args.action != "search"
    will_search = args.action in {"search", "all"}
    dataset = api.build_dataset(args)
    records = dataset_records(dataset, args.task_type, corpus_kind(args.task_type, args.query_type))
    queries = dataset_records(dataset, args.task_type, query_kind(args.task_type, args.query_type)) if will_search else []
    for group in ((records, queries) if will_search else (records,)):
        for item in group:
            item["id"] = api._normalise_id(item["id"])
            item["text"] = api._plain_text(item.get("text", ""))
        ids = [item["id"] for item in group]
        if not ids or not all(ids) or len(set(ids)) != len(ids):
            raise ValueError("Corpus and query IDs must be nonempty and unique.")
    if args.task_type == "it2t" and any(not row["text"].strip() or row.get("image") is None for row in queries):
        raise ValueError("Image-text queries require both an image and query text.")

    model, processor, family = load_encoder(
        args, local_rank=context.local_rank if context.is_distributed else -1,
    )
    identity = views.model_identity(str(args.retrieval_model_name_or_path), model.config, processor, dtype=args.dtype)
    dimension = model.config.text_config.hidden_size
    config = corpus_config(args, records, identity, dimension)
    whole = WholeEncoder(model, processor, family, args)
    selection = _main_process_result(
        context,
        lambda: select_views(args, model, processor, identity, prepare=will_prepare),
    )
    view_position_mode = normalize_view_position_mode(
        getattr(args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    mean_first = args.retrieval_order == MEAN_FIRST
    keep_query_whole = args.stage2_scorer in WHOLE_SCORERS
    execution = encoding_execution_configuration(
        args, distributed=context.is_distributed,
    )
    world_size = context.world_size
    local_records, _, _ = record_shard(records, context.rank, world_size)
    stage1_path = None
    whole_config = None
    whole_fingerprint = None
    if not mean_first:
        whole_config = stage1_artifact_configuration(
            config, args, whole, execution=execution,
        )
        whole_fingerprint = views.digest(whole_config)
        stage1_path = distributed_artifact(
            context,
            args.artifact_root / args.dataset_name
            / f"whole-{args.stage1_method}-{whole_fingerprint[:16]}",
            whole_config,
            prepare=will_prepare,
            build=lambda path: build_stage1(
                path, whole, local_records, dimension, keep_raw=True,
                rank=context.rank, world=world_size,
            ),
            finalize=lambda path: finalize_stage1(
                path, records, dimension, keep_raw=True,
                sparse=whole.sparse, world=world_size,
            ),
        )
    aspect_model_args = SimpleNamespace(
        model_name_or_path=str(args.retrieval_model_name_or_path),
        eol_type="disassembleeol_separate", calculate_type="concat",
    )
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        aspect_model_args.view_position_mode = view_position_mode
    aspect_config, view_prompt_type = aspect_artifact_configuration(
        config, family, selection, args.task_type, args.tbpr_type, view_position_mode,
        retrieval_batch_size=args.retrieval_batch_size,
        device_type=execution["device_type"],
    )
    aspect_fingerprint = views.digest(aspect_config)
    aspect = AdaptiveEncoder(model, processor, aspect_model_args, SimpleNamespace(
        dataset_name=args.dataset_name, sparse_manual=False, reps_loc="after_pad", tbpr_type=args.tbpr_type,
        view_prompt_type=view_prompt_type,
    ), args.task_type, selection)
    stage2_path = distributed_artifact(
        context,
        args.artifact_root / args.dataset_name
        / f"views-{aspect_fingerprint[:16]}",
        aspect_config,
        prepare=will_prepare,
        build=lambda path: build_stage2(
            path, aspect, local_records, dimension, args.retrieval_batch_size,
            rank=context.rank, world=world_size,
        ),
        finalize=lambda path: finalize_stage2(
            path, records, dimension, len(selection["selected"]), world_size,
        ),
    )
    mean_index_path = None
    if mean_first:
        whole_source = (
            WHOLE_SOURCE_STAGE2
            if args.stage2_scorer == MEAN_WITH_WHOLE
            else WHOLE_SOURCE_NONE
        )
        mean_index_config = mean_index_configuration(
            config,
            args.stage2_scorer,
            len(selection["selected"]),
            aspect_fingerprint,
            whole_source,
        )
        mean_index_path = distributed_artifact(
            context,
            args.artifact_root / args.dataset_name
            / f"mean-{args.stage2_scorer}-{views.digest(mean_index_config)[:16]}",
            mean_index_config,
            prepare=will_prepare,
            build=lambda path: build_mean_index(
                path, stage2_path, [record["id"] for record in records], dimension,
                len(selection["selected"]), whole_source, context.rank, world_size,
            ),
            finalize=lambda path: finalize_mean_index(
                path, [record["id"] for record in records], world_size,
            ),
        )
    if args.action in {"prepare", "all"} and whole.sparse and stage1_path is not None:
        _main_process_result(
            context,
            lambda: index_stage1(stage1_path, threads=args.sparse_threads),
        )
    corpus_ids = [record["id"] for record in records]
    artifacts = {
        "stage1": None if stage1_path is None else str(stage1_path),
        "stage2": str(stage2_path),
        "packed_whole": str(stage2_path / STAGE2_PACKED_WHOLE_FILE),
        "mean_index": None if mean_index_path is None else str(mean_index_path),
    }
    if not will_search:
        if context.is_main:
            if mean_first:
                print(f"Mean Stage 1 artifact: {mean_index_path}\nViews artifact: {stage2_path}")
                if stage1_path is not None:
                    print(f"Whole raw artifact: {stage1_path}")
            else:
                print(f"Stage 1 artifact: {stage1_path}\nStage 2 artifact: {stage2_path}")
            if stage1_path is not None and whole.sparse and args.action == "encode":
                print(
                    f'Build index: python -B src/three_stage_retrieval_pipeline_multiview.py '
                    f'index --sparse-root "{stage1_path}"',
                )
        return {"artifacts": artifacts}

    if mean_first:
        if mean_index_path is None:
            raise RuntimeError("mean_first retrieval requires a published mean-index artifact")
        metadata = mean_first_metadata(
            config,
            mean_index_path=mean_index_path,
            views_path=stage2_path,
            selection=selection,
            scorer=args.stage2_scorer,
            whole_source=whole_source,
            stage2_artifact_fingerprint=aspect_fingerprint,
            stage1_depth=args.stage1_depth,
            device=args.device,
            retrieval_batch_size=args.retrieval_batch_size,
        )
    else:
        whole_source = (
            WHOLE_SOURCE_STAGE1
            if args.stage2_scorer in WHOLE_SCORERS
            else WHOLE_SOURCE_NONE
        )
        metadata = dict(config, stage1_artifact=str(stage1_path), stage2_artifact=str(stage2_path),
                        stage1_artifact_fingerprint=whole_fingerprint,
                        stage2_artifact_fingerprint=aspect_fingerprint,
                        selection=selection, stage1_method=args.stage1_method, stage1_depth=args.stage1_depth,
                        stage2_scorer=args.stage2_scorer, stage2_depth=args.stage2_depth,
                        whole_source=whole_source,
                        device=args.device, retrieval_batch_size=args.retrieval_batch_size,
                        sparse_threads=args.sparse_threads if whole.sparse else None)
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        metadata["view_position_mode"] = view_position_mode
    if args.task_type == "tbpr":
        metadata["tbpr_type"] = args.tbpr_type
    if args.stop_after_stage2:
        metadata["stop_after_stage2"] = True
    else:
        metadata.update(ranker=views.checkpoint_identity(args.ranker_model_name_or_path),
                        rerank_template=args.rerank_template, modify_type=args.modify_type, rerank_num=args.rerank_num,
                        rerank_batch_size=args.rerank_batch_size)
        if args.rerank_prior_mode != "text_only":
            metadata.update(
                rerank_prior_mode=args.rerank_prior_mode,
                rerank_prior_example_mode=args.rerank_prior_example_mode,
                rerank_prior_examples=args.rerank_prior_examples,
                rerank_prior_average_examples=args.rerank_prior_average_examples,
                rerank_prior_average_sweep=args.rerank_prior_average_sweep,
                rerank_prior_generated_image_count=args.rerank_prior_examples,
                rerank_prior_example_max_tokens=args.rerank_prior_example_max_tokens,
                rerank_prior_seed=args.rerank_prior_seed,
                rerank_prior_image_model_name_or_path=str(
                    args.rerank_prior_image_model_name_or_path
                ),
                rerank_prior_image_model_identity=generated_checkpoint_identity(
                    args.rerank_prior_image_model_name_or_path
                ),
                rerank_prior_image_generation_config={
                    "width": args.rerank_prior_image_width,
                    "height": args.rerank_prior_image_height,
                    "steps": args.rerank_prior_image_steps,
                    "guidance_scale": args.rerank_prior_image_guidance_scale,
                    "dtype": args.rerank_prior_image_dtype,
                    "variant": args.rerank_prior_image_variant,
                    "device": args.rerank_prior_image_device,
                    "batch_size": args.rerank_prior_image_batch_size,
                    "seed": args.rerank_prior_image_seed,
                    "negative_prompt": args.rerank_prior_image_negative_prompt,
                    "prompt_template": args.rerank_prior_image_prompt_template,
                },
                rerank_prior_generated_cache_dir=str(
                    args.rerank_prior_generated_cache_dir
                ),
            )
            metadata.update(question_demonstration_configuration(args))

    local_queries = _query_shard(queries, context)
    start = perf_counter()
    local_expected = {row["id"]: {} for row in local_queries}

    if mean_first:
        def run_local_mean_stage1():
            local_run = recall_mean_stage1(
                args, mean_index_path, aspect, local_queries, corpus_ids, dimension,
                rank=context.rank, world=context.world_size,
            )
            api._validate_query_coverage(local_expected, local_run, "Mean Stage 1 local")
            return local_run

        local_first = _collective_local_result(context, run_local_mean_stage1)
        stage1_elapsed = _max_stage_seconds(perf_counter() - start, context)
        first = api._gather_run(local_first, context)
        if context.is_distributed:
            query_counts = cast(list[int | None], [None for _ in range(context.world_size)])
            dist.all_gather_object(query_counts, len(local_queries))
            metadata["distributed"] = {
                "world_size": context.world_size,
                "per_rank_query_counts": query_counts,
            }
        else:
            metadata["distributed"] = {"world_size": 1, "per_rank_query_counts": [len(local_queries)]}
        if context.is_main:
            api._validate_query_coverage({row["id"]: {} for row in queries}, first, "Mean Stage 1")
        return {
            "first": first,
            "second": {},
            "local_first": local_first,
            "local_second": {},
            "metadata": metadata,
            "elapsed": {"stage1": stage1_elapsed},
            "artifacts": artifacts,
        }

    def run_local_stage1():
        local_run, raw_queries = recall_stage1(
            args, stage1_path, whole, local_queries, corpus_ids, dimension,
            keep_raw=keep_query_whole,
            rank=context.rank, world=context.world_size,
        )
        api._validate_query_coverage(local_expected, local_run, "Stage 1 local")
        return local_run, raw_queries

    local_first, whole_queries = _collective_local_result(context, run_local_stage1)
    stage1_elapsed = _max_stage_seconds(perf_counter() - start, context)
    start = perf_counter()
    local_second = _collective_local_result(
        context,
        lambda: rank_stage2(
            args, local_first, stage2_path, aspect, local_queries, corpus_ids, dimension,
            whole_path=stage1_path if keep_query_whole else None,
            whole_queries=whole_queries,
            rank=context.rank, world=context.world_size,
        ),
    )
    stage2_elapsed = _max_stage_seconds(perf_counter() - start, context)
    first = api._gather_run(local_first, context)
    second = api._gather_run(local_second, context)
    if context.is_distributed:
        query_counts = cast(list[int | None], [None for _ in range(context.world_size)])
        dist.all_gather_object(query_counts, len(local_queries))
        metadata["distributed"] = {
            "world_size": context.world_size,
            "per_rank_query_counts": query_counts,
        }
    else:
        metadata["distributed"] = {"world_size": 1, "per_rank_query_counts": [len(local_queries)]}
    if context.is_main:
        api._validate_query_coverage({row["id"]: {} for row in queries}, first, "Stage 1")
    return {
        "first": first,
        "second": second,
        "local_first": local_first,
        "local_second": local_second,
        "metadata": metadata,
        "elapsed": {"stage1": stage1_elapsed, "stage2": stage2_elapsed},
        "artifacts": artifacts,
    }


def _write_multiscorer_recall(
    output: Path,
    reports,
    k_values,
    *,
    include_ranker,
    include_generator=False,
):
    from adaptive_views import atomic_json
    import three_stage_retrieval_pipeline_adaptive_views as api

    atomic_json(output / "recall_metrics.json", reports)
    columns = (
        "stage2_scorer",
        *(
            ("rerank_prior_image_model_name_or_path",)
            if include_generator else ()
        ),
        *(("ranker_model_name_or_path",) if include_ranker else ()),
        "stage", "variant", "category",
        "query_count", "min_candidates", "max_candidates",
    )
    table = (
        {
            **{key: row[key] for key in columns},
            **{f"R@{k}": row["recall"][str(k)] for k in k_values},
        }
        for row in reports
    )
    api._write_metrics_csv(
        output / "recall_metrics.csv",
        table,
        [*columns, *(f"R@{k}" for k in k_values)],
    )


def prior_average_sweep_counts(requested):
    counts = list(range(10, requested + 1, 10))
    if not counts or counts[-1] != requested:
        counts.append(requested)
    return tuple(counts)


def _result_output_dir(
    args,
    result,
    output_parent,
    *,
    multi_scorers,
    multi_rankers,
    multi_generators,
):
    from adaptive_views import digest

    base = args.output_root / args.dataset_name / args.dataset_split
    source_component = prior_source_path_component(args)
    if source_component:
        base /= source_component
    sweep_count = getattr(args, "_prior_average_sweep_count", None)
    sweep_component = (
        Path("image_prior_sweep") / f"n{int(sweep_count):03d}"
        if sweep_count is not None else None
    )
    if not multi_scorers and not multi_rankers and not multi_generators:
        return base / sweep_component / digest(result["metadata"])[:16] if sweep_component else base / digest(result["metadata"])[:16]
    if output_parent is None:
        raise ValueError("Multi-run output requires a parent directory")
    result_dir = output_parent
    if sweep_component:
        result_dir /= sweep_component
    if multi_scorers:
        result_dir /= args.stage2_scorer
    if multi_generators:
        result_dir /= generated_image_directory_name(
            args.rerank_prior_image_model_name_or_path
        )
    if multi_rankers:
        result_dir /= ranker_directory_name(args.ranker_model_name_or_path)
    return result_dir


def _generated_prior_corpus_records(args, dataset) -> list[dict[str, Any]]:
    from qwen_vl_pipeline import dataset_records

    if args.task_type == "ir" and args.query_type == "image":
        return dataset_records(dataset, "ir", "text")
    if args.task_type == "it2t":
        return dataset_records(dataset, "it2t", "corpus")
    raise ValueError(
        "Generated-image reranking priors support only image-to-text IR and it2t"
    )


def _generated_prior_question_records(args, dataset) -> list[dict[str, Any]]:
    """Dataset query questions define the it2t question style to imitate."""
    from qwen_vl_pipeline import dataset_records

    if args.task_type != "it2t":
        raise ValueError(
            "Generated it2t question styles require an image-text-to-text task"
        )
    return dataset_records(dataset, "it2t", "query")


def _generated_prior_config(args) -> ImageGenerationConfig:
    return ImageGenerationConfig(
        width=args.rerank_prior_image_width,
        height=args.rerank_prior_image_height,
        steps=args.rerank_prior_image_steps,
        guidance_scale=args.rerank_prior_image_guidance_scale,
        dtype=args.rerank_prior_image_dtype,
        variant=args.rerank_prior_image_variant,
        device=args.rerank_prior_image_device,
        batch_size=args.rerank_prior_image_batch_size,
        negative_prompt=args.rerank_prior_image_negative_prompt,
        prompt_template=args.rerank_prior_image_prompt_template,
        seed=args.rerank_prior_image_seed,
    )


def _generated_prior_scope(args) -> dict[str, Any]:
    return {
        "dataset": args.dataset_name,
        "split": args.dataset_split,
        "task_type": args.task_type,
        "query_type": args.query_type,
        "generation_count": args.rerank_prior_examples,
        "sample_seed": args.rerank_prior_seed,
    }


def _generated_image_prior_example_pool(args, dataset):
    """Generate corpus-conditioned images on the calling rank."""
    source_records = _generated_prior_corpus_records(args, dataset)
    sources = sample_corpus_text_records(
        source_records,
        args.rerank_prior_examples,
        args.rerank_prior_seed,
    )
    config = _generated_prior_config(args)
    generator = DiffusersImageGenerator(
        args.rerank_prior_image_model_name_or_path,
        config,
    )
    try:
        return generate_image_pool(
            sources,
            config=config,
            generator=generator,
            artifact_root=args.rerank_prior_generated_cache_dir,
            scope=_generated_prior_scope(args),
            progress_callback=lambda message: print(message, flush=True),
        )
    finally:
        generator.close()


def _broadcast_generated_result(distributed_context, callback):
    if distributed_context is None or not distributed_context.is_distributed:
        return callback()
    import torch.distributed as dist

    packet = None
    if distributed_context.rank == 0:
        try:
            value = callback()
            packet = {"value": value, "error": None}
        except Exception as exc:
            packet = {
                "value": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    packet_list = [packet]
    dist.broadcast_object_list(packet_list, src=0)
    packet = packet_list[0]
    if packet["error"] is not None:
        raise RuntimeError(
            f"Generated-image prior preparation failed on rank 0: {packet['error']}"
        )
    return packet["value"]


def _question_generator_from_ranker(ranker):
    from PIL import Image
    from qwen_vl_prompts import render_user
    import reranker as reranker_module

    model = ranker.model
    processor = ranker.processor
    tokenizer = getattr(processor, "tokenizer", processor)

    def generate(prompt: str, image_path: str, max_new_tokens: int) -> str:
        rendered = render_user(processor, prompt)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        inputs = processor(
            text=[rendered],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs = reranker_module.move_batch(inputs, model.device)
        input_length = int(inputs["input_ids"].shape[1])
        with _TORCH.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return tokenizer.batch_decode(
            generated[:, input_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0]

    return generate


def _complete_generated_it2t_questions(
    args,
    dataset,
    pool,
    image_report,
    source_records,
    ranker,
):
    from adaptive_views import checkpoint_identity
    import importlib.metadata

    question_records = _generated_prior_question_records(args, dataset)
    profile = build_question_style_profile(question_records)
    def package_version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    question_identity = {
        "model": checkpoint_identity(args.ranker_model_name_or_path),
        "transformers_version": package_version("transformers"),
        "torch_version": package_version("torch"),
    }
    updated_pool, question_report, updated_records = generate_it2t_questions(
        pool,
        source_records,
        profile=profile,
        question_generator=_question_generator_from_ranker(ranker),
        question_model_identity=question_identity,
        artifact_root=args.rerank_prior_generated_cache_dir,
        use_demonstrations=getattr(
            args, "rerank_prior_question_use_demonstrations", True
        ),
    )
    return updated_pool, {
        **image_report,
        "question_generation": question_report,
    }, updated_records


def _run_generated_stage3(
    args,
    hybrid_run,
    distributed_context=None,
    timing=None,
    *,
    progress_observer=None,
    prior_detail_dir=None,
):
    """Stage 3 with corpus-generated images substituted for the example pool."""
    from contextlib import nullcontext
    import three_stage_retrieval_pipeline_adaptive_views as api

    if prior_detail_dir is not None:
        args.rerank_prior_detail_dir = str(prior_detail_dir)
    prior_mode = getattr(args, "rerank_prior_mode", PRIOR_MODE_TEXT_ONLY)
    if prior_mode == PRIOR_MODE_TEXT_ONLY:
        return api.run_stage3(
            args,
            hybrid_run,
            distributed_context=distributed_context,
            timing=timing,
            progress_observer=progress_observer,
            prior_detail_dir=prior_detail_dir,
        )
    if prior_mode not in GENERATED_PRIOR_MODES:
        raise ValueError(f"Unsupported generated-image prior mode: {prior_mode!r}")
    if args.ranker_run:
        if timing is not None:
            timing.source = "precomputed"
        if distributed_context is None or distributed_context.is_main:
            print("[generated-image-prior] skipped: Stage 3 uses a precomputed ranker run")
        return api.read_run(Path(args.ranker_run))
    if not args.ranker_model_name_or_path:
        raise ValueError(
            "Stage 3 requires --ranker-model-name-or-path or --ranker-run"
        )
    if args.rerank_type != "pointwise":
        raise ValueError("Generated-image priors require pointwise Stage 3 reranking")

    dataset = api.build_dataset(args)
    native_run = api._native_ranker_run(args, dataset, hybrid_run)

    pool, source_report, source_records = _broadcast_generated_result(
        distributed_context,
        lambda: _generated_image_prior_example_pool(args, dataset),
    )
    if distributed_context is None or distributed_context.is_main:
        generation = source_report.get("generation_config", {})
        print(
            f"[generated-image-prior] dataset={args.dataset_name} "
            f"model={Path(args.rerank_prior_image_model_name_or_path).name} "
            f"kind={getattr(args, _RESOLVED_IMAGE_KIND_ATTR, 'sdxl')} "
            f"count={len(pool)} size={generation.get('width')}x{generation.get('height')} "
            f"dtype={generation.get('dtype')} steps={generation.get('steps')} "
            f"guidance={generation.get('guidance_scale')}",
            flush=True,
        )

    model, processor = api._load_ranker_model(args, distributed_context)
    dataset.processor = processor
    text_map, img_filepath_map, img_path_map = api._ranker_dataset_maps(dataset, args)

    src_dir = Path(__file__).resolve().parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import reranker as reranker_module

    original_path_prefix = reranker_module.path_prefix
    reranker_module.path_prefix = (
        str(Path(args.data_root).expanduser().resolve()).rstrip("/\\") + "/"
    )
    ranker = reranker_module.Reranker(
        model,
        processor,
        args.dataset_name,
        args.query_type,
        text_map,
        img_filepath_map,
        img_path_map,
        getattr(processor, "tokenizer").get_vocab(),
        dataset,
    )
    model_args = SimpleNamespace(model_name_or_path=args.ranker_model_name_or_path)
    data_args = SimpleNamespace(
        reps_loc=args.rerank_reps_loc,
        dataset_split=args.dataset_split,
    )
    training_args = SimpleNamespace(
        fp16=args.ranker_dtype == "float16",
        task_type=args.task_type,
    )
    use_prior_cache = prior_mode == GENERATED_PRIOR_PRECOMPUTED
    args.use_rerank_prior_cache = use_prior_cache
    reranked: Any = {}
    try:
        if args.task_type == "it2t":
            pool, source_report, source_records = _broadcast_generated_result(
                distributed_context,
                lambda: _complete_generated_it2t_questions(
                    args,
                    dataset,
                    pool,
                    source_report,
                    source_records,
                    ranker,
                ),
            )

        shared_mode = shared_prior_mode(prior_mode)
        generated_cache_dir = (
            Path(
                args.rerank_prior_cache_dir or DEFAULT_RERANK_PRIOR_CACHE_DIR
            ).expanduser().resolve()
            / "generated_image"
            / generated_image_directory_name(
                args.rerank_prior_image_model_name_or_path
            )
            / (
                source_report.get("question_generation", {}).get("cache_key")
                or source_report["cache_key"]
            )[:16]
        )
        search_args = SimpleNamespace(
            modify_type=args.modify_type,
            use_rerank_prior_cache=use_prior_cache,
            rerank_prior_cache_dir=generated_cache_dir,
            rerank_prior_mode=shared_mode,
            rerank_prior_average_examples=getattr(
                args, "rerank_prior_average_examples", 0
            ),
            rerank_prior_detail_dir=getattr(args, "rerank_prior_detail_dir", None),
            ranker_llava_image_mode=getattr(args, "ranker_llava_image_mode", None),
        )
        measure = (
            timing.measure("prior_cache_prepare", model=model, core=False)
            if timing is not None
            else nullcontext()
        )
        with measure:
            prior_report = ranker.prepare_caption_prior_cache(
                data_args,
                training_args,
                model_args,
                search_args,
                args.rerank_batch_size,
                args.rerank_template,
                args.rerank_type,
                prior_mode=shared_mode,
                example_pool=pool,
                example_mode=args.rerank_prior_example_mode,
                examples=args.rerank_prior_examples,
                example_max_tokens=args.rerank_prior_example_max_tokens,
                example_seed=args.rerank_prior_seed,
                example_source=source_report,
            )
        prior_report = {
            **prior_report,
            "prior_mode": prior_mode,
            "scoring": (
                "generated_image_pair_mean_token_probability_nll_v1"
                if args.task_type == "it2t"
                else "generated_image_mean_token_probability_nll_v1"
            ),
        }
        args._rerank_prior_report = prior_report
        args._rerank_prior_source_report = source_report
        args._rerank_prior_source_records = source_records
        if timing is not None:
            timing.prior_cache = prior_report

        rerank_args = copy.deepcopy(args)
        rerank_args.rerank_prior_mode = shared_mode
        scope = (
            api._compute_scope(timing if hybrid_run else None, "reranking", model=model)
            if hasattr(api, "_compute_scope")
            else nullcontext()
        )
        with scope:
            observer_kwargs = (
                {"progress_observer": progress_observer}
                if progress_observer is not None
                else {}
            )
            reranked = api._dispatch_stage3_rerank(
                ranker,
                native_run,
                rerank_args,
                data_args,
                training_args,
                model_args,
                distributed_context=distributed_context,
                **observer_kwargs,
            )
    finally:
        reranker_module.path_prefix = original_path_prefix
        del ranker, model, processor, dataset
        gc.collect()
        if _TORCH.cuda.is_available():
            _TORCH.cuda.empty_cache()
    return {
        api._normalise_id(query_id): api._plain_scores(scores)
        for query_id, scores in reranked.items()
    }


def _run_ranker(
    args,
    context,
    result,
    common_stages,
    evaluation,
    *,
    output_dir,
    multiple,
    multi_rankers,
    multi_generators,
):
    """Run one reranker over an already completed retrieval result."""
    from adaptive_views import atomic_json
    import three_stage_retrieval_pipeline_adaptive_views as api
    import adaptive_views as views

    scorer = args.stage2_scorer
    first, second = result["first"], result["second"]
    metadata = copy.deepcopy(result["metadata"])
    elapsed = dict(result["elapsed"])
    ranker = None if args.stop_after_stage2 else args.ranker_model_name_or_path
    mean_first = args.retrieval_order == MEAN_FIRST
    stages = list(common_stages)
    if context.is_main:
        if ranker is not None:
            metadata["ranker"] = views.checkpoint_identity(ranker)

    if args.stop_after_stage2:
        pass
    elif mean_first:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        should_rerank: list[bool | None] = [None]
        if context.is_main:
            should_rerank[0] = bool(any(first.values()))
        if context.is_distributed:
            import torch.distributed as dist

            dist.broadcast_object_list(should_rerank, src=0)
        if should_rerank[0] is True:
            if args.ranker_llava_image_mode == "base":
                from qwen_vl_prompts import is_native_qwen_checkpoint

                if is_native_qwen_checkpoint(args.ranker_model_name_or_path):
                    args.ranker_llava_image_mode = "anyres"
                elif metadata["model"]["family"].startswith("qwen"):
                    # Qwen retrieval has the same artifact identity in both LLaVA modes.
                    metadata["ranker_llava_image_mode"] = "base"
            start = perf_counter()
            stage2_progress = QueryProgressObserver(
                "Stage 2 rerank", context.rank, context.world_size,
            )
            local_second_stage = _collective_local_result(
                context,
                lambda: _run_generated_stage3(
                    args,
                    result["local_first"],
                    context,
                    progress_observer=stage2_progress,
                    prior_detail_dir=output_dir / "image_prior_details",
                ),
            )
            elapsed["stage2"] = _max_stage_seconds(perf_counter() - start, context)
            ranked = api._gather_run(local_second_stage, context)
        else:
            ranked = {}
            elapsed["stage2"] = 0.0
        if context.is_main:
            reranked = {qid: ranked.get(qid, {}) for qid in first}
            if set(ranked) - set(first) or any(
                set(docs) - set(first[qid]) for qid, docs in reranked.items()
            ):
                raise ValueError("Mean-first Stage 2 returned a query or candidate outside Stage 1")
            stages.append(("stage2", args.rerank_template, reranked))
    else:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        should_rerank: list[bool | None] = [None]
        if context.is_main:
            should_rerank[0] = bool(any(second.values()))
        if context.is_distributed:
            import torch.distributed as dist

            dist.broadcast_object_list(should_rerank, src=0)
        if should_rerank[0] is True:
            if args.ranker_llava_image_mode == "base":
                from qwen_vl_prompts import is_native_qwen_checkpoint

                if is_native_qwen_checkpoint(args.ranker_model_name_or_path):
                    args.ranker_llava_image_mode = "anyres"
                elif metadata["model"]["family"].startswith("qwen"):
                    # Qwen retrieval has the same artifact identity in both LLaVA modes.
                    metadata["ranker_llava_image_mode"] = "base"
            start = perf_counter()
            local_third = _collective_local_result(
                context,
                lambda: _run_generated_stage3(
                    args,
                    result["local_second"],
                    context,
                    prior_detail_dir=output_dir / "image_prior_details",
                ),
            )
            elapsed["stage3"] = _max_stage_seconds(perf_counter() - start, context)
            ranked = api._gather_run(local_third, context)
        else:
            ranked = {}
            elapsed["stage3"] = 0.0
        if context.is_main:
            third = {qid: ranked.get(qid, {}) for qid in second}
            if set(ranked) - set(second) or any(
                set(docs) - set(second[qid]) for qid, docs in third.items()
            ):
                raise ValueError("Stage 3 returned a query or candidate outside the Stage 2 run")
            stages.append(("stage3", args.rerank_template, third))

    if hasattr(args, "_rerank_prior_report"):
        prior_report = args._rerank_prior_report
        source_report = getattr(
            args, "_rerank_prior_source_report", None
        )
        source_records = getattr(
            args, "_rerank_prior_source_records", None
        )
        if prior_report is not None and source_report is not None:
            manifest_path = write_prior_source_manifest(
                output_dir,
                prior_report,
                source_report,
                source_records,
            )
            prior_report["source_manifest_file"] = str(manifest_path)
            source_report["manifest_file"] = str(manifest_path)
        metadata["rerank_prior"] = prior_report

    if not context.is_main:
        return None
    if evaluation is None:
        raise RuntimeError("Ranker evaluation metadata is unavailable on the main process")
    reports = []
    for name, variant, run in stages:
        atomic_json(output_dir / f"{name}_run.json", run)
        api.write_trec_run(run, output_dir / f"{name}_run.trec", name)
        reports.extend(api.evaluate_recall(run, evaluation, stage=name, variant=variant))
    atomic_json(output_dir / "pipeline_metadata.json", metadata)
    atomic_json(output_dir / "recall_metrics.json", reports)
    api.write_recall_metrics_csv(
        output_dir / "recall_metrics.csv", reports, evaluation.k_values,
    )
    atomic_json(output_dir / "timing_metrics.json", {"seconds": elapsed})
    prefix = ""
    if multiple:
        components = [scorer]
        if multi_generators:
            components.append(
                Path(str(args.rerank_prior_image_model_name_or_path)).name
            )
        if multi_rankers:
            if ranker is None:
                raise RuntimeError("Multi-ranker output requires a ranker model path")
            components.append(Path(str(ranker)).name)
        prefix = "[" + "/".join(components) + "] "
    for row in reports:
        if row["category"] == "all":
            summary = ", ".join(f"R@{k}={value:.2%}" for k, value in row["recall"].items())
            print(
                f"{prefix}{row['stage']} ({row['variant']}): "
                f"{summary}; {float(elapsed[row['stage']]):.2f}s"
            )
    print(f"{prefix}Results: {output_dir}")
    return {
        "stage2_scorer": scorer,
        "ranker_model_name_or_path": ranker,
        "rerank_prior_image_model_name_or_path": getattr(
            args, "rerank_prior_image_model_name_or_path", None
        ),
        "artifacts": result.get("artifacts", {}),
        "output": str(output_dir),
        "elapsed": elapsed,
        "reports": reports,
        "k_values": list(evaluation.k_values),
    }


def _run_scorer(
    args,
    context,
    *,
    output_parent=None,
    multi_scorers=False,
    multi_rankers=False,
    multi_generators=False,
):
    """Retrieve once for one scorer, then run each ranker over the same candidates."""
    import three_stage_retrieval_pipeline_adaptive_views as api

    scorer = args.stage2_scorer
    result = retrieve(args, context)
    if "first" not in result:
        summaries = [] if not context.is_main else [{
            "stage2_scorer": scorer,
            "ranker_model_name_or_path": None,
            "rerank_prior_image_model_name_or_path": None,
            "artifacts": result["artifacts"],
            "output": None,
            "elapsed": {},
            "reports": [],
            "k_values": [],
        }]
        if multi_scorers or multi_rankers or multi_generators:
            synchronize_multi_scorers(context)
        return summaries

    first, second = result["first"], result["second"]
    mean_first = args.retrieval_order == MEAN_FIRST
    common_stages = []
    if context.is_main:
        if mean_first:
            common_stages.append(("stage1", scorer, first))
        else:
            common_stages.extend((
                ("stage1", args.stage1_method, first),
                ("stage2", scorer, second),
            ))
    evaluation = (
        api._build_recall_evaluation(args, first) if context.is_main else None
    )

    ranker_invocations = (
        [args] if args.stop_after_stage2 else ranker_model_namespaces(args)
    )
    if (
        not args.stop_after_stage2
        and args.rerank_prior_mode in GENERATED_PRIOR_MODES
    ):
        expanded_invocations = []
        for ranker_invocation in ranker_invocations:
            expanded_invocations.extend(
                generated_image_model_namespaces(copy.deepcopy(ranker_invocation))
            )
        ranker_invocations = expanded_invocations
    if not args.stop_after_stage2 and args.rerank_prior_average_sweep:
        expanded = []
        for invocation in ranker_invocations:
            for count in prior_average_sweep_counts(invocation.rerank_prior_examples):
                sweep_args = copy.deepcopy(invocation)
                sweep_args.rerank_prior_average_examples = count
                sweep_args._prior_average_sweep_count = count
                expanded.append(sweep_args)
        ranker_invocations = expanded
    multiple = multi_scorers or multi_rankers or multi_generators
    summaries = []
    for ranker_args in ranker_invocations:
        output_dir = _result_output_dir(
            ranker_args,
            result,
            output_parent,
            multi_scorers=multi_scorers,
            multi_rankers=multi_rankers,
            multi_generators=multi_generators,
        )
        summary = _run_ranker(
            ranker_args,
            context,
            result,
            common_stages,
            evaluation,
            output_dir=output_dir,
            multiple=multiple,
            multi_rankers=multi_rankers,
            multi_generators=multi_generators,
        )
        if summary is not None:
            summaries.append(summary)
        if multiple:
            synchronize_multi_scorers(context)
    return summaries


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "batch":
        return run_batch(argv[1:])
    args = arguments(argv)
    if getattr(args, "recover_stage2", False):
        recover_stage2(args)
        return
    if args.action == "index":
        index_stage1(args.sparse_root, threads=args.threads)
        return
    import three_stage_retrieval_pipeline_adaptive_views as api

    context = api._initialise_distributed(args.local_rank)
    try:
        if context.is_distributed:
            args.ranker_device_map = "none"
        scorers = stage2_scorer_names(args)
        will_rerank = args.action in {"all", "search"} and not args.stop_after_stage2
        rankers = ranker_model_names(args) if will_rerank else ()
        generated_models = (
            generated_image_model_names(args)
            if will_rerank and args.rerank_prior_mode in GENERATED_PRIOR_MODES
            else ()
        )
        multi_scorers = len(scorers) > 1
        multi_rankers = will_rerank and len(rankers) > 1
        multi_generators = len(generated_models) > 1
        multiple = multi_scorers or multi_rankers or multi_generators
        parent_output = (
            multi_scorer_output_path(
                args,
                include_rankers=(multi_rankers or multi_generators),
            )
            if multiple else None
        )
        summaries = []
        for scorer_args in stage2_scorer_namespaces(args):
            summaries.extend(_run_scorer(
                scorer_args,
                context,
                output_parent=parent_output,
                multi_scorers=multi_scorers,
                multi_rankers=multi_rankers,
                multi_generators=multi_generators,
            ))
        if not multiple or not context.is_main:
            return

        assert parent_output is not None
        parent_output.mkdir(parents=True, exist_ok=True)
        reports = []
        k_values = None
        for summary in summaries:
            for row in summary["reports"]:
                result_row = {"stage2_scorer": summary["stage2_scorer"]}
                if multi_generators:
                    result_row["rerank_prior_image_model_name_or_path"] = (
                        summary["rerank_prior_image_model_name_or_path"]
                    )
                if multi_rankers:
                    result_row["ranker_model_name_or_path"] = (
                        summary["ranker_model_name_or_path"]
                    )
                result_row.update(row)
                reports.append(result_row)
            if summary["k_values"]:
                k_values = summary["k_values"]
        if reports:
            if k_values is None:
                raise ValueError("Nested-run recall rows require k-values")
            _write_multiscorer_recall(
                parent_output,
                reports,
                k_values,
                include_ranker=multi_rankers,
                include_generator=multi_generators,
            )

        if multi_rankers or multi_generators:
            elapsed_by_scorer = {}
            for summary in summaries:
                key = "/".join(
                    part for part in (
                        Path(str(summary["rerank_prior_image_model_name_or_path"])).name
                        if multi_generators else None,
                        Path(str(summary["ranker_model_name_or_path"])).name
                        if multi_rankers else None,
                    ) if part is not None
                ) or "default"
                elapsed_by_scorer.setdefault(summary["stage2_scorer"], {})[
                    key
                ] = summary["elapsed"]
        else:
            elapsed_by_scorer = {
                summary["stage2_scorer"]: summary["elapsed"]
                for summary in summaries
            }
        if any(elapsed_by_scorer.values()):
            from adaptive_views import atomic_json

            timing_metadata = {
                "seconds": elapsed_by_scorer,
                "stage2_scorers": list(scorers),
            }
            if multi_rankers:
                timing_metadata["ranker_model_name_or_paths"] = list(rankers)
            if multi_generators:
                timing_metadata["rerank_prior_image_model_name_or_paths"] = list(
                    generated_models
                )
            atomic_json(
                parent_output / "timing_metrics.json",
                timing_metadata,
            )

        methods = []
        for summary in summaries:
            output = summary["output"]
            method = {
                "stage2_scorer": summary["stage2_scorer"],
                "run_directory": (
                    None if output is None else
                    str(Path(output).relative_to(parent_output))
                ),
                "artifacts": summary["artifacts"],
            }
            if multi_rankers:
                method["ranker_model_name_or_path"] = (
                    summary["ranker_model_name_or_path"]
                )
            if multi_generators:
                method["rerank_prior_image_model_name_or_path"] = (
                    summary["rerank_prior_image_model_name_or_path"]
                )
            methods.append(method)
        files = ["pipeline_metadata.json"]
        if reports:
            files.extend(["recall_metrics.json", "recall_metrics.csv"])
        if any(elapsed_by_scorer.values()):
            files.append("timing_metrics.json")
        from adaptive_views import atomic_json

        atomic_json(
            parent_output / "pipeline_metadata.json",
            {
                **multi_scorer_configuration(
                    args,
                    include_rankers=(multi_rankers or multi_generators),
                ),
                "status": "completed",
                "methods": methods,
                "files": files,
            },
        )
        print(f"Nested multiview results: {parent_output}")
    finally:
        api._shutdown_distributed(context, synchronize=False)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        traceback.print_exc(file=sys.stderr)
        print(f"Multiview pipeline failed: {error}", file=sys.stderr)
        sys.exit(1)
