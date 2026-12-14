"""Export top sparse-weight tokens for ordinary EOL and adaptive views."""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


SCHEMA_VERSION = 1
DEFAULT_SAMPLE_COUNT = 200
MIN_SAMPLE_COUNT = 100
MAX_SAMPLE_COUNT = 200
VIEW_MODES = ("all", "selected")
TASK_TYPES = ("ir", "tbpr", "t2it", "it2t")


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "unknown"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sample_records(
    records: Iterable[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
    stream: str,
) -> list[dict[str, Any]]:
    """Sample records without replacement using a deterministic ID hash."""
    materialized = [dict(record) for record in records]
    if not MIN_SAMPLE_COUNT <= count <= MAX_SAMPLE_COUNT:
        raise ValueError(
            f"Sample count must be between {MIN_SAMPLE_COUNT} and {MAX_SAMPLE_COUNT}"
        )
    if len(materialized) < count:
        raise ValueError(
            f"Stream {stream!r} contains {len(materialized)} records; "
            f"{count} are required"
        )
    ranked = sorted(
        materialized,
        key=lambda record: (
            hashlib.sha256(
                f"{seed}\0{stream}\0{record['id']}".encode("utf-8")
            ).digest(),
            str(record["id"]),
        ),
    )
    return ranked[:count]


def record_modality(record: Mapping[str, Any]) -> str:
    has_image = record.get("image") is not None
    text = record.get("text")
    has_text = isinstance(text, str) and bool(text.strip())
    if has_image and has_text:
        return "image_text"
    if has_image:
        return "image"
    if has_text:
        return "text"
    raise ValueError(f"Record {record.get('id')!r} contains neither image nor text")


def sparse_top_tokens(
    logits: torch.Tensor,
    tokenizer: Any,
    k: int,
) -> list[dict[str, Any]]:
    """Rank vocabulary entries by the PromptReps sparse weight transform."""
    if type(k) is not int or k < 1:
        raise ValueError("Top-k must be a positive integer")
    values = logits.detach().to(device="cpu", dtype=torch.float32)
    if values.ndim != 1:
        raise ValueError(f"Expected one vocabulary vector, got shape {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise ValueError("Logits contain non-finite values")

    sparse = torch.log1p(torch.relu(values))
    take = min(k, int(sparse.numel()))
    if take == 0:
        raise ValueError("Tokenizer vocabulary is empty")
    top_values, _ = torch.topk(sparse, take)
    threshold = top_values[-1]
    candidate_ids = torch.nonzero(sparse >= threshold, as_tuple=False).flatten().tolist()
    ranked_ids = sorted(
        (int(index) for index in candidate_ids),
        key=lambda index: (-float(sparse[index]), index),
    )[:take]

    result = []
    for rank, token_id in enumerate(ranked_ids, 1):
        raw_logit = float(values[token_id])
        weight = float(sparse[token_id])
        token = tokenizer.convert_ids_to_tokens(token_id)
        if isinstance(token, list):
            token = token[0] if token else None
        if token is None:
            token = tokenizer.decode(
                [token_id], skip_special_tokens=False,
            )
        result.append(dict(
            rank=rank,
            token_id=token_id,
            token=str(token),
            raw_logit=raw_logit,
            sparse_weight=weight,
            quantized_weight=int(np.rint(weight * 100)),
        ))
    return result


def _normalise_records(
    records: Iterable[Mapping[str, Any]],
    api: Any,
) -> list[dict[str, Any]]:
    result = []
    for source in records:
        record = dict(source)
        record["id"] = api._normalise_id(record.get("id"))
        record["text"] = api._plain_text(record.get("text", ""))
        if not record["id"]:
            raise ValueError("Dataset contains an empty record ID")
        record_modality(record)
        result.append(record)
    identifiers = [record["id"] for record in result]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Dataset stream contains duplicate IDs")
    return result


def load_streams(args: argparse.Namespace, task_type: str) -> dict[str, list[dict[str, Any]]]:
    """Return the model-independent data streams required for a task type."""
    import three_stage_retrieval_pipeline_adaptive_views as api
    from qwen_vl_pipeline import dataset_records

    dataset_values = dict(vars(args))
    dataset_values["query_type"] = "image" if task_type == "it2t" else "text"
    dataset_args = SimpleNamespace(**dataset_values)
    dataset = api.build_dataset(dataset_args)
    if task_type in {"ir", "tbpr"}:
        return {
            "image": _normalise_records(
                dataset_records(dataset, task_type, "image"), api,
            ),
            "text": _normalise_records(
                dataset_records(dataset, task_type, "text"), api,
            ),
        }
    if task_type in {"t2it", "it2t"}:
        return {
            "query": _normalise_records(
                dataset_records(dataset, task_type, "query"), api,
            ),
            "corpus": _normalise_records(
                dataset_records(dataset, task_type, "corpus"), api,
            ),
        }
    raise ValueError(f"Unsupported task type: {task_type}")


@torch.inference_mode()
def ordinary_eol_logits(
    model: Any,
    processor: Any,
    family: str,
    records: list[dict[str, Any]],
    *,
    task_type: str,
    tbpr_type: str,
) -> torch.Tensor:
    """Run the ordinary whole-input prompt and return last-valid-token logits."""
    import three_stage_retrieval_pipeline_multiview as multiview
    from dense_encoding import last_token_pool
    from qwen_vl_encoding import _forward_inputs, read_image

    prompts = [
        multiview.whole_prompt(
            family, task_type, record,
            processor=processor, tbpr_type=tbpr_type,
        )
        for record in records
    ]
    images = [
        read_image(record["image"])
        for record in records if record.get("image") is not None
    ]
    kwargs = {"images": images} if images else {}
    inputs = processor(
        text=prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=family == "llava_mistral",
        **kwargs,
    )
    device = model.get_input_embeddings().weight.device
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in dict(inputs).items()
    }
    if family.startswith("qwen"):
        inputs = _forward_inputs(model, inputs)
    output = model(
        **inputs,
        use_cache=False,
        output_hidden_states=False,
        return_dict=True,
    )
    logits = last_token_pool(output.logits, inputs["attention_mask"])
    logits = logits.detach().to(device="cpu", dtype=torch.float32)
    if logits.shape[0] != len(records):
        raise ValueError(
            f"Ordinary EOL produced {logits.shape[0]} rows for {len(records)} records"
        )
    return logits


def encode_top_token_records(
    *,
    records: list[dict[str, Any]],
    stream: str,
    ordinary_logits: torch.Tensor,
    packed_logits: list[torch.Tensor],
    selection: Mapping[str, Any],
    tokenizer: Any,
    k1: int,
    k2: int,
) -> list[dict[str, Any]]:
    """Transform already-computed logits into serializable per-record output."""
    selected = list(selection["selected"])
    if len(packed_logits) != len(records):
        raise ValueError("Packed view logits do not match the batched records")
    result = []
    for index, record in enumerate(records):
        rows = packed_logits[index]
        if rows.ndim != 2 or rows.shape[0] != len(selected) + 1:
            raise ValueError(
                f"Expected packed rows for whole plus {len(selected)} views, "
                f"got shape {tuple(rows.shape)}"
            )
        views = []
        for view, row in zip(selected, rows[1:], strict=True):
            views.append(dict(
                label=view["label"],
                aspect=view["aspect"],
                top_tokens=sparse_top_tokens(row, tokenizer, k1),
            ))
        result.append(dict(
            id=record["id"],
            stream=stream,
            modality=record_modality(record),
            ordinary_eol=dict(
                top_tokens=sparse_top_tokens(ordinary_logits[index], tokenizer, k2),
            ),
            view_tokens=views,
        ))
    return result


def _sample_metadata(streams: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        stream: {
            "ids": [record["id"] for record in records],
            "count": len(records),
        }
        for stream, records in streams.items()
    }


def output_path(
    output_root: Path,
    *,
    model_path: Path,
    dataset: str,
    split: str,
    view_mode: str,
    selection: Mapping[str, Any],
    k1: int,
    k2: int,
    sample_count: int,
    seed: int,
) -> Path:
    resolved_model = model_path.expanduser().resolve()
    model_slug = _slug(resolved_model.name)
    model_hash = _sha256_text(str(resolved_model))[:8]
    view_hash = str(selection["views_fingerprint"])[:16]
    return (
        output_root.expanduser().resolve()
        / f"{model_slug}-{model_hash}"
        / _slug(dataset)
        / _slug(split)
        / f"views-{view_mode}-{view_hash}"
        / f"top_tokens-k1_{k1}-k2_{k2}-n{sample_count}-seed{seed}.json"
    )


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _selection_arguments(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        view_selection_mode="probability_mass",
        view_probability_mass_threshold=args.view_probability_mass_threshold,
        view_probability_mass_include_crossing=args.view_probability_mass_include_crossing,
        view_selection_pmi=args.view_selection_pmi,
        view_pmi_prior_prompt_mode=args.view_pmi_prior_prompt_mode,
        use_hierarchical_views=args.use_hierarchical_views,
        view_example_max_tokens=args.view_example_max_tokens,
        view_selection_rounds=args.view_selection_rounds,
        view_selection_seed=args.view_selection_seed,
        view_example_mode=args.view_example_mode,
        view_texts_per_round=args.view_texts_per_round,
        view_images_per_round=args.view_images_per_round,
        view_selection_sampling_policy=args.view_selection_sampling_policy,
        data_root=args.data_root,
        retrieval_model_name_or_path=args.model_name_or_path,
        task_type=args.task_type,
        query_type=args.query_type,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        view_selection_split=args.dataset_split,
        selection_cache_root=args.selection_cache_root,
    )


def resolve_selection(
    args: argparse.Namespace,
    *,
    model: Any,
    processor: Any,
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    import adaptive_views as views
    import three_stage_retrieval_pipeline_multiview as multiview

    if args.view_mode == "all":
        if not args.use_hierarchical_views:
            raise ValueError("All-view mode requires hierarchical A-J views")
        return multiview.all_hierarchical_views_selection()
    if args.selection_file is not None:
        return views.load_selection(
            args.selection_file.expanduser(),
            identity=identity,
            dataset=args.dataset_name,
        )
    return multiview.select_views(
        _selection_arguments(args), model, processor, identity, prepare=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export ordinary-EOL and adaptive-view top sparse-weight tokens.",
    )
    parser.add_argument("--dataset-name", required=True, choices=tuple(
        ("flickr", "coco", "CUHK-PEDES", "ICFG-PEDES", "RSTPReid", "webqa", "remuq", "llava")
    ))
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--model-name-or-path", "--retrieval-model-name-or-path",
        dest="model_name_or_path", type=Path, required=True,
    )
    parser.add_argument("--output-root", type=Path, default=Path("multiview_top_tokens"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--llava-image-mode", choices=("anyres", "base"), default="anyres")
    parser.add_argument(
        "--view-position-mode", choices=("default", "restart_per_view"),
        default="restart_per_view",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--k1", type=int, default=30)
    parser.add_argument("--k2", type=int, default=30)
    parser.add_argument("--tbpr-type", choices=("type", "origin_type"), default="type")
    parser.add_argument("--view-mode", choices=VIEW_MODES, default="all")
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument(
        "--view-selection-sampling-policy",
        choices=("legacy", "corpus_multiround", "corpus_single_fixed", "corpus_single_auto"),
        default="corpus_multiround",
    )
    parser.add_argument("--view-selection-pmi", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--view-pmi-prior-prompt-mode", choices=("false", "instruction_only"), default="false",
    )
    parser.add_argument("--view-probability-mass-threshold", type=float, default=0.95)
    parser.add_argument(
        "--view-probability-mass-include-crossing",
        action=argparse.BooleanOptionalAction, default=False,
    )
    parser.add_argument("--use-hierarchical-views", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--view-selection-rounds", type=int, default=20)
    parser.add_argument("--view-selection-seed", type=int, default=42)
    parser.add_argument("--view-example-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--view-texts-per-round", type=int, default=8)
    parser.add_argument("--view-images-per-round", type=int, default=2)
    parser.add_argument("--view-example-max-tokens", type=int, default=16384)
    parser.add_argument("--selection-cache-root", type=Path, default=Path("top_token_selection_cache"))
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not MIN_SAMPLE_COUNT <= args.sample_count <= MAX_SAMPLE_COUNT:
        parser.error(
            f"--sample-count must be between {MIN_SAMPLE_COUNT} and {MAX_SAMPLE_COUNT}"
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.k1 < 1 or args.k2 < 1:
        parser.error("--k1 and --k2 must be positive")
    if args.view_mode == "selected" and not args.use_hierarchical_views and args.selection_file is None:
        parser.error("selected mode currently uses the hierarchical view pool")
    args.retrieval_model_name_or_path = args.model_name_or_path
    return args


def run(args: argparse.Namespace) -> Path:
    import adaptive_views as views
    import three_stage_retrieval_pipeline_multiview as multiview
    from adaptive_view_encoding import AdaptiveEncoder

    args.task_type = multiview.TASKS[args.dataset_name]
    args.query_type = (
        "image" if args.task_type in {"ir", "it2t"}
        else "text"
    )
    args.retrieval_model_name_or_path = args.model_name_or_path
    if args.dtype is None:
        args.dtype = "float32" if str(args.device).startswith("cpu") else "float16"

    model, processor, family = multiview.load_encoder(args)
    identity = views.model_identity(
        str(args.model_name_or_path), model.config, processor, dtype=args.dtype,
    )
    selection = resolve_selection(
        args, model=model, processor=processor, identity=identity,
    )

    from adaptive_view_encoding import TBPR_PROMPT_5

    view_prompt_type = (
        TBPR_PROMPT_5
        if args.task_type == "tbpr" and args.tbpr_type == "type"
        else None
    )
    aspect_model_args = SimpleNamespace(
        model_name_or_path=str(args.model_name_or_path),
        eol_type="disassembleeol_separate",
        calculate_type="concat",
    )
    if args.view_position_mode != "default" and family in multiview.TARGET_LLAVA_FAMILIES:
        aspect_model_args.view_position_mode = args.view_position_mode
    aspect = AdaptiveEncoder(
        model,
        processor,
        aspect_model_args,
        SimpleNamespace(
            dataset_name=args.dataset_name,
            sparse_manual=False,
            reps_loc="after_pad",
            tbpr_type=args.tbpr_type,
            view_prompt_type=view_prompt_type,
        ),
        args.task_type,
        selection,
    )

    all_streams = load_streams(args, args.task_type)
    streams = {
        name: sample_records(
            records,
            count=args.sample_count,
            seed=args.sample_seed,
            stream=name,
        )
        for name, records in all_streams.items()
    }
    output_records = []
    tokenizer = processor.tokenizer
    for stream, records in streams.items():
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            with torch.inference_mode():
                whole_logits = ordinary_eol_logits(
                    model,
                    processor,
                    family,
                    batch,
                    task_type=args.task_type,
                    tbpr_type=args.tbpr_type,
                )
                packed_logits, _ = aspect._forward_packed(batch)
            output_records.extend(encode_top_token_records(
                records=batch,
                stream=stream,
                ordinary_logits=whole_logits,
                packed_logits=packed_logits,
                selection=selection,
                tokenizer=tokenizer,
                k1=args.k1,
                k2=args.k2,
            ))

    payload = dict(
        schema_version=SCHEMA_VERSION,
        model=dict(
            name=args.model_name_or_path.name,
            path=str(args.model_name_or_path.expanduser().resolve()),
            family=family,
        ),
        dataset=dict(
            name=args.dataset_name,
            split=args.dataset_split,
            task_type=args.task_type,
            query_type=args.query_type,
        ),
        view_mode=args.view_mode,
        selected_views=selection["selected"],
        views_fingerprint=selection["views_fingerprint"],
        sparse_weight="log1p_relu",
        k1=args.k1,
        k2=args.k2,
        sampling=dict(
            seed=args.sample_seed,
            requested_per_stream=args.sample_count,
            streams=_sample_metadata(streams),
        ),
        records=output_records,
    )
    path = output_path(
        args.output_root,
        model_path=args.model_name_or_path,
        dataset=args.dataset_name,
        split=args.dataset_split,
        view_mode=args.view_mode,
        selection=selection,
        k1=args.k1,
        k2=args.k2,
        sample_count=args.sample_count,
        seed=args.sample_seed,
    )
    write_json_atomic(path, payload)
    print(
        f"Exported {len(output_records)} records, "
        f"{len(selection['selected'])} views to {path}",
        flush=True,
    )
    return path


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
