"""PromptEOL recall, adaptive dense aspect matching and pointwise reranking."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from tempfile import mkdtemp, TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable, cast, TypeVar

import numpy as np
from view_position_mode import (
    DEFAULT_VIEW_POSITION_MODE,
    TARGET_LLAVA_FAMILIES,
    normalize_view_position_mode,
)


TASKS = {
    "flickr": "ir", "coco": "ir",
    "CUHK-PEDES": "tbpr", "ICFG-PEDES": "tbpr", "RSTPReid": "tbpr",
    "webqa": "t2it", "remuq": "it2t", "llava": "it2t",
}
QUERY_TYPES = {"ir": ("image", "text"), "tbpr": ("text",), "t2it": ("text",), "it2t": ("image",)}
DEFAULT_TBPR_TYPE = "type"
TEXT_ENCODING_VERSION = 1
IMAGE_ENCODING_VERSION = 2
MEAN_WITH_WHOLE = "mean_views_with_whole"
MEAN_SCORERS = ("mean_views", MEAN_WITH_WHOLE)
VIEW_SCORERS_WITH_WHOLE = {"aligned_with_whole": "aligned", "maxsim_with_whole": "maxsim"}
WHOLE_SCORERS = (MEAN_WITH_WHOLE, *VIEW_SCORERS_WITH_WHOLE)
RETRIEVAL_ACTIONS = ("encode", "prepare", "search", "all")
VIEW_SELECTION_MODES = ("probability_mass", "all")
ALL_VIEWS_STRATEGY = "all_hierarchical_views"
ResultT = TypeVar("ResultT")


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

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="To build the sparse index separately, use index --sparse-root DIR [--threads N].",
    )
    parser.add_argument("action", nargs="?", choices=RETRIEVAL_ACTIONS, default="all",
                        help="encode writes candidate representations, prepare also builds the sparse index, "
                             "search reuses both, and all prepares before searching.")
    parser.add_argument("--dataset-name", choices=TASKS, required=True)
    parser.add_argument("--query-type", choices=("image", "text"),
                        help="Flickr/COCO default to image queries. Other datasets select their task's direction.")
    parser.add_argument("--tbpr-type", choices=("type", "origin_type"), default=DEFAULT_TBPR_TYPE,
                        help="Use person-focused whole and view prompts for TBPR (default: type).")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--retrieval-model-name-or-path", type=Path, required=True)
    parser.add_argument("--ranker-model-name-or-path", type=Path)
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
    parser.add_argument("--stage1-method", choices=("dense", "sparse"), default="dense")
    parser.add_argument("--stage1-depth", default=200, type=int)
    parser.add_argument("--sparse-length", default=30, type=int)
    parser.add_argument("--sparse-threads", default=16, type=int)
    parser.add_argument("--stage2-scorer", choices=("aligned", "maxsim", *VIEW_SCORERS_WITH_WHOLE, *MEAN_SCORERS),
                        default="aligned", help="With-whole modes include Stage 1 whole vectors. "
                        "Mean modes average raw vectors before L2 normalization.")
    parser.add_argument("--stage2-depth", default=20, type=int)
    parser.add_argument("--view-probability-mass-threshold", default=0.95, type=float)
    parser.add_argument("--view-selection-mode", choices=VIEW_SELECTION_MODES, default="probability_mass",
                        help="probability_mass selects a cumulative-probability prefix; "
                             "all encodes all ten hierarchical A-J views")
    parser.add_argument("--view-selection-pmi", action=argparse.BooleanOptionalAction, default=False,
                        help="Correct view probabilities with the no-example prior before cumulative selection.")
    parser.add_argument("--view-pmi-prior-prompt-mode", choices=("false", "instruction_only"), default="false",
                        help="Use 'instruction_only' to omit the candidate list from the PMI prior prompt.")
    parser.add_argument("--use-hierarchical-views", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--view-selection-split", help="Defaults to the retrieval split.")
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
    args = parser.parse_args(argv)
    will_rerank = args.action in ("all", "search") and not args.stop_after_stage2
    if not 0 < args.stage2_depth <= args.stage1_depth:
        parser.error("Require 0 < --stage2-depth <= --stage1-depth.")
    if will_rerank and not 0 < args.rerank_num <= args.stage2_depth:
        parser.error("Require 0 < --rerank-num <= --stage2-depth.")
    if not 0 <= args.view_probability_mass_threshold <= 1:
        parser.error("--view-probability-mass-threshold must be in [0, 1].")
    if args.view_selection_mode == "all" and not args.use_hierarchical_views:
        parser.error("--view-selection-mode all requires --use-hierarchical-views.")
    if args.view_pmi_prior_prompt_mode == "instruction_only" and not args.view_selection_pmi:
        parser.error("--view-pmi-prior-prompt-mode instruction_only requires --view-selection-pmi.")
    if args.view_example_max_tokens < 0 or min(
        args.sparse_length, args.sparse_threads, args.retrieval_batch_size,
    ) < 1:
        parser.error("Batch sizes, sparse length and threads must be positive; token budget must be nonnegative.")
    if will_rerank and args.rerank_batch_size < 1:
        parser.error("--rerank-batch-size must be positive.")

    for name in ("data_root", "retrieval_model_name_or_path", "artifact_root", "selection_cache_root", "output_root"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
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

        ranker_path = args.ranker_model_name_or_path or args.retrieval_model_name_or_path
        args.ranker_model_name_or_path = str(ranker_path.expanduser().resolve())
        args.ranker_dtype = args.dtype
        args.ranker_device_map = "none" if args.device == "cpu" else args.device
        args.ranker_llava_image_mode = args.llava_image_mode
        args.ranker_run = None
        args.rerank_reps_loc = "after_pad"
        args.rerank_type = "pointwise"
        args.use_rerank_prior_cache = False
    return args


def corpus_modality(task_type, query_type):
    if task_type == "t2it":
        return "image_text"
    return "text" if query_type == "image" else "image"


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

    project = Path.cwd()
    root = resolved_path(env.get("CHECKPOINT_ROOT") or "/root/gpufree-share/checkpoints", project, "CHECKPOINT_ROOT")
    jobs = []
    for family in families:
        suffix = family.upper()
        model = resolved_path(
            env.get("MODEL_PATH") or env.get(f"MODEL_PATH_{suffix}") or str(root / CHECKPOINTS[family]),
            project, f"MODEL_PATH_{suffix}",
        )
        ranker = env.get("RANKER_MODEL_PATH") or env.get(f"RANKER_MODEL_PATH_{suffix}")
        ranker_args = ["--ranker-model-name-or-path", ranker] if ranker else []
        for dataset in datasets:
            task = TASKS[dataset]
            query_types = ir_directions if task == "ir" else QUERY_TYPES[task]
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
    """Build one sequential batch worker using all requested GPUs."""
    try:
        gpus = int(env.get("GPUS", "1"))
        nodes = int(env.get("NUM_NODES", "1"))
        master_port = int(env.get("MASTER_PORT", "29501"))
    except (TypeError, ValueError) as exc:
        raise ValueError("GPUS, NUM_NODES and MASTER_PORT must be integers") from exc
    if gpus < 1 or nodes < 1 or not 1 <= master_port <= 65535:
        raise ValueError("Require positive GPUS/NUM_NODES and a valid MASTER_PORT")
    script = str(Path(__file__).resolve())
    if gpus == 1:
        return [sys.executable, "-B", script, *job_argv]
    deepspeed = str(env.get("DEEPSPEED_BIN", "deepspeed"))
    if shutil.which(deepspeed) is None and not Path(deepspeed).is_file():
        raise ValueError(f"DeepSpeed executable not found: {deepspeed}")
    return [
        deepspeed,
        f"--num_gpus={gpus}",
        f"--num_nodes={nodes}",
        f"--master_port={master_port}",
        script,
        *job_argv,
    ]


def run_batch(argv, env=None):
    env = os.environ if env is None else env
    jobs = batch_jobs(argv, env)
    try:
        gpus = int(env.get("GPUS", "1"))
        nodes = int(env.get("NUM_NODES", "1"))
    except (TypeError, ValueError) as exc:
        raise ValueError("GPUS and NUM_NODES must be integers") from exc
    if gpus < 1 or nodes < 1:
        raise ValueError("GPUS and NUM_NODES must be positive")

    print(
        f"Multiview batch: jobs={len(jobs)} gpus_per_job={gpus} "
        f"nodes={nodes}; jobs run sequentially",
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
            f"Multiview batch start [{number}/{len(jobs)}] {label} gpus={gpus}",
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
        vectors = np.lib.format.open_memmap(
            path / "whole_raw.npy", mode="w+", dtype=np.float32,
            shape=(len(records), dimension),
        )
        try:
            for rank in range(world):
                start = len(records) * rank // world
                end = len(records) * (rank + 1) // world
                shard_name = f"whole_raw_rank{rank:04d}.npy"
                shard = np.load(path / shard_name, mmap_mode="r", allow_pickle=False)
                if shard.shape != (end - start, dimension):
                    raise ValueError(f"Invalid Stage 1 raw shard shape for rank {rank}: {shard.shape}")
                vectors[start:end] = shard
                del shard
            vectors.flush()
        finally:
            del vectors
        for rank in range(world):
            (path / f"whole_raw_rank{rank:04d}.npy").unlink(missing_ok=True)
        write_ids(path, records)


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


def encode_stage2_batch(encoder, batch, dimension, *, pooled):
    shape = (len(batch), len(encoder.selected), dimension)
    if pooled:
        vectors = encoder.encode_dense_views(batch, normalize=False)
        if vectors.shape != shape:
            raise ValueError(f"Expected raw view embeddings of shape {shape}, got {tuple(vectors.shape)}")
        sums = vectors.float().sum(dim=1).cpu().numpy()
        return checked_finite(sums, (len(batch), dimension))
    return checked_vectors(encoder.encode_dense_views(batch).cpu().numpy(), shape)


def build_stage2(path, encoder, records, dimension, batch_size, *, pooled=False, rank=0, world=1):
    from tqdm import tqdm

    if pooled:
        base_filename, dtype, shape = "view_sums", np.float32, (len(records), dimension)
    else:
        base_filename, dtype, shape = "views", np.float16, (len(records), len(encoder.selected), dimension)
    filename = f"{base_filename}_rank{rank:04d}.npy" if world > 1 else f"{base_filename}.npy"
    vectors = np.lib.format.open_memmap(path / filename, mode="w+", dtype=dtype, shape=shape)
    offset = 0
    parts = batches(records, batch_size)
    try:
        for batch in tqdm(parts, total=(len(records) + batch_size - 1) // batch_size, desc="Encode Stage 2 corpus"):
            vectors[offset:offset + len(batch)] = encode_stage2_batch(encoder, batch, dimension, pooled=pooled)
            offset += len(batch)
        vectors.flush()
    finally:
        del vectors


def finalize_stage2(path, records, dimension, pooled, view_count, world):
    if world == 1:
        write_ids(path, records)
        return
    base_filename = "view_sums" if pooled else "views"
    dtype = np.float32 if pooled else np.float16
    row_shape = (dimension,) if pooled else (view_count, dimension)
    vectors = np.lib.format.open_memmap(
        path / f"{base_filename}.npy", mode="w+", dtype=dtype,
        shape=(len(records), *row_shape),
    )
    try:
        for rank in range(world):
            start = len(records) * rank // world
            end = len(records) * (rank + 1) // world
            shard_path = path / f"{base_filename}_rank{rank:04d}.npy"
            shard = np.load(shard_path, mmap_mode="r", allow_pickle=False)
            if shard.shape != (end - start, *row_shape):
                raise ValueError(f"Invalid Stage 2 shard shape for rank {rank}: {shard.shape}")
            vectors[start:end] = shard
            del shard
        vectors.flush()
    finally:
        del vectors
    for rank in range(world):
        (path / f"{base_filename}_rank{rank:04d}.npy").unlink(missing_ok=True)
    write_ids(path, records)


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
    from adaptive_view_encoding import source_pools
    from adaptive_view_probability_mass import ProbabilityMassStrategy
    import three_stage_retrieval_pipeline_adaptive_views as api

    options = views.AdaptiveViewArguments(
        view_probability_mass=True, view_probability_mass_threshold=args.view_probability_mass_threshold,
        view_selection_pmi=args.view_selection_pmi, view_pmi_prior_prompt_mode=args.view_pmi_prior_prompt_mode,
        view_selection_hierarchical=args.use_hierarchical_views, view_example_max_tokens=args.view_example_max_tokens,
        adaptive_data_root=str(args.data_root),
    )
    strategy = ProbabilityMassStrategy(
        options, SimpleNamespace(model_name_or_path=str(args.retrieval_model_name_or_path)),
        SimpleNamespace(sparse_output_dir=args.selection_cache_root), args.task_type,
    )
    split = args.view_selection_split or args.dataset_split
    mode = views.resolve_modality(options.view_selection_modality)
    sampling = views.selection_sampling(options, mode, model_config=model.config)
    key = views.selection_cache_key(
        identity, args.dataset_name, split, mode, sampling, args.data_root,
        pmi=options.view_selection_pmi, prior_prompt_mode=options.view_pmi_prior_prompt_mode,
        strategy=strategy.configuration, pool_mode=views.options_pool_mode(options),
    )
    path = views.selection_cache_path(args.selection_cache_root, args.retrieval_model_name_or_path, args.dataset_name, key)
    if path.is_file():
        selection = views.load_selection(
            path, identity=identity, dataset=args.dataset_name, selection_modality=mode,
            view_selection_pmi=options.view_selection_pmi,
            view_pmi_prior_prompt_mode=options.view_pmi_prior_prompt_mode,
            view_selection_hierarchical=args.use_hierarchical_views, view_probability_mass=True,
            view_probability_mass_threshold=args.view_probability_mass_threshold,
        )
        views.require_equal(selection["sampling"], sampling, "View selection sampling")
        strategy.report(selection, reused=True)
        return selection
    if not prepare:
        raise FileNotFoundError(
            f"Missing cumulative view selection {path}. Run encode, prepare or all with the same view-selection settings."
        )
    texts, images = source_pools(SimpleNamespace(**{**vars(args), "dataset_split": split}), api, mode)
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


def _max_stage_seconds(seconds, context):
    if not context.is_distributed:
        return seconds
    import torch.distributed as dist

    values = cast(list[float | None], [None for _ in range(context.world_size)])
    dist.all_gather_object(values, float(seconds))
    return max(value for value in values if value is not None)


def recall_stage1(args, path, encoder, queries, corpus_ids, dimension, *, keep_raw=False):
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
        for batch in batches(queries, args.retrieval_batch_size):
            topics.update((row["id"], api._vector_to_topic(vector))
                          for row, vector in zip(batch, encode(batch), strict=True))
        run = api.retrieve_sparse_topics_from_lucene(
            index, topics, ids, args.stage1_depth, args.sparse_threads,
        )
        return run, raw_queries
    from dense_search import load_dense_index, search_batch

    index, lookup, resources = load_dense_index(path, dimension)
    if lookup != corpus_ids:
        raise ValueError("Stage 1 dense candidate IDs do not match the current corpus")
    run = {}
    for batch in batches(queries, args.retrieval_batch_size):
        values = encode(batch)
        run.update(search_batch(index, values, lookup, [row["id"] for row in batch], args.stage1_depth))
    return run, raw_queries


def score_views(query, candidates, scorer):
    """Score one V×D query against a batch of N×V×D candidates."""
    if scorer == "aligned":
        return np.einsum("vd,nvd->nv", query, candidates).mean(axis=1)
    if scorer == "maxsim":
        return np.einsum("vd,nwd->nvw", query, candidates).max(axis=2).mean(axis=1)
    raise ValueError(f"Unknown Stage 2 scorer: {scorer}")


def load_corpus_vectors(path, filename, corpus_ids, shape, dtype):
    ids = json.loads((path / "ids.json").read_text(encoding="utf-8"))
    if ids != corpus_ids:
        raise ValueError(f"Candidate IDs for {path / filename} do not match the current corpus")
    vectors = np.load(path / filename, mmap_mode="r", allow_pickle=False)
    if vectors.shape != shape or vectors.dtype != dtype:
        raise ValueError(f"Expected {path / filename} to have dtype {np.dtype(dtype)} and shape {shape}")
    return vectors


def normalized_rows(vectors, ids, label):
    norms = np.linalg.norm(vectors, axis=-1)
    invalid = np.flatnonzero(~np.isfinite(norms) | (norms == 0))
    if invalid.size:
        raise ValueError(f"Cannot normalize {label} {ids[invalid[0]]!r}: zero or non-finite norm")
    return vectors / norms[:, None]


def normalized_means(sums, count, ids, kind):
    return normalized_rows(sums / np.float32(count), ids, f"the mean for {kind}")


def rank_stage2(args, stage1, path, encoder, queries, corpus_ids, dimension, *,
                whole_path=None, whole_queries=None):
    from three_stage_retrieval_pipeline_adaptive_views import _top_ids

    view_count = len(encoder.selected)
    scorer = args.stage2_scorer
    pooled = scorer in MEAN_SCORERS
    view_scorer = VIEW_SCORERS_WITH_WHOLE.get(scorer, scorer)
    whole_shape = (len(corpus_ids), dimension)
    shape = whole_shape if pooled else (len(corpus_ids), view_count, dimension)
    filename, dtype = ("view_sums.npy", np.float32) if pooled else ("views.npy", np.float16)
    candidates = load_corpus_vectors(path, filename, corpus_ids, shape, dtype)
    offsets = {doc: index for index, doc in enumerate(corpus_ids)}
    whole_candidates = None
    if scorer in WHOLE_SCORERS:
        if whole_path is None or whole_queries is None:
            raise ValueError(f"{scorer} requires raw Stage 1 corpus and query vectors")
        whole_candidates = load_corpus_vectors(whole_path, "whole_raw.npy", corpus_ids, whole_shape, np.float32)

    rankings = {query["id"]: {} for query in queries}
    nonempty = [query for query in queries if stage1[query["id"]]]
    for batch in batches(nonempty, args.retrieval_batch_size):
        vectors = encode_stage2_batch(encoder, batch, dimension, pooled=pooled)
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


def retrieve(args, distributed_context=None) -> dict[str, Any] | None:
    import adaptive_views as views
    from adaptive_view_encoding import AdaptiveEncoder, TBPR_PROMPT_5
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
    view_prompt_type = TBPR_PROMPT_5 if args.task_type == "tbpr" and args.tbpr_type == "type" else None
    view_position_mode = normalize_view_position_mode(
        getattr(args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    keep_raw = args.stage2_scorer in WHOLE_SCORERS
    pooled = args.stage2_scorer in MEAN_SCORERS
    world_size = context.world_size
    local_records, _, _ = record_shard(records, context.rank, world_size)
    whole_config = dict(
        config,
        method=args.stage1_method,
        sparse_length=args.sparse_length if whole.sparse else None,
    )
    if keep_raw:
        whole_config["stores_raw_whole"] = True
    stage1_path = distributed_artifact(
        context,
        args.artifact_root / args.dataset_name
        / f"whole-{args.stage1_method}-{views.digest(whole_config)[:16]}",
        whole_config,
        prepare=will_prepare,
        build=lambda path: build_stage1(
            path, whole, local_records, dimension, keep_raw=keep_raw,
            rank=context.rank, world=world_size,
        ),
        finalize=lambda path: finalize_stage1(
            path, records, dimension, keep_raw=keep_raw, sparse=whole.sparse, world=world_size,
        ),
    )
    aspect_model_args = SimpleNamespace(
        model_name_or_path=str(args.retrieval_model_name_or_path),
        eol_type="disassembleeol_separate", calculate_type="concat",
    )
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        aspect_model_args.view_position_mode = view_position_mode
    aspect = AdaptiveEncoder(model, processor, aspect_model_args, SimpleNamespace(
        dataset_name=args.dataset_name, sparse_manual=False, reps_loc="after_pad", tbpr_type=args.tbpr_type,
        view_prompt_type=view_prompt_type,
    ), args.task_type, selection)
    aspect_config = dict(
        config,
        views=selection["selected"],
        views_fingerprint=selection["views_fingerprint"],
    )
    if view_prompt_type is not None:
        aspect_config["view_prompt_type"] = view_prompt_type
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and family in TARGET_LLAVA_FAMILIES:
        aspect_config["view_position_mode"] = view_position_mode
    if pooled:
        aspect_config["representation"] = "raw_view_sum_fp32"
    stage2_path = distributed_artifact(
        context,
        args.artifact_root / args.dataset_name
        / f"views-{views.digest(aspect_config)[:16]}",
        aspect_config,
        prepare=will_prepare,
        build=lambda path: build_stage2(
            path, aspect, local_records, dimension, args.retrieval_batch_size,
            pooled=pooled, rank=context.rank, world=world_size,
        ),
        finalize=lambda path: finalize_stage2(
            path, records, dimension, pooled, len(selection["selected"]), world_size,
        ),
    )
    if args.action in {"prepare", "all"} and whole.sparse:
        _main_process_result(
            context,
            lambda: index_stage1(stage1_path, threads=args.sparse_threads),
        )
    corpus_ids = [record["id"] for record in records]
    if not will_search:
        if context.is_main:
            print(f"Stage 1 artifact: {stage1_path}\nStage 2 artifact: {stage2_path}")
            if whole.sparse and args.action == "encode":
                print(
                    f'Build index: python -B src/three_stage_retrieval_pipeline_multiview.py '
                    f'index --sparse-root "{stage1_path}"',
                )
        return None

    metadata = dict(config, stage1_artifact=str(stage1_path), stage2_artifact=str(stage2_path),
                    selection=selection, stage1_method=args.stage1_method, stage1_depth=args.stage1_depth,
                    stage2_scorer=args.stage2_scorer, stage2_depth=args.stage2_depth,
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

    local_queries = _query_shard(queries, context)
    start = perf_counter()
    local_expected = {row["id"]: {} for row in local_queries}

    def run_local_stage1():
        local_run, raw_queries = recall_stage1(
            args, stage1_path, whole, local_queries, corpus_ids, dimension, keep_raw=keep_raw,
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
            whole_path=stage1_path if keep_raw else None, whole_queries=whole_queries,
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
        "local_second": local_second,
        "metadata": metadata,
        "elapsed": {"stage1": stage1_elapsed, "stage2": stage2_elapsed},
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "batch":
        return run_batch(argv[1:])
    args = arguments(argv)
    if args.action == "index":
        index_stage1(args.sparse_root, threads=args.threads)
        return
    from adaptive_views import atomic_json, digest
    import three_stage_retrieval_pipeline_adaptive_views as api

    context = api._initialise_distributed(args.local_rank)
    try:
        if context.is_distributed:
            args.ranker_device_map = "none"
        result = retrieve(args, context)
        if result is None:
            return
        first, second = result["first"], result["second"]
        metadata, elapsed = result["metadata"], result["elapsed"]
        stages = []
        if context.is_main:
            stages.extend((
                ("stage1", args.stage1_method, first),
                ("stage2", args.stage2_scorer, second),
            ))

        if not args.stop_after_stage2:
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
                    lambda: api.run_stage3(args, result["local_second"], context),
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

        if not context.is_main:
            return
        output = args.output_root / args.dataset_name / args.dataset_split / digest(metadata)[:16]
        reports = []
        evaluation = api._build_recall_evaluation(args, first)
        for name, variant, run in stages:
            atomic_json(output / f"{name}_run.json", run)
            api.write_trec_run(run, output / f"{name}_run.trec", name)
            reports.extend(api.evaluate_recall(run, evaluation, stage=name, variant=variant))
        atomic_json(output / "pipeline_metadata.json", metadata)
        atomic_json(output / "recall_metrics.json", reports)
        api.write_recall_metrics_csv(output / "recall_metrics.csv", reports, evaluation.k_values)
        atomic_json(output / "timing_metrics.json", {"seconds": elapsed})
        for row in reports:
            if row["category"] == "all":
                summary = ", ".join(f"R@{k}={value:.2%}" for k, value in row["recall"].items())
                print(f"{row['stage']} ({row['variant']}): {summary}; {elapsed[row['stage']]:.2f}s")
        print(f"Results: {output}")
    finally:
        api._shutdown_distributed(context, synchronize=False)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Multiview pipeline failed: {error}", file=sys.stderr)
        sys.exit(1)
