"""Compute and persist the modify_single caption-reranking prior (bias) per candidate.

The prior is the text-only mean NLL of each candidate text under the
what_caption_generation prompt prefix, i.e. exactly the correction term the
online Reranker adds when modify_type='modify_single'. This script only
computes and saves that prior; it performs no retrieval and no reranking.

Supported directions mirror validate_prior_cache_options: image-to-text IR
(flickr/coco with image queries) and it2t (llava/remuq).

Usage:
    python -B src/prior_statistic.py --dataset-name flickr --query-type image \
        --data-root /root/gpufree-share --model /path/to/checkpoint-a \
        --model /path/to/checkpoint-b --prior-cache-dir cache/rerank_prior

Outputs, per model:
    1. A standard prior-cache JSON written by rerank_prior_cache.load_or_build_prior_cache
       at {prior-cache-dir}/{model}/{dataset}/{split}/{fingerprint}.json with
       entries[].{key, text_sha256, mean_nll}; existing caches are reused as-is.
    2. A per-item CSV (candidate_key, mean_nll, mean_log_likelihood) and a summary
       JSON (count, mean, std, min, max) in {stats-dir}/{dataset}/{split}/.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from itertools import islice
from pathlib import Path
from types import SimpleNamespace


TASKS = {"flickr": "ir", "coco": "ir", "llava": "it2t", "remuq": "it2t"}
QUERY_TYPES = {"ir": ("image", "text"), "it2t": ("image",)}
DEFAULT_TEMPLATE = "what_caption_generation"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "rerank_prior"
DEFAULT_STATS_DIR = Path(__file__).resolve().parents[1] / "prior_bias_stats"


def arguments(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Supported datasets/directions: flickr/coco with image queries and llava/remuq (it2t).",
    )
    parser.add_argument("--dataset-name", choices=tuple(TASKS), required=True)
    parser.add_argument("--query-type", choices=("image", "text"),
                        help="Flickr/COCO default to image queries; other datasets use their task direction.")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, metavar="PATH",
                        help="Ranker checkpoint path; repeat for multiple models.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--llava-image-mode", choices=("anyres", "base"), default="anyres")
    parser.add_argument("--rerank-batch-size", type=int, default=1)
    parser.add_argument("--template-name", default=DEFAULT_TEMPLATE)
    parser.add_argument("--prior-cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--stats-dir", type=Path, default=DEFAULT_STATS_DIR)
    parser.add_argument("--limit", type=int, default=None,
                        help="Score only the first N candidates (deterministic smoke tests only; "
                             "produces a distinct cache fingerprint).")
    args = parser.parse_args(argv)

    if args.query_type is None:
        args.query_type = QUERY_TYPES[TASKS[args.dataset_name]][0]
    if args.query_type not in QUERY_TYPES[TASKS[args.dataset_name]]:
        parser.error(f"{args.dataset_name} requires --query-type "
                     f"{QUERY_TYPES[TASKS[args.dataset_name]][0]}.")
    if args.dtype is None:
        args.dtype = "float32" if args.device == "cpu" else "float16"
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("CPU scoring requires --dtype float32.")
    if "caption_generation" not in args.template_name:
        parser.error("--template-name must contain 'caption_generation' "
                     "(prior caching only supports caption-generation reranking).")
    if args.rerank_batch_size < 1:
        parser.error("--rerank-batch-size must be positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    args.data_root = args.data_root.expanduser().resolve()
    args.prior_cache_dir = args.prior_cache_dir.expanduser().resolve()
    args.stats_dir = args.stats_dir.expanduser().resolve()
    args.models = [str(Path(model).expanduser().resolve()) for model in args.model]
    return args


def _model_slug(model_path):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(model_path).name).strip("._") or "model"


def _write_sidecars(cache_path, stats_dir, model_path, dataset, split):
    import csv

    payload = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    entries = payload["entries"]
    values = [float(entry["mean_nll"]) for entry in entries]
    if not values:
        raise ValueError("Prior cache contains no entries")
    if any(isinstance(value, bool) or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Prior cache contains an invalid mean NLL")
    fingerprint = payload["fingerprint"]
    base = Path(stats_dir) / dataset / split
    base.mkdir(parents=True, exist_ok=True)
    stem = f"{_model_slug(model_path)}_{fingerprint[:16]}"

    csv_path = base / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("candidate_key", "mean_nll", "mean_log_likelihood"))
        for entry in entries:
            writer.writerow((entry["key"], entry["mean_nll"], -entry["mean_nll"]))

    log_likelihoods = [-value for value in values]
    mean = sum(log_likelihoods) / len(log_likelihoods)
    variance = sum((value - mean) ** 2 for value in log_likelihoods) / len(log_likelihoods)
    summary = {
        "model": model_path,
        "dataset": dataset,
        "split": split,
        "fingerprint": fingerprint,
        "cache_path": str(cache_path),
        "candidate_count": len(entries),
        "mean_log_likelihood": mean,
        "std_log_likelihood": math.sqrt(variance),
        "min_log_likelihood": min(log_likelihoods),
        "max_log_likelihood": max(log_likelihoods),
    }
    summary_path = base / f"{stem}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary, csv_path, summary_path


def compute_prior(args, model_path):
    """Score one model's candidate pool and persist the standard prior cache."""
    import torch
    import three_stage_retrieval_pipeline_adaptive_views as api

    task_type = TASKS[args.dataset_name]
    ranker_args = argparse.Namespace(
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        data_root=str(args.data_root),
        task_type=task_type,
        query_type=args.query_type,
        ranker_model_name_or_path=model_path,
        ranker_dtype=args.dtype,
        ranker_device_map="none" if args.device == "cpu" else args.device,
        ranker_llava_image_mode=args.llava_image_mode,
        ranker_qwen_min_pixels=0,
        ranker_qwen_max_pixels=0,
        rerank_type="pointwise",
        rerank_template=args.template_name,
        rerank_reps_loc="after_pad",
    )
    model, processor = api._load_ranker_model(ranker_args)
    dataset = None
    try:
        dataset = api.build_dataset(ranker_args, processor)
        text_map, img_filepath_map, img_path_map = api._ranker_dataset_maps(dataset, ranker_args)
        import reranker as reranker_module

        original_path_prefix = reranker_module.path_prefix
        reranker_module.path_prefix = str(args.data_root).rstrip("/\\") + "/"
        try:
            ranker = reranker_module.Reranker(
                model, processor, args.dataset_name, args.query_type,
                text_map, img_filepath_map, img_path_map,
                processor.tokenizer.get_vocab(), dataset,
            )
            if args.limit is not None:
                ranker.text_map = dict(islice(sorted(ranker.text_map.items()), args.limit))
            data_args = SimpleNamespace(reps_loc="after_pad", dataset_split=args.dataset_split)
            training_args = SimpleNamespace(fp16=args.dtype == "float16", task_type=task_type)
            model_args = SimpleNamespace(model_name_or_path=model_path)
            search_args = SimpleNamespace(
                modify_type="modify_single",
                use_rerank_prior_cache=True,
                rerank_prior_cache_dir=str(args.prior_cache_dir),
            )
            report = ranker.prepare_caption_prior_cache(
                data_args, training_args, model_args, search_args,
                rerank_batch_size=args.rerank_batch_size,
                rerank_prompt_type=args.template_name,
                rerank_type="pointwise",
            )
        finally:
            reranker_module.path_prefix = original_path_prefix
        del ranker
    finally:
        if dataset is not None:
            del dataset
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cache_path = Path(report["cache_path"])
    summary, csv_path, summary_path = _write_sidecars(
        cache_path, args.stats_dir, model_path, args.dataset_name, args.dataset_split,
    )
    mean_ll = float(summary["mean_log_likelihood"])
    std_ll = float(summary["std_log_likelihood"])
    print(f"[prior-statistic] model={model_path} dataset={args.dataset_name} "
          f"split={args.dataset_split} candidates={summary['candidate_count']} "
          f"mean_ll={mean_ll:.8f} std_ll={std_ll:.8f}", flush=True)
    print(f"  cache: {cache_path}")
    print(f"  per-item csv: {csv_path}")
    print(f"  summary: {summary_path}")
    return summary


def main(argv=None):
    args = arguments(argv)
    failures = []
    for model_path in args.models:
        try:
            compute_prior(args, model_path)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            failures.append((model_path, error))
            print(f"[prior-statistic] failed model={model_path}: {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
    if failures:
        print(f"[prior-statistic] {len(failures)}/{len(args.models)} model(s) failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
