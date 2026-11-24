"""Generate continuations from the what_caption_generation priors, without images."""

from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path
import sys

from template import (
    it2t_retrieval_mistral_query_generation_paradigm_prompt_1,
    it2t_retrieval_query_generation_paradigm_prompt_1,
    mistral_query_generation_paradigm_prompt_1,
    query_generation_paradigm_prompt_1,
)


DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
TASKS = ("ir", "it2t")

QWEN_MODEL_TYPES = {
    "qwen2-vl": "qwen2_vl",
    "qwen2.5-vl": "qwen2_5_vl",
    "qwen3-vl": "qwen3_vl",
}

LLAVA_PROMPTS = {
    "llava-mistral": {
        "ir": mistral_query_generation_paradigm_prompt_1,
        "it2t": it2t_retrieval_mistral_query_generation_paradigm_prompt_1,
    },
    "llava-llama": {
        "ir": query_generation_paradigm_prompt_1,
        "it2t": it2t_retrieval_query_generation_paradigm_prompt_1,
    },
}


def load_model(model_path: Path, family: str, device_name: str, *, dry_run: bool = False):
    qwen_model_type = QWEN_MODEL_TYPES.get(family)
    if qwen_model_type is not None:
        from qwen_vl_pipeline import load_native_qwen, load_qwen_processor

        config, processor = load_qwen_processor(
            model_path, local_files_only=True, expected_model_type=qwen_model_type,
        )
        if dry_run:
            return None, processor

    import torch

    from rerank_batching import configure_rerank_processor

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu to run in FP32.")
    device = torch.device(device_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if qwen_model_type is not None:
        model, processor = load_native_qwen(
            model_path, dtype=dtype, device=device, config=config, processor=processor,
            local_files_only=True,
        )
    else:
        from transformers import AutoConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor

        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        expected_backbone = family.removeprefix("llava-")
        backbone = getattr(getattr(config, "text_config", None), "model_type", None)
        if config.model_type != "llava_next" or backbone != expected_backbone:
            raise ValueError(
                f"{family} expects a LLaVA-NeXT checkpoint with a {expected_backbone} text model, "
                f"got {config.model_type} with text model {backbone!r}."
            )

        processor = LlavaNextProcessor.from_pretrained(model_path, local_files_only=True)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_path, config=config, torch_dtype=dtype, local_files_only=True,
        ).to(device).eval()
    configure_rerank_processor(model, processor, "after_pad")
    return model, processor


def caption_prior_prompt(family: str, task: str, processor=None) -> str:
    if family in LLAVA_PROMPTS:
        return LLAVA_PROMPTS[family][task]

    from qwen_vl_prompts import rerank_template

    return rerank_template(processor, task, "image", "what_caption_generation", caption=True)


def generate_continuation(
    model, processor, prompt: str, max_new_tokens: int, *,
    do_sample: bool = False, temperature: float | None = None, top_p: float | None = None,
):
    import torch

    encoded = processor(text=[prompt], padding=True, return_tensors="pt")
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)
    tokenizer = processor.tokenizer
    eos_token_ids = model.generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = tokenizer.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]

    sampling_options = {}
    if do_sample:
        sampling_options = {
            "temperature": DEFAULT_TEMPERATURE if temperature is None else temperature,
            "top_p": DEFAULT_TOP_P if top_p is None else top_p,
        }

    with torch.inference_mode():
        sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_beams=1,
            num_return_sequences=1,
            return_dict_in_generate=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_ids,
            **sampling_options,
        )
    new_tokens = sequences[0, input_ids.shape[1]:].tolist()
    continuation = tokenizer.decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )
    immediate_eos = bool(new_tokens and eos_token_ids and new_tokens[0] in eos_token_ids)
    return continuation, len(new_tokens), immediate_eos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(*LLAVA_PROMPTS, *QWEN_MODEL_TYPES))
    parser.add_argument("--model-path", type=Path, help="Local LLaVA-NeXT or Qwen-VL checkpoint directory.")
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--do-sample", action="store_true", help="Sample tokens instead of using greedy decoding.")
    parser.add_argument(
        "--temperature", type=float, help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument("--top-p", type=float, help=f"Nucleus sampling threshold (default: {DEFAULT_TOP_P}).")
    parser.add_argument("--seed", type=int, help="Optional random seed for sampling.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print prompts without loading weights. Qwen-VL needs --model-path for its chat template.",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if not args.do_sample and any(value is not None for value in (args.temperature, args.top_p, args.seed)):
        parser.error("--temperature, --top-p and --seed require --do-sample.")
    if args.temperature is not None and (not isfinite(args.temperature) or args.temperature <= 0):
        parser.error("--temperature must be a finite positive number.")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1.")
    if args.seed is not None and not -(2**63) <= args.seed < 2**64:
        parser.error("--seed must be between -2**63 and 2**64 - 1.")

    model = processor = None
    if not args.dry_run or args.model in QWEN_MODEL_TYPES:
        if args.model_path is None:
            parser.error("--model-path is required for Qwen-VL --dry-run." if args.dry_run
                         else "--model-path is required for generation.")
        model_path = args.model_path.expanduser()
        if not model_path.is_dir():
            parser.error(f"Checkpoint directory not found: {model_path}")
        try:
            model, processor = load_model(model_path, args.model, args.device, dry_run=args.dry_run)
        except Exception as exc:
            print(f"Could not load {args.model} from {model_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if not args.dry_run and args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    tasks = TASKS if args.task == "all" else (args.task,)
    exit_code = 0
    for task in tasks:
        print(f"{args.model} / {task}", flush=True)
        try:
            prompt = caption_prior_prompt(args.model, task, processor)
            print(f"Prompt: {prompt!r}", flush=True)
            if args.dry_run:
                continue
            continuation, token_count, immediate_eos = generate_continuation(
                model, processor, prompt, args.max_new_tokens,
                do_sample=args.do_sample, temperature=args.temperature, top_p=args.top_p,
            )
        except Exception as exc:
            print(f"Generation failed for {args.model} / {task}: {type(exc).__name__}: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(f"Continuation: {continuation!r}")
        print(f"Generated tokens: {token_count}")
        if immediate_eos:
            print("The first generated token was EOS.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
