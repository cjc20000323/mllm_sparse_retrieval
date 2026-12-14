"""Encoding and pipeline integration for the copied adaptive-view entrypoints."""
from __future__ import annotations

import freeret_full_prompt as full_prompt

import freeret_prompt_constraints as prompt_constraints
import adaptive_view_probability_mass as probability_mass


import copy
from contextlib import contextmanager
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import adaptive_views as views
from adaptive_views import TBPR_PROMPT_5
import adaptive_view_shuffle as option_shuffle
import stc_sparse as stc
import lens_sparse as lens
from view_position_mode import (
    DEFAULT_VIEW_POSITION_MODE,
    RESTART_VIEW_POSITION_MODE,
    TARGET_LLAVA_FAMILIES,
    llava_family_from_path,
    normalize_view_position_mode,
    restart_span_positions,
)


ADAPTIVE_EOL_TYPES = ("disassembleeol_separate", "disassembleeol_separate_origin_text")


def validate_encoding_method(eol_type, calculate_type, sparse_manual, task, *, family=None):
    if eol_type not in ADAPTIVE_EOL_TYPES or calculate_type != "concat" or sparse_manual:
        raise ValueError("Adaptive views require disassembleeol_separate or disassembleeol_separate_origin_text, "
                         "calculate_type=concat and sparse_manual=false")
    if eol_type == "disassembleeol_separate_origin_text":
        if task != "ir" or (family is not None and family not in {"llava_llama", "llava_mistral"}):
            raise ValueError("Adaptive original-text sparse encoding currently supports LLaVA IR only")


def pipeline_module():
    return importlib.import_module("three_stage_retrieval_pipeline_adaptive_views")


def configure_processor(config, processor, reps_loc, mode=None):
    from llava_resolution import configure_processor as configure_llava_processor
    from rerank_batching import configure_rerank_processor
    processor = configure_llava_processor(config, processor, mode or getattr(processor, "llava_image_mode", "anyres"))
    configure_rerank_processor(SimpleNamespace(config=config), processor, reps_loc)
    return processor


def load_model_identity(model_path, *, dtype, reps_loc="after_pad", min_pixels=0, max_pixels=0,
                        image_mode="anyres", lora=None):
    """Reproduce encoding identity with configs/processors only, without loading weights."""
    from transformers import AutoConfig, LlavaNextProcessor
    from qwen_vl_prompts import is_native_qwen_checkpoint
    from qwen_vl_pipeline import load_qwen_processor
    if is_native_qwen_checkpoint(model_path):
        if image_mode != "anyres":
            raise ValueError("LLaVA base retrieval mode cannot be used with Qwen")
        config, processor = load_qwen_processor(model_path, min_pixels=min_pixels, max_pixels=max_pixels)
    else:
        config = AutoConfig.from_pretrained(model_path)
        processor = LlavaNextProcessor.from_pretrained(model_path)
    processor = configure_processor(config, processor, reps_loc, image_mode)
    return views.model_identity(model_path, config, processor, dtype=dtype, lora=lora)


_TBPR_CONTEXT_ASPECTS = frozenset({
    "scene", "natural environment", "people", "objects", "spatial layout", "high-level semantics",
    "environment, geographical locations, weather or places", "time", "written words and symbols",
    "animals and plants", "environment and geographical locations", "group", "tools and equipment",
})


def _view_prompt_type(task, data):
    if task == "tbpr" and getattr(data, "tbpr_type", None) == "type":
        return getattr(data, "view_prompt_type", TBPR_PROMPT_5)
    return None


def _tbpr_prompt_5_aspect(aspect):
    aspect = aspect.removesuffix(", between main people or objects")
    subject, separator, examples = aspect.partition(", such as ")
    if not separator:
        subject, separator, examples = aspect.partition(", including ")

    if subject == "main people or objects":
        subject = "main person"
    elif subject.startswith("reason why main people or objects "):
        subject = subject.replace("main people or objects", "the person", 1)
    elif subject not in _TBPR_CONTEXT_ASPECTS and not subject.endswith(" of person"):
        subject = (subject.removesuffix(" of main people or objects")
                   .removesuffix(" of people or objects").removesuffix(" of people")) + " of person"
    return f"{subject}{separator}{examples.rstrip(',')}," if separator else subject


def _view_aspects(selected, view_prompt_type):
    if view_prompt_type == TBPR_PROMPT_5:
        return [_tbpr_prompt_5_aspect(row["aspect"]) for row in selected]
    return [row["aspect"] for row in selected]


def instructions(selected, record, *, view_prompt_type=None):
    modality = "image and sentence" if record.get("image") is not None and record.get("text") else (
        "image" if record.get("image") is not None else "sentence")
    aspects = _view_aspects(selected, view_prompt_type)
    return [f"Summary the {aspect} in above {modality} in one word: " for aspect in aspects]


def context_and_whole(record, task, data, family=None):
    import template
    image, text = record.get("image") is not None, record.get("text", "")
    context = ("<image>\n" if image else "") + (text + "\n" if text else "")
    whole = template.fusion_prompt_for_concat if image and text else (
        template.img_prompt_for_concat if image else template.text_prompt_for_concat)
    if image and text and family == "llava_llama":
        # Preserve the existing non-Mistral fused-modal whole-input prompt.
        whole = template.img_prompt_for_concat
    if task == "tbpr" and data.tbpr_type == "type":
        whole = template.person_retrieval_img_prompt_for_concat if image else template.person_retrieval_text_prompt_for_concat
    return context, whole


def validate_sparse_print(data, top_k, *, print_format="json", print_timing="immediate", lens_mode=False):
    if not getattr(data, "print_sparse", False):
        return
    if type(top_k) is not int or top_k < 1:
        raise ValueError("--print_sparse_top_k must be a positive integer when --print_sparse is enabled")
    if print_format not in ("text", "json"):
        raise ValueError("--print_sparse_format must be text or json")
    if print_timing not in ("immediate", "end"):
        raise ValueError("--print_sparse_timing must be immediate or end")
    if lens_mode:
        raise ValueError("--print_sparse token diagnostics do not support the LENS cluster vocabulary")


def collect_encoding_records(api, args, task, kind, *, prompt_constraints_mode=False,
                             print_sparse=False, print_sparse_sample_id=None):
    """Check the full dataset on every rank before replacing any corpus outputs."""
    from qwen_vl_pipeline import dataset_records
    records, error = None, None
    try:
        dataset = api.build_dataset(args)
        records = dataset_records(dataset, task, kind, prompt_constraints_mode=prompt_constraints_mode)
        if print_sparse and print_sparse_sample_id:
            count = sum(str(record["id"]) == str(print_sparse_sample_id) for record in records)
            if count != 1:
                raise ValueError(f"--print_sparse_sample_id={print_sparse_sample_id!r} matched {count} samples; "
                                 "expected exactly one. Check the dataset, split and encode_type.")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    worker_errors(error)
    return records


@contextmanager
def sparse_print_log(encoder, rank):
    """Each rank owns one fresh log; close it even if encoding fails."""
    directory = getattr(encoder, "print_sparse_log_dir", None)
    if not getattr(encoder.data, "print_sparse", False) or not directory:
        yield
        return
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"sparse_tokens_rank{rank}.jsonl"
    previous = getattr(encoder, "sparse_print_stream", None)
    with path.open("w", encoding="utf-8") as stream:
        encoder.sparse_print_stream = stream
        try:
            prefix = getattr(encoder, "sparse_print_log_prefix", "[adaptive sparse log]")
            print(f"{prefix} rank={rank} file={path}", flush=True)
            yield
        finally:
            encoder.sparse_print_stream = previous


def _defer_sparse_print(encoder):
    # An empty target keeps the existing streaming mode; never buffer the corpus.
    return (getattr(encoder.data, "print_sparse", False)
            and getattr(encoder, "print_sparse_timing", "immediate") == "end"
            and bool(getattr(encoder, "print_sparse_sample_id", None)))


def _emit_sparse_record(encoder, record, payloads):
    """Render CPU payloads to the console only; never write the JSONL a second time."""
    prefix = getattr(encoder, "sparse_print_prefix", "[adaptive sparse]")
    print_format = getattr(encoder, "print_sparse_format", "json")
    if getattr(encoder, "print_sparse_sample_id", None) and print_format == "text":
        summary = prefix + " sample_id=" + json.dumps(str(record["id"]), ensure_ascii=False)
        if record.get("image") is not None:
            summary += " image=" + json.dumps(str(record["image"]), ensure_ascii=False)
        if record.get("image") is None or record.get("text"):
            summary += " caption=" + json.dumps(record.get("text") or "", ensure_ascii=False)
        print(summary, flush=True)
    for payload in payloads:
        if print_format == "json":
            message = prefix + " " + json.dumps(payload, ensure_ascii=False, allow_nan=False)
        else:
            sample_id = json.dumps(payload["sample_id"], ensure_ascii=False)
            aspect = json.dumps(payload["aspect"], ensure_ascii=False)
            tokens = ", ".join(
                f"{json.dumps(token['token'], ensure_ascii=False)} "
                f"(id={token['token_id']}, weight={token['weight']:.6g})"
                for token in payload["top_tokens"])
            source = (f" token_source=retained_text retained_tokens={payload['retained_token_count']}"
                      if payload.get("token_source") == "retained_text" else "")
            message = (f"{prefix} rank={payload['rank']} sample_id={sample_id} modality={payload['modality']} "
                       f"view={payload['view']} aspect={aspect}{source}\n"
                       f"  Top-{payload['top_k']} tokens (log1p_relu): {tokens}")
            if payload.get("token_source") == "retained_text" and not payload["top_tokens"]:
                message += "\n  No retained text tokens; sparse encoding keeps its existing fallback."
        print(message, flush=True)


def finish_sparse_print(encoder):
    """Collect only target CPU payloads after saving, before distributed teardown."""
    if not _defer_sparse_print(encoder) or getattr(encoder, "_sparse_print_finished", False):
        return
    pending = getattr(encoder, "_sparse_print_pending", [])
    rank = dist.get_rank() if dist.is_initialized() else 0
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, pending)
    else:
        gathered = [pending]
    records = [record for worker in gathered for record in worker]
    if not records:
        raise ValueError(f"No sparse token results collected for sample {encoder.print_sparse_sample_id!r}; "
                         "check the dataset, encode_type and completed encoding batches")
    if rank == 0:
        prefix = getattr(encoder, "sparse_print_prefix", "[adaptive sparse]")
        summary_prefix = prefix.rstrip("]") + " summary]"
        print(f"{summary_prefix} encoding completed; target={encoder.print_sparse_sample_id}; "
              f"records={len(records)}", flush=True)
        for entry in records:
            _emit_sparse_record(encoder, entry["record"], entry["payloads"])
    encoder._sparse_print_pending = []
    encoder._sparse_print_finished = True


def print_sparse_views(encoder, records, values):
    """Print activated vocabulary weights without filtering, quantization or merging."""
    if not getattr(encoder.data, "print_sparse", False):
        return
    top_k = encoder.print_sparse_top_k
    print_format = getattr(encoder, "print_sparse_format", "json")
    validate_sparse_print(encoder.data, top_k, print_format=print_format,
                          print_timing=getattr(encoder, "print_sparse_timing", "immediate"),
                          lens_mode=lens.enabled(encoder.model_args))
    if len(values) != len(records):
        raise ValueError("Sparse diagnostic batch does not match its sample records")
    if not hasattr(encoder, "_sparse_print_vocabulary"):
        encoder._sparse_print_vocabulary = {
            index: token for token, index in encoder.processor.tokenizer.get_vocab().items()}
    vocabulary = encoder._sparse_print_vocabulary
    selected = ([dict(label="single", aspect="whole input")]
                if getattr(encoder, "single_view_repeat", None) else encoder.selected)
    rank = dist.get_rank() if dist.is_initialized() else 0
    target_id = getattr(encoder, "print_sparse_sample_id", None)
    stream = getattr(encoder, "sparse_print_stream", None)
    for record, row in zip(records, values):
        show_console = not target_id or str(record["id"]) == str(target_id)
        if not show_console and stream is None:
            continue
        if row.ndim != 2 or len(row) != len(selected):
            raise ValueError("Sparse diagnostic rows do not match the selected views")
        known_ids = sorted(index for index in vocabulary if 0 <= index < row.shape[-1])
        if not known_ids:
            raise ValueError("Tokenizer has no tokens in the sparse output vocabulary")
        retained_ids = record.get("_sparse_retained_token_ids")
        if retained_ids is not None:
            retained_ids = [int(index) for index in retained_ids]
            if (len(selected) != 1 or len(set(retained_ids)) != len(retained_ids)
                    or any(index not in vocabulary or not 0 <= index < row.shape[-1] for index in retained_ids)):
                raise ValueError("Invalid retained original-text token IDs for PromptEOL diagnostics")
            # Extraction already ranks these IDs, including its existing tie order.
            selected_ids = retained_ids[:top_k]
            token_ids = torch.tensor(selected_ids, dtype=torch.long, device=row.device)
            weights = row.detach()[:, token_ids]
            indices = [selected_ids]
        else:
            token_ids = torch.tensor(known_ids, dtype=torch.long, device=row.device)
            weights, positions = row.detach()[:, token_ids].topk(min(top_k, len(known_ids)), dim=-1)
            indices = token_ids[positions].cpu().tolist()
        weights = weights.float().cpu().tolist()
        modality = ("image_text" if record.get("text") else "image") if record.get("image") is not None else "text"
        payloads = []
        for view, ids, scores in zip(selected, indices, weights):
            payload = dict(rank=rank, sample_id=str(record["id"]), modality=modality,
                           view=view["label"], aspect=view["aspect"], top_k=len(ids), weight_type="log1p_relu",
                           top_tokens=[dict(token_id=index, token=vocabulary[index], weight=score)
                                       for index, score in zip(ids, scores)])
            if retained_ids is not None:
                payload.update(token_source="retained_text", retained_token_count=len(retained_ids))
            if getattr(encoder, "single_view_repeat", None):
                payload["single_view_repeat"] = encoder.single_view_repeat
            # Validate finite weights in either format; keep the original JSON schema.
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
            if stream is not None:
                stream.write(json.dumps(dict(payload, sample_text=record.get("text") or ""),
                                        ensure_ascii=False, allow_nan=False) + "\n")
            if not show_console:
                continue
            payloads.append(payload)
        if show_console:
            if _defer_sparse_print(encoder):
                if not hasattr(encoder, "_sparse_print_pending"):
                    encoder._sparse_print_pending = []
                # Keep strings/numbers only, never images or device tensors.
                metadata = dict(id=str(record["id"]), text=str(record.get("text") or ""))
                if record.get("image") is not None:
                    metadata["image"] = str(record["image"])
                encoder._sparse_print_pending.append(dict(record=metadata, payloads=payloads))
            else:
                _emit_sparse_record(encoder, record, payloads)
    if stream is not None:
        stream.flush()


class AdaptiveEncoder:
    """One packed forward: one whole-input dense view and K isolated sparse views."""
    def __init__(self, model, processor, model_args, data, task, selection, *, print_sparse_top_k=10,
                 print_sparse_format="json", print_sparse_sample_id=None, print_sparse_log_dir=None,
                 print_sparse_timing="immediate"):
        validate_sparse_print(data, print_sparse_top_k, print_format=print_sparse_format,
                              print_timing=print_sparse_timing, lens_mode=lens.enabled(model_args))
        lens.validate(model_args)
        self.model, self.processor, self.model_args, self.data, self.task = model, processor, model_args, data, task
        self.print_sparse_top_k = print_sparse_top_k
        self.print_sparse_format = print_sparse_format
        self.print_sparse_timing = print_sparse_timing
        self.print_sparse_sample_id = print_sparse_sample_id
        self.print_sparse_log_dir = print_sparse_log_dir
        self.sparse_data = data
        if getattr(data, "print_sparse", False):
            # Only this adaptive encoder replaces the legacy unlabelled printer.
            self.sparse_data = copy.copy(data)
            self.sparse_data.print_sparse = False
        from dense_representation import configure_model, enabled
        configure_model(model, enabled(model_args), getattr(model_args, "model_name_or_path", ""))
        self.family = views.family_of(model.config)
        validate_encoding_method(model_args.eol_type, model_args.calculate_type, data.sparse_manual,
                                 task, family=self.family)
        self.selected = selection["selected"]
        self.selection = selection
        self.single_view_repeat = None
        if getattr(model_args, "single_view_repeat_selected_count", False):
            from single_view_repeat import configuration
            self.single_view_repeat = configuration(model_args, data, task, selection, family=self.family)
        count = len(views.view_pool(views.pool_mode(selection)))
        if not 1 <= len(self.selected) <= count:
            raise ValueError(f"Adaptive encoding requires 1..{count} selected views")
        self.last_prompts = []
        if stc.enabled(model_args):
            self.stc_encoder = stc.SparseEncoder(processor.tokenizer, self.sparse_data, model_args, family=self.family)
        if lens.enabled(model_args):
            self.lens_encoder = lens.SparseEncoder(processor.tokenizer, data, model_args, family=self.family)
        configure_processor(model.config, processor, data.reps_loc)

    def prepare(self, records):
        view_prompt_type = _view_prompt_type(self.task, self.data)
        if full_prompt.enabled(self.model_args):
            aspects = _view_aspects(self.selected, view_prompt_type)
            return full_prompt.prepare_packed(
                self.processor, self.family, records, self.data.dataset_name,
                [aspects for _ in records],
                padding_side="left" if self.data.reps_loc == "after_pad" else "right",
            )
        from qwen_vl_encoding import prepare_views, ViewBatch, read_image
        contexts, blocks = [], []
        for record in records:
            context, whole = context_and_whole(record, self.task, self.data, self.family)
            from freeret_prompt_constraints import augment
            view_blocks = [whole]
            if not self.single_view_repeat:
                view_blocks.extend(instructions(self.selected, record, view_prompt_type=view_prompt_type))
            row = [augment(block, self.model_args, self.data.dataset_name, record) for block in view_blocks]
            contexts.append(prompt_constraints.augment_context(context, self.model_args, self.data.dataset_name))
            blocks.append(row)
        if self.family.startswith("qwen"):
            images = [[record["image"]] if record.get("image") is not None else [] for record in records]
            return prepare_views(self.processor, contexts, blocks, images,
                                 padding_side="left" if self.data.reps_loc == "after_pad" else "right")
        import template
        mistral = self.family == "llava_mistral"
        wrapper = template.llava_mistral_template_content_element if mistral else template.llama3_template_content_element
        prefix = "[INST]" if mistral else "<|start_header_id|>user<|end_header_id|>\n\n"
        prompts = [prefix + context + "".join(wrapper.format(block) for block in row)
                   for context, row in zip(contexts, blocks)]
        kwargs = dict(text=prompts, padding=True, return_tensors="pt", add_special_tokens=mistral)
        images = [read_image(record["image"]) for record in records if record.get("image") is not None]
        if images:
            kwargs["images"] = images
        inputs = dict(self.processor(**kwargs))
        start_token, end_token = ("<s>", "</s>") if mistral else ("<|begin_of_text|>", "<|end_of_text|>")
        vocab = self.processor.tokenizer.get_vocab()
        if start_token not in vocab or end_token not in vocab:
            raise ValueError(f"Missing LLaVA {self.family} view delimiters in the checkpoint tokenizer")
        spans = []
        block_count = 1 if self.single_view_repeat else len(self.selected) + 1
        for row in inputs["input_ids"]:
            starts = (row == vocab[start_token]).nonzero(as_tuple=True)[0].tolist()[-block_count:]
            ends = (row == vocab[end_token]).nonzero(as_tuple=True)[0].tolist()[-block_count:]
            if len(starts) != block_count or len(ends) != block_count or any(start >= end for start, end in zip(starts, ends)):
                raise ValueError("LLaVA processor changed adaptive view boundaries; refusing incorrect EOL positions")
            spans.append([(start, end + 1) for start, end in zip(starts, ends)])
        return ViewBatch(inputs, spans, prompts)

    @torch.inference_mode()
    def encode(self, records):
        if lens.enabled(self.model_args):
            with self.lens_encoder.activate(self.model):
                result = self._encode(records)
        else:
            result = self._encode(records)
        print_sparse_views(self, records, result[0])
        return result

    def _encode(self, records):
        import freeret_full_prompt as full_prompt
        if full_prompt.enabled(self.model_args):
            aspects = _view_aspects(self.selected, _view_prompt_type(self.task, self.data))
            return full_prompt.encode(self, records, [aspects for _ in records])
        logits, hidden = self._forward_packed(records)
        sparse = [torch.log1p(torch.relu(row[:1] if self.single_view_repeat else row[1:])) for row in logits]
        dense = F.normalize(torch.stack([row[0] for row in hidden]), dim=-1)
        return sparse, dense

    @torch.inference_mode()
    def encode_dense_view_bundle(self, records):
        """Return raw selected-view vectors and whole-input vectors from one forward."""
        if full_prompt.enabled(self.model_args) or self.single_view_repeat or lens.enabled(self.model_args):
            raise ValueError("Dense aspect encoding requires the standard isolated aspect prompts")
        _, hidden = self._forward_packed(records, dense_only=True)
        raw_views = torch.stack([row[1:] for row in hidden]).float()
        packed_whole = torch.stack([row[0] for row in hidden]).float()
        return raw_views, packed_whole

    def encode_dense_views(self, records, *, normalize=True):
        """Return one dense vector per selected aspect, in selection order."""
        vectors, _ = self.encode_dense_view_bundle(records)
        return F.normalize(vectors, dim=-1) if normalize else vectors

    def _forward_packed(self, records, *, dense_only=False):
        from qwen_vl_encoding import forward_views
        batch = self.prepare(records)
        self.last_prompts = batch.prompts
        if self.family.startswith("qwen"):
            logits, hidden = forward_views(self.model, batch, isolated=True)
        else:
            device = self.model.get_input_embeddings().weight.device
            inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.inputs.items()}
            padding = inputs["attention_mask"]
            length = padding.shape[1]
            dtype = self.model.get_input_embeddings().weight.dtype
            allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
            mask = torch.full((len(records), 1, length, length), torch.finfo(dtype).min, dtype=dtype, device=device)
            mask.masked_fill_(allowed[None, None] & padding[:, None, None, :].bool(), 0)
            for row, spans in enumerate(batch.spans):
                shared_end = spans[0][0]
                for start, end in spans:
                    mask[row, 0, start:end, shared_end:start] = torch.finfo(dtype).min
            positions = padding.long().cumsum(-1) - 1
            positions.masked_fill_(~padding.bool(), 0)
            mode = normalize_view_position_mode(
                getattr(self.model_args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
            )
            if mode == RESTART_VIEW_POSITION_MODE and self.family in TARGET_LLAVA_FAMILIES:
                positions = restart_span_positions(positions, batch.spans)
            options = {"use_cache": False, "output_hidden_states": True, "return_dict": True}
            if dense_only and "logits_to_keep" in inspect.signature(self.model.forward).parameters:
                options["logits_to_keep"] = 1
            output = self.model(**{**inputs, "attention_mask": mask, "position_ids": positions}, **options)
            logits, hidden = [], []
            last_hidden = output.hidden_states[-1]
            for row, spans in enumerate(batch.spans):
                # The boundary token is EOS; the representation immediately
                # before it matches the existing LLaVA concat EOL definition.
                ends = torch.tensor([end - 2 for _, end in spans], device=last_hidden.device)
                if not dense_only:
                    logits.append(output.logits[row, ends.to(output.logits.device)])
                hidden.append(last_hidden[row, ends])
        return logits, hidden


def sparse_vectors(encoder, records, logits):
    if getattr(encoder, "single_view_repeat", None):
        from single_view_repeat import sparse_vectors as single_vectors
        return single_vectors(encoder, records, logits)
    if lens.enabled(getattr(encoder, "model_args", None)):
        return [encoder.lens_encoder.vector(row, record) for row, record in zip(logits, records)]
    if stc.enabled(getattr(encoder, "model_args", None)):
        return [encoder.stc_encoder.vector(row, record) for row, record in zip(logits, records)]
    return uncompressed_sparse_vectors(encoder, records, logits)


def uncompressed_sparse_vectors(encoder, records, logits, *, allowed_token_ids=None):
    """Original per-family sparse algorithm, before optional STC projection."""
    if encoder.family.startswith("qwen"):
        from qwen_vl_encoding import SparseEncoder
        if not hasattr(encoder, "sparse_encoder"):
            encoder.sparse_encoder = SparseEncoder(encoder.processor.tokenizer, encoder.data, concat=True)
        return [encoder.sparse_encoder.vector(row, record, allowed_token_ids=allowed_token_ids)
                for row, record in zip(logits, records)]
    from encode import get_text_valid_disassemble_tokens_values, get_img_valid_disassemble_tokens_values
    vocabulary = {value: key for key, value in encoder.processor.tokenizer.get_vocab().items()}
    data = getattr(encoder, "sparse_data", encoder.data)
    result = []
    for row, record in zip(logits, records):
        if record.get("image") is None:
            tokens, weights = get_text_valid_disassemble_tokens_values(
                record.get("text", ""), encoder.processor.tokenizer, row, vocabulary,
                data, None, None, encoder.model_args, allowed_token_ids=allowed_token_ids)
        else:
            tokens, weights = get_img_valid_disassemble_tokens_values(
                encoder.processor, row, vocabulary, data, None, None, encoder.model_args,
                allowed_token_ids=allowed_token_ids)
        vector = {}
        for token, weight in zip(tokens, weights):
            weight = int(weight)
            if not token or any(char.isspace() for char in token) or weight <= 0:
                continue
            if token not in vector or encoder.data.sparse_value_type == "replace":
                vector[token] = weight
            elif encoder.data.sparse_value_type == "sum":
                vector[token] += weight
            else:
                vector[token] = max(vector[token], weight)
        if encoder.data.sparse_value_mean:
            count = len(row)
            vector = {key: value // count for key, value in vector.items() if value // count > 0}
        result.append(vector)
    return result


def encoding_configuration(model_args, data, task, kind, identity, selection):
    prompt_constraints.validate_selection(selection, model_args)
    import template
    fields = {name: getattr(data, name) for name in (
        "reps_loc", "sparse_length", "text_sparse_length", "image_sparse_length", "sparse_value_type",
        "sparse_lower_or_upper", "sparse_value_mean", "sparse_manual", "is_filtered", "num_expended_tokens",
        "tbpr_type", "cir_type",
    )}
    renderers = {name: getattr(template, name) for name in (
        "img_prompt_for_concat", "text_prompt_for_concat", "fusion_prompt_for_concat",
        "person_retrieval_img_prompt_for_concat", "person_retrieval_text_prompt_for_concat",
        "llama3_template_text_prefix", "llama3_template_content_element",
        "llava_mistral_template_text_prefix", "llava_mistral_template_content_element",
    )}
    configuration = dict(version=views.encoding_version(selection), model=identity, dataset=data.dataset_name, split=data.dataset_split,
                         task=task, kind=kind, method=[model_args.eol_type, model_args.calculate_type],
                         selection_modality=selection["selection_modality"],
                         selected=selection["selected"], views_fingerprint=selection["views_fingerprint"],
                         renderer=views.digest(renderers), encoding=fields)
    view_position_mode = normalize_view_position_mode(
        getattr(model_args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    if view_position_mode != DEFAULT_VIEW_POSITION_MODE and identity.get("family") in TARGET_LLAVA_FAMILIES:
        configuration["view_position_mode"] = view_position_mode
    view_prompt_type = _view_prompt_type(task, data)
    if view_prompt_type is not None:
        configuration["view_prompt_type"] = view_prompt_type
    if getattr(model_args, "single_view_repeat_selected_count", False):
        from single_view_repeat import configuration as repeat_configuration, FIELD
        configuration[FIELD] = repeat_configuration(model_args, data, task, selection, family=identity["family"])
    if views.is_pmi_selection(selection):
        configuration["selection_calibration"] = selection["calibration"]["configuration"]
    configuration = probability_mass.add_metadata(configuration, selection)
    if stc.enabled(model_args):
        configuration[stc.FIELD] = stc.configuration(model_args)
    if lens.enabled(model_args):
        configuration[lens.FIELD] = lens.configuration(model_args)
    from dense_representation import configuration as dense_configuration, enabled
    return views.examples.add_configuration(views.add_pool_mode(option_shuffle.add_metadata(
        dense_configuration(configuration, enabled(model_args), prompt_constraints.enabled(model_args), full_prompt.enabled(model_args)),
        selection.get(option_shuffle.FIELD)), views.pool_mode(selection)), selection.get(views.examples.FIELD))


def metadata(model_args, data, task, kind, identity, selection):
    configuration = encoding_configuration(model_args, data, task, kind, identity, selection)
    return dict(configuration=configuration, fingerprint=views.digest(configuration))


def artifact_dirs(model_args, data, training, selection):
    from qwen_vl_pipeline import artifact_dirs as base_dirs
    from llava_resolution import artifact_dir
    from dense_representation import mode_path, enabled, original_path
    bases = base_dirs(model_args, data, training)
    leaf = views.artifact_view_name(selection["views_fingerprint"], _view_prompt_type(training.task_type, data))
    view_position_mode = normalize_view_position_mode(
        getattr(model_args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    if (view_position_mode != DEFAULT_VIEW_POSITION_MODE
            and llava_family_from_path(getattr(model_args, "model_name_or_path", None)) is not None):
        leaf += "_viewpos_restart"
    if enabled(model_args):
        bases = [original_path(path) for path in bases]
        if full_prompt.enabled(model_args) and getattr(data,"llava_image_mode","anyres") == "base":
            bases = [path.with_name(path.name.removesuffix("_llava_base")) for path in bases]
    stc_config = stc.configuration(model_args)
    lens_config = lens.configuration(model_args)
    repeat_config = None
    if getattr(model_args, "single_view_repeat_selected_count", False):
        from single_view_repeat import configuration as repeat_configuration
        repeat_config = repeat_configuration(model_args, data, training.task_type, selection)
    def repeat_path(path):
        if repeat_config is None:
            return path
        from single_view_repeat import mark_path
        return mark_path(path, repeat_config)
    return [mode_path(artifact_dir(lens.mark_path(stc.mark_path(option_shuffle.mark_path(repeat_path(path / "adaptive_views" / leaf), selection.get(option_shuffle.FIELD)), stc_config), lens_config),
                                  getattr(data, "llava_image_mode", "anyres")), enabled(model_args), prompt_constraints.enabled(model_args), full_prompt.enabled(model_args))
            for path in bases]


def make_args(model_args, data, training, options):
    api = pipeline_module()
    task, kind = training.task_type, training.encode_type
    query = "image" if kind == "text" else "text"
    if task == "tbpr":
        query = "text"
    elif task == "t2it":
        query = "text"
    elif task == "it2t":
        query = "image"
    args = api._parser().parse_args(["--dataset-name", data.dataset_name, "--task-type", task, "--query-type", query])
    args.adaptive_views = True
    args.retrieval_eol_type = model_args.eol_type
    view_position_mode = normalize_view_position_mode(
        getattr(model_args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    if (view_position_mode != DEFAULT_VIEW_POSITION_MODE
            and llava_family_from_path(getattr(model_args, "model_name_or_path", None)) is not None):
        args.view_position_mode = view_position_mode
    args.single_view_repeat_selected_count = getattr(model_args, "single_view_repeat_selected_count", False)
    stc.copy_options(model_args, args, dtype=getattr(model_args, "stc_dtype", "float16"))
    lens.copy_options(model_args, args, dtype=getattr(model_args, "lens_dtype", "float16"), data=data)
    args.use_freeret_dense = getattr(model_args, "use_freeret_dense", False)
    args.use_freeret_full_prompt = getattr(model_args, "use_freeret_full_prompt", False)
    args.use_freeret_prompt_constraints = getattr(model_args, "use_freeret_prompt_constraints", False)
    args.data_root = options.adaptive_data_root
    args.retrieval_model_name_or_path = model_args.model_name_or_path
    args.retrieval_lora_model_path = model_args.lora_model_path if getattr(model_args, "lora", False) else None
    args.retrieval_dtype = "bfloat16" if training.bf16 else "float16" if training.fp16 else "float32"
    args.retrieval_device_map = "none"
    args.retrieval_reps_loc = data.reps_loc
    args.retrieval_batch_size = data.per_device_batch_size
    args.retrieval_qwen_min_pixels = getattr(data, "qwen_min_pixels", 0)
    args.retrieval_qwen_max_pixels = getattr(data, "qwen_max_pixels", 0)
    args.retrieval_llava_image_mode = getattr(data, "llava_image_mode", "anyres")
    for name in ("dataset_split", "prompt_type", "random_view_seed", "sparse_length", "text_sparse_length",
                 "image_sparse_length", "num_expended_tokens", "sparse_value_type", "sparse_lower_or_upper",
                 "sparse_value_mean", "is_filtered", "tbpr_type", "cir_type"):
        setattr(args, name, getattr(data, name))
    return args


def source_pools(args, api, selection_modality="both"):
    from qwen_vl_pipeline import dataset_records
    active = views.enabled_modalities(selection_modality)
    dataset = api.build_dataset(args)
    if args.task_type in {"ir", "tbpr"}:
        text_records = ([dict(id=f"text:{key}", text=api._plain_text(value)) for key, value in dataset.text_dict.items()]
                        if "text" in active else [])
        image_records = dataset_records(dataset, args.task_type, "image") if "image" in active else []
    else:
        query = dataset_records(dataset, args.task_type, "query")
        corpus = dataset_records(dataset, args.task_type, "corpus")
        all_records = [dict(record, id=f"{role}:{record['id']}") for role, records in (("query", query), ("corpus", corpus)) for record in records]
        if prompt_constraints.active(args):
            for record in all_records:
                record["_freeret_role"] = "query" if record["id"].startswith("query:") else "target"
        text_records = ([dict(id=record["id"], text=api._plain_text(record["text"]),
                              **({"_freeret_role": record["_freeret_role"]} if "_freeret_role" in record else {}))
                         for record in all_records if record.get("text")] if "text" in active else [])
        image_records = [record for record in all_records if record.get("image") is not None] if "image" in active else []
    # Preserve source IDs and stable input ordering. Text duplicates do not get
    # extra votes simply because several records repeat the same sentence.
    unique_texts = {}
    for record in sorted(text_records, key=lambda record: str(record["id"])):
        if record["text"].strip():
            unique_texts.setdefault(record["text"], record)
    unique_images = {}
    for record in sorted(image_records, key=lambda record: str(record["id"])):
        image = record["image"]
        key = ("path", str(image)) if isinstance(image, (str, Path)) else ("id", str(record["id"]))
        unique_images.setdefault(key, dict(id=str(record["id"]), image=image,
            **({"_freeret_role": record["_freeret_role"]} if "_freeret_role" in record else {})))
    for name, pool in (("text", unique_texts), ("image", unique_images)):
        if name in active and not pool:
            raise ValueError(f"Adaptive view selection requires a nonempty {name} sample pool")
    return list(unique_texts.values()), list(unique_images.values())


def _selection_image_identity(source, record_id):
    if isinstance(source, dict):
        source = source.get("bytes") or source.get("path")
    if isinstance(source, (bytes, bytearray, memoryview)):
        return {"sha256": hashlib.sha256(source).hexdigest()}
    if isinstance(source, (str, Path)) and source:
        return {"path": str(Path(source).resolve())}
    return {"id": str(record_id)}


def selection_source_pools(args, api, selection_modality="both", *, sampling_policy="legacy"):
    """Return source pools, effective modality and a stable corpus fingerprint."""
    from qwen_vl_pipeline import dataset_records

    policy = views.resolve_sampling_policy(sampling_policy)
    if policy == "legacy":
        mode = views.resolve_modality(selection_modality)
        texts, images = source_pools(args, api, mode)
        return texts, images, mode, None
    if args.task_type == "cir":
        raise ValueError(
            "Corpus-only view-selection sampling does not support CIR/Fashion-IQ; "
            "choose legacy sampling or run view selection with a supported task"
        )

    dataset = api.build_dataset(args)
    text_records, image_records = [], []
    if args.task_type == "ir":
        # Corpus-only IR selection uses the modality opposite the query:
        # image->text uses corpus text and text->image uses corpus images.
        if args.query_type == "image":
            text_records = [
                dict(id=f"text:{key}", text=api._plain_text(value))
                for key, value in dataset.text_dict.items()
            ]
        elif args.query_type == "text":
            image_records = dataset_records(
                dataset, args.task_type, "image",
            )
        else:
            raise ValueError(
                "Corpus-only IR view selection requires query_type "
                "'image' or 'text'"
            )
    elif args.task_type == "tbpr":
        image_records = dataset_records(dataset, args.task_type, "image")
    else:
        corpus_records = dataset_records(dataset, args.task_type, "corpus")
        for record in corpus_records:
            item = dict(record)
            if prompt_constraints.active(args):
                item["_freeret_role"] = "target"
            if item.get("text"):
                text_records.append(item)
            if item.get("image") is not None:
                image_records.append(item)

    unique_texts = {}
    for record in sorted(text_records, key=lambda row: str(row["id"])):
        text = api._plain_text(record.get("text", ""))
        if text.strip():
            unique_texts.setdefault(text, dict(record, text=text))
    unique_images = {}
    for record in sorted(image_records, key=lambda row: str(row["id"])):
        image = record["image"]
        key = (
            ("path", str(Path(image).resolve()))
            if isinstance(image, (str, Path))
            else ("id", str(record["id"]))
        )
        unique_images.setdefault(key, dict(record))

    texts = list(unique_texts.values())
    images = list(unique_images.values())
    modalities = tuple(
        name for name, pool in (("text", texts), ("image", images)) if pool
    )
    if not modalities:
        raise ValueError(
            f"Corpus-only view selection found no usable text or image content for {args.dataset_name}"
        )
    mode = modalities[0] if len(modalities) == 1 else "both"
    fingerprint = views.digest({
        "task_type": args.task_type,
        "query_type": args.query_type,
        "dataset": args.dataset_name,
        "split": args.dataset_split,
        "texts": [(row["id"], row["text"]) for row in texts],
        "images": [
            (row["id"], _selection_image_identity(row["image"], row["id"]))
            for row in images
        ],
    })
    return texts, images, mode, fingerprint


def root_action(rank, action):
    packet = [None]
    if rank == 0:
        try:
            packet[0] = dict(value=action(), error=None)
        except Exception as exc:
            packet[0] = dict(value=None, error=f"{type(exc).__name__}: {exc}")
    if dist.is_initialized():
        dist.broadcast_object_list(packet, src=0)
    if packet[0]["error"]:
        raise ValueError(packet[0]["error"])
    return packet[0]["value"]


def prepare_outputs(roots):
    roots = [path.resolve() for path in roots]
    dense, sparse = roots
    collection = sparse / "collection"
    indexes = [sparse / "index", collection / "index"]
    files = [*(dense.glob("corpus_*.pkl")), *(collection.glob("corpus_*.jsonl")),
             dense / views.MANIFEST, sparse / views.MANIFEST]
    for path in [*files, collection, *indexes]:
        if path.resolve() != path:
            raise ValueError(f"Refusing linked adaptive artifact: {path}")
        if path in files and path.exists() and not path.is_file():
            raise ValueError(f"Expected an adaptive artifact file: {path}")
        if path not in files and path.exists() and not path.is_dir():
            raise ValueError(f"Expected an adaptive artifact directory: {path}")
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
    for path in files:
        path.unlink(missing_ok=True)
    for path in indexes:
        if path.exists():
            # Checked absolute targets are inside this explicit adaptive leaf;
            # backups are always outside collection's indexer input directory.
            path.rename(sparse / f"index.stale_{uuid4().hex}")
    collection.mkdir(exist_ok=True)


def worker_errors(error):
    errors = [error]
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    if any(errors):
        raise ValueError("Adaptive corpus encoding failed: " + "; ".join(
            f"rank {rank}: {message}" for rank, message in enumerate(errors) if message))


def write_shard(encoder, records, data, roots, rank):
    with sparse_print_log(encoder, rank):
        dense_parts, identifiers = [], []
        from tqdm import tqdm
        with (roots[1] / "collection" / f"corpus_{rank}.jsonl").open("w", encoding="utf-8") as stream:
            for start in tqdm(range(0, len(records), data.per_device_batch_size), desc="Adaptive corpus encoding"):
                batch = records[start:start + data.per_device_batch_size]
                logits, dense = encoder.encode(batch)
                vectors = sparse_vectors(encoder, batch, logits)
                dense_parts.append(dense.float().cpu().numpy())
                identifiers.extend(str(record["id"]) for record in batch)
                for record, vector in zip(batch, vectors):
                    stream.write(json.dumps(dict(id=str(record["id"]), contents="", vector=vector), ensure_ascii=False) + "\n")
        hidden_size = getattr(encoder.model.config, "text_config", encoder.model.config).hidden_size
        dense = np.concatenate(dense_parts) if dense_parts else np.empty((0, hidden_size), dtype="float32")
        with (roots[0] / f"corpus_{rank}.pkl").open("wb") as stream:
            pickle.dump((dense, identifiers), stream)


def run_encode(model_args, data, training, options, *, selection_strategy=None):
    from qwen_vl_pipeline import init_process
    if getattr(model_args, "single_view_repeat_selected_count", False):
        from single_view_repeat import validate
        validate(model_args, data, training.task_type)
        for name in ("view_overlap_selection", "use_stc_sparse", "use_lens_sparse"):
            if getattr(options, name, False):
                raise ValueError(f"Single-view repetition is incompatible with {name}")
    print_top_k = getattr(options, "print_sparse_top_k", 10)
    print_format = getattr(options, "print_sparse_format", "json")
    print_timing = getattr(options, "print_sparse_timing", "immediate")
    print_sample_id = getattr(options, "print_sparse_sample_id", None)
    print_log_dir = getattr(options, "print_sparse_log_dir", None)
    validate_sparse_print(data, print_top_k, print_format=print_format, print_timing=print_timing,
                          lens_mode=lens.enabled(options) or lens.enabled(model_args))
    lens.validate(options)
    if lens.enabled(options):
        if selection_strategy is not None:
            raise ValueError("LENS sparse encoding does not support overlap strategies")
        lens.copy_options(options, model_args,
            dtype="bfloat16" if training.bf16 else "float16" if training.fp16 else "float32",
            root=Path(data.sparse_output_dir) / "lens_heads", data=data)
        lens.load(model_args)
    stc.validate(options)
    if stc.enabled(options):
        if selection_strategy is not None:
            raise ValueError("STC sparse encoding does not support overlap strategies")
        stc.copy_options(options, model_args,
                         dtype="bfloat16" if training.bf16 else "float16" if training.fp16 else "float32",
                         root=Path(data.sparse_output_dir) / "stc_vocab")
        # Bash precomputes before launching NCCL; direct Python calls need the same cache.
        stc.load(model_args)
    mass_mode = probability_mass.enabled(options)
    if mass_mode:
        if selection_strategy is not None:
            raise ValueError("Cumulative probability selection cannot be combined with an overlap strategy")
        selection_strategy = probability_mass.ProbabilityMassStrategy(options, model_args, data, training.task_type)
    if training.task_type not in {"ir", "tbpr", "t2it", "it2t"}:
        raise ValueError("Adaptive views support ITR/ir, TBPR, t2it and it2t only")
    validate_encoding_method(model_args.eol_type, model_args.calculate_type, data.sparse_manual, training.task_type)
    if (getattr(model_args, "use_output_embedding_cluster", False)
            or getattr(data, "sparse_type", "single") != "single"
            or getattr(data, "sparse_logits_multiply_view_count", False)):
        raise ValueError("Adaptive views require single sparse representations without output clustering or x5 ablation")
    if data.sparse_value_type not in {"replace", "sum", "max"} or data.sparse_lower_or_upper not in {"lower", "upper"}:
        raise ValueError("Unsupported adaptive sparse aggregation or letter-case policy")
    if data.reps_loc not in {"before_pad", "after_pad"} or data.num_expended_tokens < 0:
        raise ValueError("Invalid adaptive representation location or expansion count")
    if getattr(data, "encode_is_query", False) or any(getattr(data, name, False) for name in (
            "use_generated_validation_data", "use_few_shot_examples", "use_source_dataset_subset", "prompt_generation")):
        raise ValueError("Adaptive encode selects views from original datasets and encodes corpus artifacts only")
    kinds = {"ir": {"image", "text"}, "tbpr": {"image", "text"}, "t2it": {"corpus"}, "it2t": {"corpus"}}
    if training.encode_type not in kinds[training.task_type]:
        raise ValueError(f"Invalid adaptive corpus encode_type={training.encode_type}")
    if min(data.per_device_batch_size, data.sparse_length, data.text_sparse_length, data.image_sparse_length) < 1:
        raise ValueError("Encoding batch/sparse lengths must be positive")
    views.validate_prefix_model(model_args.model_name_or_path, prefix_tokens=getattr(options, "view_selection_prefix_tokens", False),
                                token_variants=getattr(options, "view_selection_token_variants", False))
    requested_sampling_policy = views.requested_sampling_policy(
        getattr(options, "view_selection_sampling_policy", None),
        use_environment=True,
    )
    requested_mode = options.view_selection_modality
    views.resolve_modality(requested_mode)
    views.examples.validate_options(options)
    requested_pmi = getattr(options, "view_selection_pmi", None)
    views.resolve_pmi(requested_pmi)
    requested_prior_mode = getattr(options, "view_pmi_prior_prompt_mode", None)
    views.resolve_pmi_prior_prompt_mode(requested_prior_mode, pmi=requested_pmi)
    candidate_mode = views.options_pool_mode(options)
    pool = views.view_pool(candidate_mode)
    rank, world, device = init_process()
    if option_shuffle.enabled(options):
        options.view_selection_shuffle_run_id = root_action(rank, lambda: option_shuffle.validate_run_id(
            options.view_selection_shuffle_run_id) if options.view_selection_shuffle_run_id else option_shuffle.new_run_id())
        training.output_dir = str(option_shuffle.mark_path(training.output_dir, {"run_id":options.view_selection_shuffle_run_id}))
    explicit_path = Path(options.view_selection_file).expanduser() if options.view_selection_file else None
    probability_source_path = explicit_path if mass_mode and explicit_path is not None and explicit_path.is_file() else None
    def existing_selection():
        if explicit_path is not None and explicit_path.exists():
            if option_shuffle.enabled(options):
                raise ValueError("Shuffled encoding starts a new experiment; omit --view_selection_file or choose a nonexistent file")
            if not explicit_path.is_file():
                raise ValueError(f"Expected a view selection file: {explicit_path}")
            selection = views.load_selection(explicit_path, dataset=data.dataset_name,
                                             selection_modality=requested_mode, view_selection_pmi=requested_pmi, view_pmi_prior_prompt_mode=requested_prior_mode,
                                             view_selection_sampling_policy=requested_sampling_policy,
                                             view_selection_hierarchical=candidate_mode is not None,
                                             view_example_mode=options.view_example_mode,
                                              view_example_max_tokens=options.view_example_max_tokens,
                                              view_probability_mass_include_crossing=getattr(
                                                  options, "view_probability_mass_include_crossing", False,
                                              ),
                                              allow_legacy_probability_mass_source=mass_mode, view_selection_token_variants=getattr(options, "view_selection_token_variants", False), view_selection_prefix_tokens=getattr(options, "view_selection_prefix_tokens", False))
            if mass_mode:
                if options.view_selection_split and options.view_selection_split != selection.get("selection_split"):
                    raise ValueError("Probability source split differs from VIEW_SELECTION_SPLIT")
                selection = probability_mass.derive(
                    selection,
                    options.view_probability_mass_threshold,
                    getattr(options, "view_probability_mass_include_crossing", False),
                )
            else:
                probability_mass.validate_requested(selection, False)
            if selection.get(option_shuffle.FIELD) is not None:
                raise ValueError("A shuffled selection file requires shuffled encoding; choose a new file for a new shuffled experiment")
            if selection_strategy is not None:
                selection_strategy.validate(selection, inherit=True)
            return selection
        return None
    # Inherit an explicitly reused file's mode and reject conflicts before loading weights.
    preselected = root_action(rank, existing_selection) if explicit_path is not None else None
    if probability_source_path is not None:
        # Existing explicit JSONs are immutable probability sources in this mode.
        explicit_path = None
    mode = preselected["selection_modality"] if preselected is not None else views.resolve_modality(requested_mode)
    options.view_selection_sampling_policy = views.resolve_sampling_policy(
        requested_sampling_policy, selection=preselected
    )
    pmi = views.resolve_pmi(requested_pmi, selection=preselected)
    options.view_pmi_prior_prompt_mode = views.resolve_pmi_prior_prompt_mode(requested_prior_mode, selection=preselected, pmi=pmi)
    api = pipeline_module()
    args = make_args(model_args, data, training, options)
    args.retrieval_device = str(device)
    context = api.DistributedContext(rank, device.index or 0, world)
    runtime, error = None, None
    try:
        runtime = api._load_retrieval_runtime(args, context)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        worker_errors(error)
        configure_processor(runtime.encoder.config, runtime.processor, data.reps_loc)
        identity = views.model_identity(model_args.model_name_or_path, runtime.encoder.config, runtime.processor,
                                        dtype=args.retrieval_dtype, lora=args.retrieval_lora_model_path)
        validate_encoding_method(model_args.eol_type, model_args.calculate_type, data.sparse_manual,
                                 training.task_type, family=identity["family"])
        source_split = options.view_selection_split or data.dataset_split
        if mass_mode and preselected is not None:
            source_split = preselected["selection_split"]
        preloaded_source = None
        source_fingerprint = None
        if preselected is None and options.view_selection_sampling_policy != "legacy":
            selection_args = copy.deepcopy(args)
            selection_args.dataset_split = source_split
            texts, images, mode, source_fingerprint = selection_source_pools(
                selection_args,
                api,
                requested_mode,
                sampling_policy=options.view_selection_sampling_policy,
            )
            options.view_selection_modality = mode
            options.view_selection_source_fingerprint = source_fingerprint
            preloaded_source = (texts, images)
        if preselected is not None and options.view_selection_sampling_policy != "legacy":
            options.view_selection_source_fingerprint = preselected["sampling"].get(
                "source_corpus_fingerprint"
            )
            sampling = views.selection_sampling(
                options, mode, model_config=runtime.encoder.config,
            )
            views.require_equal(preselected["sampling"], sampling, "View selection sampling")
        else:
            sampling = (
                views.selection_sampling(options, mode, model_config=runtime.encoder.config)
                if preselected is None else preselected["sampling"]
            )
        if preselected is not None and options.view_selection_sampling_policy == "legacy":
            views.require_equal(dict(examples=preselected.get(views.examples.FIELD)),
                                dict(examples=views.examples.configuration(options, runtime.encoder.config)), "View-example configuration")
        shuffle = option_shuffle.for_options(options,identity,data.dataset_name,pool)
        selection_key = views.selection_cache_key(
            identity, data.dataset_name, source_split, mode, sampling, args.data_root, pmi=pmi, prior_prompt_mode=options.view_pmi_prior_prompt_mode,
            strategy=selection_strategy.configuration if selection_strategy is not None else None, shuffle=shuffle,
            pool_mode=candidate_mode, token_variants=getattr(options, "view_selection_token_variants", False),
            prefix_tokens=getattr(options, "view_selection_prefix_tokens", False),
            source_fingerprint=source_fingerprint,
            retrieval_query_type=(
                args.query_type if getattr(args, "task_type", None) == "ir" else None
            ))
        selection_path = explicit_path if explicit_path is not None else (
            views.selection_cache_path(data.sparse_output_dir, model_args.model_name_or_path,
                                       data.dataset_name, selection_key))
        def select():
            if preselected is not None:
                views.require_equal(preselected["model"], identity, "View selection model/processor")
                if probability_source_path is not None:
                    if selection_path.exists():
                        cached = views.load_selection(
                            selection_path, identity=identity, dataset=data.dataset_name,
                            view_selection_sampling_policy=options.view_selection_sampling_policy,
                            view_selection_token_variants=getattr(options, "view_selection_token_variants", False),
                            view_selection_prefix_tokens=getattr(options, "view_selection_prefix_tokens", False),
                        )
                        views.require_equal(dict(fingerprint=cached["fingerprint"]),
                                            dict(fingerprint=preselected["fingerprint"]), "Derived selection cache")
                    else:
                        views.atomic_json(selection_path, preselected)
                        views.atomic_json(selection_path.with_name("view_pool.json"), preselected["pool"])
                        if shuffle is not None:
                            views.atomic_json(selection_path.with_name("option_mapping.json"), shuffle)
                    views.atomic_json(selection_path.with_name("view_selection_diagnostics.json"), dict(
                        source_file=str(probability_source_path), configuration=preselected[probability_mass.FIELD],
                        ranking=preselected["probability_mass_ranking"], selected_count=preselected["selected_count"],
                        selected_probability_mass=preselected["selected_probability_mass"],
                        minimum_one_fallback=preselected["minimum_one_fallback"]))
                views.log_selection(preselected, selection_path, reused=True)
                if selection_strategy is not None:
                    selection_strategy.report(preselected, reused=True)
                return preselected
            if selection_path.is_file():
                selection = views.load_selection(selection_path, identity=identity, dataset=data.dataset_name,
                                                 selection_modality=mode, view_selection_pmi=pmi, view_pmi_prior_prompt_mode=options.view_pmi_prior_prompt_mode,
                                                 view_selection_sampling_policy=options.view_selection_sampling_policy,
                                                 view_selection_hierarchical=candidate_mode is not None,
                                                 view_example_mode=options.view_example_mode,
                                                 view_example_max_tokens=options.view_example_max_tokens, view_selection_token_variants=getattr(options, "view_selection_token_variants", False), view_selection_prefix_tokens=getattr(options, "view_selection_prefix_tokens", False))
                views.require_equal(selection["sampling"], sampling, "Selection sampling")
                if selection.get(option_shuffle.FIELD) != shuffle:
                    raise ValueError("Selection cache belongs to a different option shuffle experiment")
                if selection_strategy is not None:
                    selection_strategy.validate(selection)
                views.log_selection(selection, selection_path, reused=True)
                if selection_strategy is not None:
                    selection_strategy.report(selection, reused=True)
                return selection
            selection_args = copy.deepcopy(args)
            selection_args.dataset_split = source_split
            if shuffle is not None:
                mapping_path = selection_path.with_name("option_mapping.json")
                if mapping_path.exists() and json.loads(mapping_path.read_text(encoding="utf-8")) != shuffle:
                    raise ValueError(f"Refusing to overwrite a different option mapping: {mapping_path}")
                views.atomic_json(mapping_path,shuffle)
            if preloaded_source is None:
                texts, images = source_pools(selection_args, api, mode)
            else:
                texts, images = preloaded_source
            if selection_strategy is None:
                selection = views.choose_views(runtime.encoder, runtime.processor, identity, data.dataset_name,
                                               source_split, texts, images, options)
            else:
                selection = selection_strategy.choose(
                    runtime.encoder, runtime.processor, identity, data.dataset_name, source_split, texts, images,
                    options, report_path=selection_path.with_name("view_selection_diagnostics.json"))
            views.atomic_json(selection_path, selection)
            views.atomic_json(selection_path.with_name("view_pool.json"), selection["pool"])
            views.log_selection(selection, selection_path)
            return selection
        selection = root_action(rank, select)
        if stc.enabled(model_args) and views.is_overlap_selection(selection):
            raise ValueError("STC does not support an overlap view selection file")
        if lens.enabled(model_args) and views.is_overlap_selection(selection):
            raise ValueError("LENS does not support an overlap view selection file")
        all_records = collect_encoding_records(
            api, args, training.task_type, training.encode_type,
            prompt_constraints_mode=prompt_constraints.enabled(model_args),
            print_sparse=getattr(data, "print_sparse", False), print_sparse_sample_id=print_sample_id)
        roots = artifact_dirs(model_args, data, training, selection)
        root_action(rank, lambda: prepare_outputs(roots))
        error = None
        try:
            encoder = AdaptiveEncoder(runtime.encoder, runtime.processor, model_args, data, training.task_type, selection,
                                      print_sparse_top_k=print_top_k, print_sparse_format=print_format,
                                      print_sparse_sample_id=print_sample_id, print_sparse_log_dir=print_log_dir,
                                      print_sparse_timing=print_timing)
            records = all_records[rank::world]
            expected = metadata(model_args, data, training.task_type, training.encode_type, identity, selection)
            write_shard(encoder, records, data, roots, rank)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        worker_errors(error)
        if dist.is_initialized():
            dist.barrier()
        def complete():
            completion = dict(expected, num_shards=world, selection_file=str(selection_path.resolve()),
                              selection_fingerprint=selection["fingerprint"], examples=encoder.last_prompts[:1])
            for root in roots:
                if stc.enabled(model_args):
                    stc.publish_bundle(root, encoder.stc_encoder.vocabulary)
                if lens.enabled(model_args):
                    lens.publish_bundle(root, encoder.lens_encoder.head)
                views.atomic_json(root / views.MANIFEST, completion)
                from dense_representation import write_manifest, enabled
                write_manifest(root, enabled(model_args), prompt_constraints.enabled(model_args), full_prompt.enabled(model_args))
            if enabled(model_args):
                from dense_representation import reuse_sparse_index
                reuse_sparse_index(roots[1], manifest_name=views.MANIFEST)
            print("View selection:", selection_path.resolve())
            print("View selection mode:", selection["selection_modality"])
            print("Selected views:", [(row["label"], row["aspect"]) for row in selection["selected"]])
            print("Adaptive dense:", roots[0])
            print("Adaptive sparse:", roots[1])
            if lens.enabled(model_args):
                print("LENS head:", encoder.lens_encoder.head.directory)
                print("LENS dimensions:", encoder.lens_encoder.head.manifest["cluster_count"])
                print("LENS head fingerprint:", encoder.lens_encoder.head.fingerprint)
            if stc.enabled(model_args):
                print("STC vocabulary:", encoder.stc_encoder.vocabulary.directory)
                print("STC dimensions:", encoder.stc_encoder.count)
                print("STC mapping fingerprint:", encoder.stc_encoder.vocabulary.fingerprint)
            print(f'Build index: python -B src/adaptive_views.py index --sparse-root "{roots[1]}"')
            if getattr(options, "adaptive_artifacts_file", None):
                from adaptive_artifacts import publish
                publish(options.adaptive_artifacts_file, roots, selection_path, expected, selection["fingerprint"])
        root_action(rank, complete)
        finish_sparse_print(encoder)
        return roots, selection
    finally:
        api._release_retrieval_runtime(runtime)


def _query_encoding_settings(args, api, selection, *, eol_type, calculate_type, sparse_manual):
    """Use the same locked-selection metadata for query caches and reuse validation."""
    probability_mass.validate_requested(selection, getattr(args, "view_probability_mass", None),
                                        getattr(args, "view_probability_mass_threshold", None),
                                        include_crossing=getattr(
                                            args, "view_probability_mass_include_crossing", None,
                                        ))
    settings = api._qwen_encoding_settings(args, eol_type, calculate_type, sparse_manual)
    view_position_mode = normalize_view_position_mode(
        getattr(args, "view_position_mode", DEFAULT_VIEW_POSITION_MODE)
    )
    if (view_position_mode != DEFAULT_VIEW_POSITION_MODE
            and llava_family_from_path(getattr(args, "retrieval_model_name_or_path", None)) is not None):
        settings["view_position_mode"] = view_position_mode
    view_prompt_type = _view_prompt_type(getattr(args, "task_type", None), args)
    if view_prompt_type is not None:
        settings["view_prompt_type"] = view_prompt_type
    if getattr(args, "single_view_repeat_selected_count", False):
        from single_view_repeat import selection_configuration, FIELD
        settings[FIELD] = selection_configuration(selection)
    if probability_mass.is_selection(selection):
        settings = probability_mass.add_metadata(settings, selection)
        settings["views_fingerprint"] = selection["views_fingerprint"]
    return settings


def encode_queries(args, runtime, api, *, eol_type, calculate_type, sparse_manual, progress_prefix,
                   requested_query_ids=None, timing=None):
    validate_encoding_method(eol_type, calculate_type, sparse_manual, args.task_type)
    configure_processor(runtime.encoder.config, runtime.processor, args.retrieval_reps_loc)
    identity = views.model_identity(args.retrieval_model_name_or_path, runtime.encoder.config, runtime.processor,
                                    dtype=args.retrieval_dtype, lora=args.retrieval_lora_model_path)
    selection = views.load_selection(
        args.view_selection_file,
        identity=identity,
        dataset=args.dataset_name,
        view_selection_sampling_policy=getattr(args, "view_selection_sampling_policy", None),
        view_selection_token_variants=getattr(args, "view_selection_token_variants", False),
        view_selection_prefix_tokens=getattr(args, "view_selection_prefix_tokens", False),
    )
    settings = _query_encoding_settings(args, api, selection, eol_type=eol_type,
                                       calculate_type=calculate_type, sparse_manual=sparse_manual)
    key = ("adaptive", views.digest(settings), tuple(requested_query_ids) if requested_query_ids is not None else None)
    if key in runtime.query_cache:
        return runtime.query_cache[key]
    model_args, data = api._retrieval_namespaces(args, eol_type=eol_type, calculate_type=calculate_type, sparse_manual=False)
    from qwen_vl_pipeline import corpus_kind
    expected = metadata(model_args, data, args.task_type, corpus_kind(args.task_type, args.query_type), identity, selection)
    expected["pipeline_settings"] = settings
    encoder = AdaptiveEncoder(runtime.encoder, runtime.processor, model_args, data, args.task_type, selection)
    dataset = api.build_dataset(args)
    records = api._qwen_query_records(args, api._select_query_records(api._query_records(args, dataset), requested_query_ids))
    ids, dense_parts, topics = [], [], {}
    with api._compute_scope(timing, "query_encoding", model=runtime.encoder, device=runtime.device):
        for start in api._progress(range(0, len(records), args.retrieval_batch_size), desc=f"{progress_prefix} adaptive queries", unit="batch"):
            batch = records[start:start + args.retrieval_batch_size]
            logits, dense = encoder.encode(batch)
            vectors = sparse_vectors(encoder, batch, logits)
            ids.extend(record["id"] for record in batch)
            dense_parts.append(dense.float().cpu().numpy())
            topics.update({record["id"]: api._vector_to_topic(vector) for record, vector in zip(batch, vectors)})
    if not dense_parts:
        raise ValueError("No adaptive queries to encode")
    expected["query_examples"] = encoder.last_prompts[:1]
    encoded = api.EncodedQueries(ids, np.concatenate(dense_parts), topics, expected)
    runtime.query_cache[key] = encoded
    return encoded


def validate_encoded(args, encoded, paths, api, *, eol_type, calculate_type, sparse_manual):
    if not encoded.query_ids:
        return
    expected = encoded.qwen_metadata
    if expected is None:
        raise ValueError("Missing adaptive query configuration")
    selection = views.load_selection(
        args.view_selection_file,
        dataset=args.dataset_name,
        view_selection_sampling_policy=getattr(args, "view_selection_sampling_policy", None),
        view_selection_token_variants=getattr(args, "view_selection_token_variants", False),
        view_selection_prefix_tokens=getattr(args, "view_selection_prefix_tokens", False),
    )
    settings = _query_encoding_settings(args, api, selection, eol_type=eol_type,
                                       calculate_type=calculate_type, sparse_manual=sparse_manual)
    views.require_equal(expected["pipeline_settings"], settings, "Adaptive query reuse")
    for path, dense in paths:
        actual = views.validate_artifact(path, expected)
        if dense and len(api._find_corpus_pickles(Path(path))) != actual["num_shards"]:
            raise ValueError("Adaptive dense shard count differs from its completion manifest")


def preflight(args, api, *, mark_output=True):
    """Validate candidate artifacts; only the main experiment marks the result path."""
    probability_mass.enabled(args)
    repeat_mode = bool(getattr(args, "single_view_repeat_selected_count", False))
    eol_type = getattr(args, "retrieval_eol_type", "disassembleeol_separate")
    validate_encoding_method(eol_type, "concat", False, args.task_type)
    if args.task_type not in {"ir", "tbpr", "t2it", "it2t"} or args.stage1_method != "sparse_concat":
        raise ValueError("Adaptive views require ITR/ir, TBPR or fused-modal sparse_concat retrieval")
    if args.sparse_logits_multiply_view_count:
        raise ValueError("Adaptive views do not support the x5 sparse ablation")
    stop_after_stage2 = getattr(args, "stop_after_stage2", False)
    run_inputs = ("stage1_run", "stage1_command", "stage2_run", "val_stage1_run")
    if not stop_after_stage2:
        run_inputs += ("ranker_run",)
    if any(getattr(args, key) for key in run_inputs):
        stages = "both retrieval stages" if stop_after_stage2 else "all three stages"
        raise ValueError(f"Adaptive mode executes {stages}; precomputed runs are supported with the mode disabled")
    if not args.view_selection_file:
        raise ValueError("--adaptive-views requires --view-selection-file from encode_adaptive_views.py")
    from stage2_retrieval_mode import method as stage2_method, artifact_paths as stage2_artifact_paths
    if (not args.stage1_sparse_index or not args.stage2_dense_index
            or (stage2_method(args) == "hybrid" and not args.stage2_sparse_index)):
        raise ValueError("Adaptive views require Stage-1 sparse and Stage-2 dense artifacts; hybrid also requires Stage-2 sparse")
    stc.bind_corpus(args)
    lens.bind_corpus(args)
    if not stop_after_stage2:
        if args.rerank_template == "relevant":
            args.rerank_template = "what_caption_generation"
        if args.rerank_template not in {"what_caption_generation", "query_relevant", "reverse_query_relevant"}:
            raise ValueError("Adaptive mode supports what_caption_generation, query_relevant or "
                             f"reverse_query_relevant reranking; received {args.rerank_template!r}")
        if args.rerank_template == "reverse_query_relevant" and args.task_type not in {"ir", "tbpr"}:
            raise ValueError("Adaptive reverse_query_relevant reranking supports IR and TBPR only; "
                             f"received task_type={args.task_type!r}")
        if args.rerank_template in {"query_relevant", "reverse_query_relevant"}:
            if args.rerank_type != "pointwise":
                raise ValueError(f"Adaptive {args.rerank_template} reranking requires --rerank-type pointwise")
            if args.modify_type != "no":
                raise ValueError(f"Adaptive {args.rerank_template} reranking requires --modify-type no")
            if getattr(args, "use_rerank_prior_cache", False):
                raise ValueError(f"Adaptive {args.rerank_template} reranking does not support --use-rerank-prior-cache")
    from qwen_vl_pipeline import corpus_kind
    identity = load_model_identity(args.retrieval_model_name_or_path, dtype=args.retrieval_dtype,
                                   min_pixels=args.retrieval_qwen_min_pixels, max_pixels=args.retrieval_qwen_max_pixels,
                                   reps_loc=args.retrieval_reps_loc,
                                   image_mode=getattr(args, "retrieval_llava_image_mode", "anyres"),
                                   lora=args.retrieval_lora_model_path)
    validate_encoding_method(eol_type, "concat", False, args.task_type, family=identity["family"])
    selection = views.load_selection(
        args.view_selection_file,
        identity=identity,
        dataset=args.dataset_name,
        view_selection_sampling_policy=getattr(args, "view_selection_sampling_policy", None),
        view_selection_token_variants=getattr(args, "view_selection_token_variants", False),
        view_selection_prefix_tokens=getattr(args, "view_selection_prefix_tokens", False),
    )
    if stc.enabled(args) and views.is_overlap_selection(selection):
        raise ValueError("STC does not support overlap selections")
    if lens.enabled(args) and views.is_overlap_selection(selection):
        raise ValueError("LENS does not support overlap selections")
    probability_mass.validate_requested(selection, getattr(args, "view_probability_mass", None),
                                        getattr(args, "view_probability_mass_threshold", None),
                                        include_crossing=getattr(
                                            args, "view_probability_mass_include_crossing", None,
                                        ))
    shuffle = selection.get(option_shuffle.FIELD)
    requested_run = getattr(args,"view_selection_run_id",None)
    if requested_run and (shuffle is None or shuffle["run_id"] != option_shuffle.validate_run_id(requested_run)):
        raise ValueError("Selection file does not belong to the requested VIEW_SELECTION_RUN_ID")
    if mark_output and not repeat_mode and stage2_method(args) == "dense" and args.output_dir is not None:
        from stage2_retrieval_mode import adaptive_output_path
        args.output_dir = str(adaptive_output_path(args.output_dir, selection))
    elif mark_output and not repeat_mode and shuffle is not None and args.output_dir is not None:
        args.output_dir = str(option_shuffle.mark_path(args.output_dir,shuffle))
    if mark_output and not repeat_mode and stage2_method(args) == "hybrid" and probability_mass.is_selection(selection) and args.output_dir is not None:
        args.output_dir = str(probability_mass.mark_output(args.output_dir, selection))
    model_args, data = api._retrieval_namespaces(args, eol_type=eol_type, calculate_type="concat", sparse_manual=False)
    expected = metadata(model_args, data, args.task_type, corpus_kind(args.task_type, args.query_type), identity, selection)
    if getattr(args, "single_view_repeat_selected_count", False):
        from single_view_repeat import mark_path, FIELD
        args.single_view_repeat_configuration = expected["configuration"][FIELD]
        if mark_output and args.output_dir is not None:
            from stage2_retrieval_mode import adaptive_output_path
            args.output_dir = str(adaptive_output_path(
                mark_path(args.output_dir, args.single_view_repeat_configuration), selection))
    if mark_output and stc.enabled(args) and args.output_dir is not None:
        args.output_dir = str(stc.mark_path(args.output_dir, expected["configuration"][stc.FIELD]))
    if mark_output and lens.enabled(args) and args.output_dir is not None:
        args.output_dir = str(lens.mark_path(args.output_dir, expected["configuration"][lens.FIELD]))
    for path, dense in [(args.stage1_sparse_index, False), *stage2_artifact_paths(args)]:
        actual = views.validate_artifact(path, expected)
        if dense:
            if len(api._find_corpus_pickles(Path(path))) != actual["num_shards"]:
                raise ValueError("Adaptive dense shard count mismatch")
        else:
            from qwen_vl_paths import resolve_sparse_index
            resolve_sparse_index(path)
    return selection
