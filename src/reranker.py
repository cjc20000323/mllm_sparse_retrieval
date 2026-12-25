from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Any, cast

import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

from rerank_batching import (
    RerankRequest, configure_rerank_processor, indexed_batches, last_valid_logits,
    mean_target_nll, move_batch, target_labels, target_token_log_probabilities,
    validate_rerank_batch_size,
)
from rerank_prior_cache import (
    DATASET_IMAGE_PRIOR_MODES, PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED,
    PRIOR_MODE_DATASET_IMAGE_ONLINE, PRIOR_MODE_TEXT_ONLY,
    DetailedPriorScore, aggregate_prior_log_probabilities, candidate_key,
    fingerprint, load_or_build_prior_cache, prior_metadata,
    save_detailed_prior_snapshot,
    validate_prior_cache_options, validate_rerank_prior_options,
)


def _is_main_process() -> bool:
    """Treat an uninitialized distributed runtime as a single rank-0 process."""
    return (
        not (dist.is_available() and dist.is_initialized())
        or dist.get_rank() == 0
    )


def _stage3_query_progress(items, progress_observer=None):
    if progress_observer is not None:
        return progress_observer.progress(
            items, total=len(items), total_items=len(items),
            item_count=lambda item: 1, progress_factory=tqdm,
            desc="[stage3] rerank queries (time estimate)", unit="query",
        )
    return tqdm(
        items,
        desc="[stage3] rerank queries",
        unit="query",
        dynamic_ncols=True,
    )


def _stage3_candidate_progress(items):
    return tqdm(
        items,
        desc="[stage3] candidate batches",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )


from template import (relevant_prompt, in_one_word_relevant_prompt, text_query_relevant_prompt, \
                      image_query_relevant_prompt, precise_caption_prompt, please_relevant_prompt,
                      old_text_query_relevant_prompt, \
                      old_image_query_relevant_prompt, origin_old_text_query_relevant_prompt,
                      origin_old_image_query_relevant_prompt, \
                      role_relevant_prompt, role_precise_caption_prompt, role_old_image_query_relevant_prompt, \
                      role_old_text_query_relevant_prompt, first_precise_caption_prompt, mistral_relevant_prompt, \
                      mistral_in_one_word_relevant_prompt, mistral_text_query_relevant_prompt,
                      mistral_image_query_relevant_prompt, \
                      mistral_precise_caption_prompt, mistral_please_relevant_prompt,
                      mistral_old_text_query_relevant_prompt, \
                      mistral_old_image_query_relevant_prompt, mistral_origin_old_text_query_relevant_prompt, \
                      mistral_origin_old_image_query_relevant_prompt, mistral_role_relevant_prompt,
                      mistral_role_precise_caption_prompt, \
                      mistral_role_old_text_query_relevant_prompt, mistral_role_old_image_query_relevant_prompt, \
                      mistral_first_precise_caption_prompt, mistral_query_generation_paradigm_prompt,
                      query_generation_paradigm_prompt, \
                      mistral_query_generation_paradigm_prompt_1, query_generation_paradigm_prompt_1, \
                      detailed_mistral_query_generation_paradigm_prompt, detailed_query_generation_paradigm_prompt, \
                      detailed_query_generation_paradigm_prompt_1, detailed_mistral_query_generation_paradigm_prompt_1, \
                      mistral_query_generation_paradigm_prompt_5, mistral_query_generation_paradigm_prompt_4, \
                      query_generation_paradigm_prompt_4, query_generation_paradigm_prompt_5,
                      query_generation_paradigm_prompt_2, \
                      query_generation_paradigm_prompt_3, mistral_query_generation_paradigm_prompt_2, \
                      mistral_query_generation_paradigm_prompt_3, query_generation_paradigm_prompt_6,
                      query_generation_paradigm_prompt_7, \
                      mistral_query_generation_paradigm_prompt_6, mistral_query_generation_paradigm_prompt_7, \
                      fashion_iq_query_relevant_prompt, fashion_iq_origin_old_query_relevant_prompt,
                      fashion_iq_relevant_prompt, \
                      fashion_iq_old_query_relevant_prompt, mistral_fashion_iq_relevant_prompt, \
                      mistral_fashion_iq_origin_old_query_relevant_prompt, mistral_fashion_iq_old_query_relevant_prompt, \
                      mistral_fashion_iq_query_relevant_prompt, mistral_person_retrieval_relevant_prompt, \
                      person_retrieval_relevant_prompt, mistral_person_retrieval_old_query_relevant_prompt, \
                      person_retrieval_old_query_relevant_prompt,
                      mistral_person_retrieval_origin_old_query_relevant_prompt, \
                      person_retrieval_origin_old_query_relevant_prompt, mistral_person_retrieval_query_relevant_prompt, \
                      person_retrieval_query_relevant_prompt, person_retrieval_query_generation_paradigm_prompt, \
                      person_retrieval_mistral_query_generation_paradigm_prompt,
                      person_retrieval_query_generation_paradigm_prompt_1, \
                      person_retrieval_mistral_query_generation_paradigm_prompt_1,
                      person_retrieval_query_generation_paradigm_prompt_2, \
                      person_retrieval_mistral_query_generation_paradigm_prompt_2,
                      mistral_fashion_iq_role_old_query_relevant_prompt, \
                      mistral_fashion_iq_role_relevant_prompt, mistral_fashion_iq_in_one_word_relevant_prompt, \
                      mistral_fashion_iq_please_relevant_prompt, mistral_origin_old_image_reverse_query_relevant_prompt, \
                      mistral_origin_old_text_reverse_query_relevant_prompt,
                      origin_old_image_reverse_query_relevant_prompt, \
                      origin_old_text_reverse_query_relevant_prompt, mistral_old_text_reverse_query_relevant_prompt, \
                      mistral_old_image_reverse_query_relevant_prompt, old_text_reverse_query_relevant_prompt, \
                      old_image_reverse_query_relevant_prompt, qwen2_5_relevant_prompt,
                      qwen2_5_old_text_query_relevant_prompt, \
                      qwen2_5_old_image_query_relevant_prompt, qwen2_5_text_query_relevant_prompt,
                      qwen2_5_image_query_relevant_prompt, \
                      qwen2_5_origin_old_text_query_relevant_prompt, qwen2_5_origin_old_image_query_relevant_prompt, \
                      qwen2_5_query_generation_paradigm_prompt_1, qwen3_query_generation_paradigm_prompt_1, \
                      qwen2_5_query_generation_paradigm_prompt, qwen3_query_generation_paradigm_prompt,
                      qwen3_relevant_prompt, \
                      qwen3_old_image_query_relevant_prompt, qwen3_old_text_query_relevant_prompt, \
                      qwen3_origin_old_image_query_relevant_prompt, qwen3_origin_old_text_query_relevant_prompt, \
                      qwen3_image_query_relevant_prompt, qwen3_text_query_relevant_prompt, qwen3_please_relevant_prompt, \
                      qwen3_in_one_word_relevant_prompt, qwen3_precise_caption_prompt, \
                      qwen3_origin_old_image_reverse_query_relevant_prompt,
                      qwen3_origin_old_text_reverse_query_relevant_prompt, \
                      qwen3_role_relevant_prompt, qwen3_role_precise_caption_prompt,
                      qwen3_role_old_image_query_relevant_prompt, \
                      qwen3_role_old_text_query_relevant_prompt, qwen3_first_precise_caption_prompt, \
                      qwen3_old_image_reverse_query_relevant_prompt, qwen3_old_text_reverse_query_relevant_prompt, \
                      qwen2_5_old_image_reverse_query_relevant_prompt, qwen2_5_old_text_reverse_query_relevant_prompt, \
                      qwen2_5_please_relevant_prompt, qwen2_5_in_one_word_relevant_prompt,
                      qwen2_5_precise_caption_prompt, \
                      qwen2_5_origin_old_image_reverse_query_relevant_prompt,
                      qwen2_5_origin_old_text_reverse_query_relevant_prompt, \
                      qwen2_5_role_relevant_prompt, qwen2_5_role_precise_caption_prompt,
                      qwen2_5_role_old_image_query_relevant_prompt, \
                      qwen2_5_role_old_text_query_relevant_prompt, qwen2_5_first_precise_caption_prompt, \
                      qwen3_person_retrieval_query_relevant_prompt, qwen3_person_retrieval_old_query_relevant_prompt, \
                      qwen3_person_retrieval_relevant_prompt, qwen3_person_retrieval_origin_old_query_relevant_prompt, \
                      person_retrieval_qwen3_query_generation_paradigm_prompt,
                      person_retrieval_qwen3_query_generation_paradigm_prompt_1, \
                      text_reverse_query_relevant_prompt, image_reverse_query_relevant_prompt,
                      mistral_text_reverse_query_relevant_prompt, \
                      mistral_image_reverse_query_relevant_prompt, person_retrieval_reverse_query_relevant_prompt, \
                      person_retrieval_reverse_old_query_relevant_prompt,
                      person_retrieval_reverse_origin_old_query_relevant_prompt, \
                      mistral_person_retrieval_reverse_old_query_relevant_prompt,
                      mistral_person_retrieval_reverse_query_relevant_prompt, \
                      mistral_person_retrieval_reverse_origin_old_query_relevant_prompt,
                      vicuna_query_generation_paradigm_prompt, \
                      vicuna_query_generation_paradigm_prompt_1,
                      person_retrieval_vicuna_query_generation_paradigm_prompt_1, \
                      person_retrieval_vicuna_query_generation_paradigm_prompt,
                      vicuna_person_retrieval_old_query_relevant_prompt, \
                      vicuna_person_retrieval_query_relevant_prompt,
                      vicuna_person_retrieval_origin_old_query_relevant_prompt, \
                      vicuna_person_retrieval_reverse_query_relevant_prompt, \
                      vicuna_person_retrieval_reverse_origin_old_query_relevant_prompt, \
                      vicuna_person_retrieval_reverse_old_query_relevant_prompt,
                      vicuna_old_image_reverse_query_relevant_prompt, \
                      vicuna_old_text_reverse_query_relevant_prompt, vicuna_old_image_query_relevant_prompt, \
                      vicuna_old_text_query_relevant_prompt, \
                      vicuna_origin_old_image_query_relevant_prompt, vicuna_origin_old_text_query_relevant_prompt, \
                      vicuna_text_query_relevant_prompt, \
                      vicuna_image_query_relevant_prompt, vicuna_image_reverse_query_relevant_prompt, \
                      vicuna_text_reverse_query_relevant_prompt, \
                      vicuna_origin_old_text_reverse_query_relevant_prompt,
                      vicuna_origin_old_image_reverse_query_relevant_prompt, \
                      vicuna_freeret_image_rerank_prompt, vicuna_freeret_text_rerank_prompt,
                      mistral_freeret_image_rerank_prompt, \
                      mistral_freeret_text_rerank_prompt, freeret_text_rerank_prompt, freeret_image_rerank_prompt, \
                      person_retrieval_llava_34b_query_generation_paradigm_prompt_1, \
                      person_retrieval_llava_34b_query_generation_paradigm_prompt, \
                      llava_34b_query_generation_paradigm_prompt, llava_34b_query_generation_paradigm_prompt_1, \
                      llava_34b_person_retrieval_query_relevant_prompt,
                      llava_34b_person_retrieval_reverse_query_relevant_prompt, \
                      llava_34b_text_query_relevant_prompt, llava_34b_image_query_relevant_prompt, \
                      llava_34b_text_reverse_query_relevant_prompt, \
                      llava_34b_image_reverse_query_relevant_prompt, t2it_retrieval_old_query_relevant_prompt, \
                      t2it_retrieval_query_relevant_prompt, t2it_retrieval_origin_old_query_relevant_prompt, \
                      mistral_t2it_retrieval_origin_old_query_relevant_prompt,
                      mistral_t2it_retrieval_old_query_relevant_prompt, \
                      mistral_t2it_retrieval_query_relevant_prompt, t2it_retrieval_query_generation_paradigm_prompt, \
                      t2it_retrieval_mistral_query_generation_paradigm_prompt,
                      t2it_retrieval_mistral_query_generation_paradigm_prompt_1, \
                      t2it_retrieval_query_generation_paradigm_prompt_1, it2t_retrieval_query_relevant_prompt, \
                      it2t_retrieval_old_query_relevant_prompt, it2t_retrieval_origin_old_query_relevant_prompt, \
                      mistral_it2t_retrieval_query_relevant_prompt, mistral_it2t_retrieval_old_query_relevant_prompt, \
                      mistral_it2t_retrieval_origin_old_query_relevant_prompt,
                      it2t_retrieval_query_generation_paradigm_prompt, \
                      it2t_retrieval_mistral_query_generation_paradigm_prompt,
                      it2t_retrieval_mistral_query_generation_paradigm_prompt_1, \
                      it2t_retrieval_query_generation_paradigm_prompt_1, lamra_2_text_relevant_prompt,
                      lamra_2_image_relevant_prompt,
                      it2t_retrieval_answer_relevant_prompt, mistral_it2t_retrieval_answer_relevant_prompt,
                      lamra_2_t2it_relevant_prompt, lamra_2_5_t2it_relevant_prompt, lamra_2_5_it2t_relevant_prompt,
                      lamra_2_it2t_relevant_prompt, lamra_2_5_image_relevant_prompt, lamra_2_5_text_relevant_prompt)
from io import BytesIO

flickr_length_dict = {3: 3, 4: 5, 5: 26, 6: 83, 7: 196, 8: 316, 9: 376, 10: 447, 11: 446, 12: 455, 13: 399, 14: 403,
                      15: 343, 16: 287, 17: 213, 18: 179, 19: 134, 20: 127, 21: 82, 22: 78, 23: 83, 24: 45, 25: 40,
                      26: 40, 27: 27, 28: 27, 29: 30, 30: 20, 31: 16, 32: 8, 33: 14, 34: 3, 35: 7, 36: 9, 37: 2,
                      38: 4, 39: 3, 40: 3, 41: 3, 42: 1, 43: 2, 44: 1, 45: 2, 46: 2, 47: 1, 48: 1, 52: 1, 54: 1,
                      56: 1, 57: 1, 58: 2, 64: 1, 85: 1}

coco_length_dict = {7: 2, 8: 691, 9: 2878, 10: 4461, 11: 4937, 12: 4122, 13: 2872, 14: 1815, 15: 1183, 16: 690,
                    17: 445, 18: 298, 19: 183, 20: 118, 21: 85, 22: 48, 23: 35, 24: 35, 25: 26, 26: 21, 27: 15,
                    28: 3, 29: 10, 30: 4, 31: 6, 32: 6, 33: 1, 34: 4, 36: 2, 37: 3, 39: 1, 42: 3, 45: 1, 47: 1,
                    49: 1, 50: 3, 54: 1}

flickr_length_list_20 = [(3, 4, 5), (6,), (7,), (8,), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,), (17,),
                         (18,), (19,),
                         (20,), (21,), (22,), (23,), (24,), (25,), (26,), (27,), (28,), (29,),
                         (30,), (
                             31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 52, 54, 56, 57, 58,
                             64, 85)]

flickr_length_list_30 = [(3, 4, 5), (6,), (7,), (8,), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,), (17,),
                         (18,), (19,),
                         (20,), (21,), (22,), (23,), (24,), (25,), (26,), (27, 28, 29),
                         (
                             30, 31),
                         (32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 52, 54, 56, 57,
                          58, 64, 85)]

flickr_length_list_100 = [(2, 3, 4), (5,), (6,), (7,), (8,), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,),
                          (17,), (18,), (19,),
                          (20,), (21,), (22,), (23,), (24,), (25,), (26,), (27,), (28,), (29,),
                          (30,), (31,), (32,), (33,), (34,), (35,), (36,), (37,), (38,), (39, 40), (41, 42, 43),
                          (44, 45, 46, 47),
                          (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 67, 68, 70, 71, 72, 73,
                           74, 77, 79, 85)]

coco_length_list_20 = [(7, 8), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,), (17,), (18,), (19,), (20,),
                       (21,), (22,), (23,), (24,), (25,), (26,),
                       (27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 39, 42, 45, 47, 49, 50, 54)]

coco_length_list_30 = [(7, 8), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,), (17,), (18,), (19,), (20,),
                       (21,), (22,), (23,), (24,),
                       (25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 39, 42, 45, 47, 49, 50, 54)]

coco_length_list_100 = [(2, 3, 4), (5,), (6,), (7,), (8,), (9,), (10,), (11,), (12,), (13,), (14,), (15,), (16,), (17,),
                        (18,), (19,),
                        (20,), (21,), (22,), (23,), (24,), (25,), (26,), (27,), (28,), (29,),
                        (30,), (31,), (32,), (33,), (34,), (35,), (36,), (37,), (38,), (39, 40), (41, 42, 43),
                        (44, 45, 46, 47),
                        (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 67, 68, 70, 71, 72, 73, 74,
                         77, 79, 85)]

path_prefix = '/root/autodl-tmp/'


class Reranker:

    def __init__(self, model, processor, data_name, query_type, text_map, img_filepath_map, img_path_map, vocab_dict,
                 dataset=None):
        self.model = model
        self.rerank_run = {}
        self.query_type = query_type
        self.text_map = text_map
        self.img_filepath_map = img_filepath_map
        self.img_path_map = img_path_map
        self.data_name = data_name
        self.processor = processor
        self.vocab_dict = vocab_dict
        self.dataset = dataset

    @staticmethod
    def _read_image(source):
        from image_utils import palette_safe_rgb

        if isinstance(source, Image.Image):
            return palette_safe_rgb(source)
        if isinstance(source, dict):
            if source.get('bytes') is not None:
                source = BytesIO(source['bytes'])
            else:
                source = source.get('path')
        elif isinstance(source, (bytes, bytearray, memoryview)):
            source = BytesIO(bytes(source))
        with Image.open(source) as image:
            return palette_safe_rgb(image).copy()

    def _ir_image_path(self, image_id):
        base = Path(path_prefix) / 'data' / self.data_name
        if self.img_filepath_map is not None:
            return base / self.img_filepath_map[image_id] / self.img_path_map[image_id]
        return base / 'flickr30k-images' / self.img_path_map[image_id]

    def _requests(self, query_id, candidate_ids, task_type, template, prompt_type, *, caption):
        """Construct lightweight requests; decode images only for the current batch."""
        if caption and task_type == 'cir':
            raise ValueError('CIR caption-generation reranking has no implemented scoring definition')
        if task_type == 'cir':
            reference_id, text_id = query_id.split('_', 1)
            reference = Path(path_prefix) / 'data' / self.data_name / 'images/images' / self.img_path_map[reference_id]
            query_text = self.dataset.get_text(text_id)
            dress = self.dataset.get_dress_type(reference_id)
            template = template.replace('{}', 'shirt' if dress == 'toptee' else dress)
        elif task_type == 'tbpr':
            query_text = self.text_map[query_id]
        elif task_type == 't2it':
            query_text = self.dataset.get_query(query_id)
        elif task_type == 'it2t':
            query = self.dataset.get_query(query_id)
            query_text, query_image = query['text'], query['image']
        elif self.query_type == 'image':
            query_image = self._ir_image_path(query_id)
        else:
            query_text = self.text_map[query_id]

        requests = []
        for candidate_id in candidate_ids:
            baseline_prefix = None
            if task_type == 'cir':
                candidate = Path(path_prefix) / 'data' / self.data_name / 'images/images' / f'{candidate_id}.png'
                images = (candidate, reference) if prompt_type == 'origin_old_relevant' else (reference, candidate)
                text = template.replace('<sent>', query_text)
                prefix = None
            elif task_type == 'tbpr':
                images = (Path(path_prefix) / 'data' / self.data_name / 'imgs' / self.img_path_map[candidate_id],)
                prefix = template if caption else None
                text = template + query_text if caption else template.replace('<sent>', query_text)
            elif task_type == 't2it':
                candidate = self.dataset.get_candidate(candidate_id)
                images = (candidate['image'],)
                if caption:
                    prefix = template.replace('<sent>', candidate['text'])
                    text = prefix + query_text
                else:
                    prefix = None
                    text = template.replace('<sent>', candidate['text'], 1).replace('<sent>', query_text, 1)
            elif task_type == 'it2t':
                candidate_text = self.dataset.get_candidate(candidate_id)
                images = (query_image,)
                if caption:
                    prefix = template.replace('<sent>', query_text)
                    text = prefix + candidate_text
                    # Preserve the existing modify_single text-only context.
                    baseline_prefix = template
                else:
                    prefix = None
                    text = template.replace('<sent>', query_text, 1).replace('<sent>', candidate_text, 1)
            elif self.query_type == 'image':
                candidate_text = self.text_map[candidate_id]
                images = (query_image,)
                prefix = template if caption else None
                text = template + candidate_text if caption else template.replace('<sent>', candidate_text)
                baseline_prefix = template if caption else None
            else:
                images = (self._ir_image_path(candidate_id),)
                prefix = template if caption else None
                text = template + query_text if caption else template.replace('<sent>', query_text)
            if caption and not text[len(prefix):].strip():
                raise ValueError(f'Empty caption target for candidate {candidate_id!r}')
            requests.append(RerankRequest(candidate_id, text, images, prefix, baseline_prefix))
        return requests

    def _batch_images(self, requests):
        cache = {}
        groups = []
        for request in requests:
            group = []
            for source in request.images:
                key = ('path', str(source)) if isinstance(source, (str, Path)) else ('object', id(source))
                if key not in cache:
                    cache[key] = self._read_image(source)
                group.append(cache[key])
            groups.append(group)
        return groups

    def _processor_batch(self, texts, image_groups, *, truncation=None):
        kwargs = dict(text=texts, padding=True, return_tensors='pt')
        if truncation is not None:
            kwargs['truncation'] = truncation
        if image_groups and any(image_groups):
            # Native LLaVA/Qwen processors consume images in placeholder order.
            # OneVision additionally requires explicit per-sample grouping.
            kwargs['images'] = image_groups if 'onevision' in type(self.processor).__name__.lower() else [
                image for images in image_groups for image in images
            ]
        inputs = self.processor(**kwargs)
        if 'input_ids' not in inputs or 'attention_mask' not in inputs:
            raise ValueError('Batch reranking requires processor input_ids and attention_mask')
        if len(inputs['input_ids']) != len(texts):
            raise ValueError('Processor lost the sample-to-image mapping while building a rerank batch')
        return inputs

    def _pointwise_scores(self, requests, prompt_type, log_likelihood):
        inputs = move_batch(self._processor_batch([item.text for item in requests], self._batch_images(requests)), self.model.device)
        output = self.model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
        logits = last_valid_logits(output.logits, inputs['attention_mask']).float()
        yes, no = ('A', 'B') if prompt_type == 'freeret' else ('Yes', 'No')
        from qwen_vl_prompts import is_native_qwen_model
        if is_native_qwen_model(self.model):
            encoded = [self.processor.tokenizer.encode(answer, add_special_tokens=False) for answer in (yes, no)]
            if any(len(ids) != 1 for ids in encoded):
                raise ValueError('Qwen pointwise scoring requires single-token Yes/No or A/B answers')
            answer_ids = [ids[0] for ids in encoded]
        else:
            answer_ids = [self.vocab_dict[yes], self.vocab_dict[no]]
        if log_likelihood:
            logits = logits.log_softmax(dim=-1)
        scores = logits[:, answer_ids].softmax(dim=-1)[:, 0]
        return scores.detach().cpu().tolist()

    def _caption_scores(self, requests, *, text_only=False, truncation=None):
        prefixes = [item.text_only_prefix if text_only else item.prefix for item in requests]
        texts = [prefix + item.text[len(item.prefix):] for prefix, item in zip(prefixes, requests)]
        groups = [] if text_only else self._batch_images(requests)
        inputs = self._processor_batch(texts, groups, truncation=truncation)
        prefix_inputs = self._processor_batch(prefixes, groups, truncation=truncation)
        labels = target_labels(inputs['input_ids'], inputs['attention_mask'], prefix_inputs['input_ids'], prefix_inputs['attention_mask'])
        del prefix_inputs
        inputs = move_batch(inputs, self.model.device)
        output = self.model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
        scores = mean_target_nll(output.logits, labels, inputs['attention_mask'])
        return scores.detach().cpu().tolist()

    def _caption_token_log_probabilities(self, requests, *, text_only=False, truncation=None):
        prefixes = [item.text_only_prefix if text_only else item.prefix for item in requests]
        texts = [prefix + item.text[len(item.prefix):] for prefix, item in zip(prefixes, requests)]
        groups = [] if text_only else self._batch_images(requests)
        inputs = self._processor_batch(texts, groups, truncation=truncation)
        prefix_inputs = self._processor_batch(prefixes, groups, truncation=truncation)
        labels = target_labels(
            inputs['input_ids'], inputs['attention_mask'],
            prefix_inputs['input_ids'], prefix_inputs['attention_mask'],
        )
        del prefix_inputs
        inputs = move_batch(inputs, self.model.device)
        output = self.model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
        row_log_probs, row_target_ids = target_token_log_probabilities(
            output.logits, labels, inputs['attention_mask'],
        )
        return (
            [values.detach().cpu() for values in row_log_probs],
            [values.detach().cpu() for values in row_target_ids],
        )

    @staticmethod
    def _prior_image_identity(source):
        if isinstance(source, dict):
            source = source.get("bytes") or source.get("path")
        if isinstance(source, (bytes, bytearray, memoryview)):
            payload = bytes(source)
            return {"kind": "bytes", "sha256": hashlib.sha256(payload).hexdigest()}
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Dataset-image prior example does not exist: {path}")
            return {
                "kind": "path",
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        if isinstance(source, Image.Image):
            digest = hashlib.sha256(source.tobytes()).hexdigest()
            return {
                "kind": "pil",
                "sha256": digest,
                "mode": source.mode,
                "size": list(source.size),
            }
        raise ValueError(
            "Dataset-image prior examples require image bytes, a file path or a PIL image"
        )

    @classmethod
    def _dataset_image_prior_manifest(cls, examples, task_type):
        manifest = []
        for example in examples:
            row = {
                "id": str(example["id"]),
                "image": cls._prior_image_identity(example["image"]),
            }
            if task_type == "it2t":
                text = example.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("it2t dataset-image prior examples require paired text")
                row["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            manifest.append(row)
        return manifest

    @staticmethod
    def _dataset_image_prior_prompt(template, example, task_type):
        if task_type == "it2t":
            text = example.get("text")
            if not isinstance(text, str) or not text.strip() or "<sent>" not in template:
                raise ValueError("it2t dataset-image prior requires a paired example text")
            return template.replace("<sent>", text)
        if "<sent>" in template:
            raise ValueError("Image-to-text dataset priors cannot use an unresolved sentence placeholder")
        return template

    def _dataset_image_prior_requests(self, candidate_id, candidate_text, template, examples, task_type):
        requests = []
        for example in examples:
            prefix = self._dataset_image_prior_prompt(template, example, task_type)
            requests.append(RerankRequest(
                candidate_id,
                prefix + candidate_text,
                (example["image"],),
                prefix,
            ))
        return requests

    def _dataset_image_prior_context_limit(self, requested_max_tokens):
        text_config = getattr(getattr(self.model, "config", None), "text_config",
                              getattr(self.model, "config", None))
        model_limit = getattr(text_config, "max_position_embeddings", None)
        if type(model_limit) is not int or model_limit < 2:
            raise ValueError(
                "Dataset-image reranking priors require max_position_embeddings"
            )
        tokenizer_limit = getattr(
            getattr(self.processor, "tokenizer", self.processor),
            "model_max_length",
            None,
        )
        if type(tokenizer_limit) is int and 1 < tokenizer_limit < model_limit:
            model_limit = tokenizer_limit
        if type(requested_max_tokens) is not int or requested_max_tokens < 0:
            raise ValueError("Rerank prior example max tokens must be nonnegative")
        return min(model_limit, requested_max_tokens) if requested_max_tokens else model_limit

    def _dataset_image_prior_examples_fit(
        self,
        examples,
        candidate_text,
        template,
        task_type,
        input_limit,
        batch_size=1,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Dataset-image prior fit batch size must be positive")
        requests = self._dataset_image_prior_requests(
            "__prior_probe__", candidate_text, template, examples, task_type,
        )
        for start in range(0, len(requests), batch_size):
            batch = requests[start:start + batch_size]
            inputs = self._processor_batch(
                [item.text for item in batch], self._batch_images(batch),
                truncation=False,
            )
            if int(inputs["input_ids"].shape[1]) > input_limit:
                return False
        return True

    def _dataset_image_prior_request_tokens(self, examples, candidate_text, template,
                                            task_type):
        """Return each independent prior request's valid token count."""
        requests = self._dataset_image_prior_requests(
            "__prior_probe__", candidate_text, template, examples, task_type,
        )
        inputs = self._processor_batch(
            [item.text for item in requests], self._batch_images(requests),
            truncation=False,
        )
        attention_mask = inputs["attention_mask"]
        if getattr(attention_mask, "ndim", None) != 2:
            raise ValueError(
                "Dataset-image prior token budgeting requires a 2D attention mask"
            )
        if int(attention_mask.shape[0]) != len(requests):
            raise ValueError(
                "Dataset-image prior token budgeting lost a sample-to-image mapping"
            )
        return [int(value) for value in attention_mask.sum(dim=1).tolist()]

    def _select_dataset_image_prior_examples(
        self, pool, candidate_texts, template, task_type, *, example_mode,
        examples, max_tokens, seed, probe_batch_size=1, progress_factory=tqdm,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if example_mode not in {"fixed", "auto"}:
            raise ValueError("Rerank prior example mode must be fixed or auto")
        if type(examples) is not int or examples < 1:
            raise ValueError("Rerank prior examples must be a positive integer")
        if type(seed) is not int:
            raise ValueError("Rerank prior seed must be an integer")
        if type(probe_batch_size) is not int or probe_batch_size < 1:
            raise ValueError("Rerank prior probe batch size must be a positive integer")
        if not pool:
            raise ValueError("Dataset-image reranking priors found an empty example pool")
        candidates = [text for text in candidate_texts if isinstance(text, str) and text.strip()]
        if not candidates:
            raise ValueError("Dataset-image reranking priors require candidate corpus text")
        ordered = list(pool)
        random.Random(f"rerank-dataset-image-prior/{seed}/{task_type}").shuffle(ordered)
        input_limit = self._dataset_image_prior_context_limit(max_tokens)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        longest = max(
            candidates,
            key=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
        )
        if example_mode == "fixed":
            selected = ordered[:min(examples, len(ordered))]
            if not self._dataset_image_prior_examples_fit(
                    selected, longest, template, task_type, input_limit,
                    probe_batch_size):
                raise ValueError(
                    "Dataset-image prior examples and the longest corpus target exceed "
                    f"the rerank input limit {input_limit}"
                )
            actual = len(selected)
            sampling = dict(
                mode=example_mode,
                requested_count=examples,
                actual_count=actual,
                seed=seed,
                max_tokens=max_tokens,
                input_limit=input_limit,
                pool_size=len(ordered),
            )
        else:
            # Each prior request contains one image and is scored independently.
            # Use the longest corpus target once to bound the sample-set budget.
            progress = (
                progress_factory(
                    total=input_limit,
                    desc="[prior-select] auto examples",
                    unit="token",
                    dynamic_ncols=True,
                    disable=not _is_main_process(),
                )
                if progress_factory is not None
                else None
            )
            selected = []
            selected_tokens = 0
            stop_reason = None
            rejected_tokens = None
            try:
                for start in range(0, len(ordered), probe_batch_size):
                    probe = ordered[start:start + probe_batch_size]
                    token_counts = self._dataset_image_prior_request_tokens(
                        probe, longest, template, task_type,
                    )
                    if len(token_counts) != len(probe):
                        raise ValueError(
                            "Dataset-image prior token budgeting returned the wrong sample count"
                        )
                    for example, token_count in zip(probe, token_counts):
                        if selected_tokens + token_count > input_limit:
                            stop_reason = "token_budget"
                            rejected_tokens = token_count
                            break
                        selected.append(example)
                        selected_tokens += token_count
                        if progress is not None:
                            progress.set_postfix(
                                examples=len(selected), pool=len(ordered), refresh=False,
                            )
                            progress.update(token_count)
                    if stop_reason is not None:
                        break
                if not selected:
                    raise ValueError(
                        "One dataset-image prior request exceeds the sampling-set token budget: "
                        f"id={ordered[0]['id']!r}, tokens={rejected_tokens}, "
                        f"input_limit={input_limit}"
                    )
                if stop_reason is None:
                    stop_reason = "pool_exhausted"
            finally:
                if progress is not None:
                    progress.close()
            actual = len(selected)
            sampling = dict(
                mode=example_mode,
                requested_count=examples,
                actual_count=actual,
                seed=seed,
                max_tokens=max_tokens,
                input_limit=input_limit,
                pool_size=len(ordered),
                selection_version="dataset_image_total_tokens_v2",
                token_budget_scope="sampling_set_total_tokens",
                probe_batch_size=probe_batch_size,
                selected_tokens=selected_tokens,
                stop_reason=stop_reason,
            )
            if progress_factory is not None and _is_main_process():
                print(
                    f"[prior-select] auto selected={actual} tokens={selected_tokens} "
                    f"input_limit={input_limit} pool={len(ordered)} stop={stop_reason}",
                    flush=True,
                )
        return selected, sampling

    def _dataset_image_prior_details(
        self,
        candidates: list[tuple[Any, str]],
        template: str,
        examples: list[dict[str, Any]],
        task_type: str,
        batch_size: int,
    ) -> list[DetailedPriorScore]:
        validate_rerank_batch_size(batch_size)
        expanded: list[tuple[int, RerankRequest]] = []
        for candidate_index, (candidate_id, candidate_text) in enumerate(candidates):
            requests = self._dataset_image_prior_requests(
                candidate_id, candidate_text, template, examples, task_type,
            )
            expanded.extend((candidate_index, request) for request in requests)
        log_probabilities: list[list[torch.Tensor]] = [[] for _ in candidates]
        expected_target_ids: list[torch.Tensor | None] = [None] * len(candidates)
        counts: list[int] = [0] * len(candidates)
        for start in range(0, len(expanded), batch_size):
            batch = expanded[start:start + batch_size]
            batch_log_probs, batch_target_ids = self._caption_token_log_probabilities(
                [item for _, item in batch], truncation=False,
            )
            if len(batch_log_probs) != len(batch) or len(batch_target_ids) != len(batch):
                raise ValueError("Dataset-image prior scoring lost an example/candidate pair")
            for (candidate_index, request), values, target_ids in zip(
                batch, batch_log_probs, batch_target_ids,
            ):
                expected = expected_target_ids[candidate_index]
                if expected is None:
                    expected_target_ids[candidate_index] = target_ids
                elif not torch.equal(expected, target_ids):
                    candidate_id = candidates[candidate_index][0]
                    raise ValueError(
                        "Dataset-image prior examples produced different target token IDs "
                        f"for candidate {candidate_id!r}; per-token probability averaging "
                        "requires one aligned candidate token sequence"
                    )
                log_probabilities[candidate_index].append(values)
                counts[candidate_index] += 1
        if any(count != len(examples) for count in counts):
            raise ValueError("Dataset-image prior did not score every selected example")
        results: list[DetailedPriorScore] = []
        for candidate_id, per_example in zip(candidates, log_probabilities):
            stacked = torch.stack(per_example, dim=0)
            mean_token_nll = (
                math.log(stacked.shape[0]) - torch.logsumexp(stacked, dim=0)
            )
            value = mean_token_nll.mean()
            if not torch.isfinite(value):
                raise ValueError(
                    f"Dataset-image prior produced a non-finite NLL for {candidate_id!r}"
                )
            example_mean = (-stacked.mean(dim=1)).detach().cpu().numpy().astype("float32")
            token_log_probabilities = stacked.detach().cpu().numpy().astype("float32")
            results.append(DetailedPriorScore(
                mean_nll=float(value.item()),
                example_mean_nll=tuple(float(item) for item in example_mean),
                token_log_probabilities=token_log_probabilities,
            ))
        return results

    def _dataset_image_prior_nll(
        self,
        candidates: list[tuple[Any, str]],
        template: str,
        examples: list[dict[str, Any]],
        task_type: str,
        batch_size: int,
    ) -> list[float]:
        return [
            detail.mean_nll
            for detail in self._dataset_image_prior_details(
                candidates, template, examples, task_type, batch_size,
            )
        ]

    def _dataset_image_prior_scorer(self, batch_requests, template, examples, task_type, batch_size):
        candidates = []
        for item in batch_requests:
            if item.candidate_id not in self.text_map:
                raise ValueError(
                    f"Missing corpus text for dataset-image prior candidate {item.candidate_id!r}"
                )
            candidates.append((item.candidate_id, self.text_map[item.candidate_id]))
        return self._dataset_image_prior_nll(
            candidates, template, examples, task_type, batch_size,
        )

    @staticmethod
    def _ranked_rerank_candidates(run, rerank_num):
        if isinstance(run, dict) and isinstance(run.get('docs'), dict):
            run = run['docs']
        return sorted(run, key=run.get, reverse=True)[:max(0, int(rerank_num))]

    def _online_prior_signature(
        self, template, examples, task_type, prior_mode, average_examples=0,
    ):
        report = getattr(self, 'prior_cache_report', None)
        manifest = (
            report.get('example_manifest')
            if isinstance(report, dict)
            else None
        )
        if manifest is None:
            manifest = self._dataset_image_prior_manifest(examples, task_type)
        return fingerprint({
            'template': template,
            'task_type': task_type,
            'prior_mode': prior_mode,
            'average_examples': average_examples,
            'scoring': (
                report.get('scoring')
                if isinstance(report, dict)
                else None
            ),
            'example_manifest': manifest,
        })

    def _online_prior_candidate_packet(self, fusion_run, rerank_num, signature):
        try:
            occurrences = 0
            unique = {}
            for _, run in fusion_run.items():
                candidates = self._ranked_rerank_candidates(run, rerank_num)
                occurrences += len(candidates)
                for candidate_id in candidates:
                    key = candidate_key(candidate_id)
                    unique.setdefault(key, candidate_id)
            return {
                'error': None,
                'signature': signature,
                'occurrences': occurrences,
                'candidates': sorted(unique.items(), key=lambda item: item[0]),
            }
        except Exception as exc:
            return {
                'error': f'{type(exc).__name__}: {exc}',
                'signature': signature,
                'occurrences': 0,
                'candidates': [],
            }

    @staticmethod
    def _exchange_online_prior_packets(packet):
        if not (dist.is_available() and dist.is_initialized()):
            return [packet]
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, packet)
        return gathered

    @staticmethod
    def _merge_online_prior_candidate_packets(packets):
        errors = [
            packet.get('error')
            for packet in packets
            if isinstance(packet, dict) and packet.get('error') is not None
        ]
        if errors:
            raise RuntimeError(
                'Dataset-image online prior candidate collection failed: '
                + '; '.join(errors)
            )
        if not all(isinstance(packet, dict) for packet in packets):
            raise RuntimeError(
                'Dataset-image online prior candidate collection returned an invalid packet'
            )
        signatures = {packet.get('signature') for packet in packets}
        if len(signatures) != 1 or None in signatures:
            raise ValueError(
                'Ranks disagree about the dataset-image online prior configuration'
            )
        unique = {}
        occurrences = 0
        for packet in packets:
            occurrences += int(packet['occurrences'])
            for key, candidate_id in packet['candidates']:
                if key in unique and candidate_key(unique[key]) != key:
                    raise ValueError(
                        'Dataset-image online prior candidate keys disagree across ranks'
                    )
                unique.setdefault(key, candidate_id)
        return sorted(unique.items(), key=lambda item: item[0]), occurrences

    def _score_online_prior_candidates(
        self,
        candidates,
        template,
        examples,
        task_type,
        batch_size,
        average_examples=0,
    ):
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1
        assigned = candidates[rank::world_size]
        started = time.perf_counter()
        entries = []
        error = None
        try:
            for start in range(0, len(assigned), batch_size):
                batch = assigned[start:start + batch_size]
                prior_texts = getattr(self, '_caption_prior_texts', {})
                current = []
                for key, candidate_id in batch:
                    if candidate_id not in self.text_map:
                        raise ValueError(
                            f'Missing corpus text for dataset-image prior candidate {candidate_id!r}'
                        )
                    candidate_text = self.text_map[candidate_id]
                    if not isinstance(candidate_text, str) or not candidate_text.strip():
                        raise ValueError(
                            f'Dataset-image prior candidate {candidate_id!r} has empty text'
                        )
                    expected = prior_texts.get(candidate_id)
                    if expected is not None and expected != candidate_text:
                        raise ValueError(
                            'Dataset-image prior candidate text differs from the prepared snapshot'
                        )
                    current.append((candidate_id, candidate_text))
                details = self._dataset_image_prior_details(
                    current, template, examples, task_type, batch_size,
                )
                if len(details) != len(batch):
                    raise ValueError(
                        'Dataset-image prior must return one NLL per online candidate'
                    )
                for (key, _), detail in zip(batch, details):
                    example_count = len(detail.example_mean_nll)
                    if average_examples > example_count:
                        raise ValueError(
                            f'Prior average example count {average_examples} exceeds '
                            f'selected examples {example_count}'
                        )
                    value = (
                        detail.mean_nll
                        if average_examples in {0, example_count}
                        else aggregate_prior_log_probabilities(
                            detail.token_log_probabilities, average_examples
                        )[0]
                    )
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        raise ValueError(
                            f'Dataset-image prior returned an invalid NLL for {key!r}'
                        )
                    entries.append((key, float(value), detail))
        except Exception as exc:
            error = f'rank {rank}: {type(exc).__name__}: {exc}'
        packet = {
            'error': error,
            'entries': entries,
            'seconds': time.perf_counter() - started,
        }
        packets = self._exchange_online_prior_packets(packet)
        failures = [
            item.get('error')
            for item in packets
            if isinstance(item, dict) and item.get('error') is not None
        ]
        if failures:
            raise RuntimeError(
                'Dataset-image online prior scoring failed: ' + '; '.join(failures)
            )
        if not all(isinstance(item, dict) for item in packets):
            raise RuntimeError('Dataset-image online prior scoring returned an invalid packet')
        scores = {}
        details_by_key = {}
        for item in packets:
            for key, value, detail in item['entries']:
                if key in scores:
                    raise ValueError(
                        f'Dataset-image online prior scored candidate more than once: {key}'
                    )
                scores[key] = float(value)
                details_by_key[key] = detail
        expected = {key for key, _ in candidates}
        if set(scores) != expected:
            missing = len(expected - set(scores))
            unexpected = len(set(scores) - expected)
            raise RuntimeError(
                'Dataset-image online prior score coverage mismatch: '
                f'missing={missing}, unexpected={unexpected}'
            )
        seconds = max(float(item['seconds']) for item in packets)
        del packets
        return scores, details_by_key, seconds

    def _prepare_online_dataset_image_prior_scores(
        self,
        fusion_run,
        rerank_num,
        template,
        examples,
        task_type,
        prior_mode,
        batch_size,
    ):
        average_examples = getattr(self, '_caption_prior_average_examples', 0)
        try:
            signature = self._online_prior_signature(
                template, examples, task_type, prior_mode, average_examples,
            )
            packet = self._online_prior_candidate_packet(
                fusion_run, rerank_num, signature,
            )
        except Exception as exc:
            signature = None
            packet = {
                'error': f'{type(exc).__name__}: {exc}',
                'signature': signature,
                'occurrences': 0,
                'candidates': [],
            }
        if getattr(self, '_caption_prior_online_signature', None) != signature:
            self._caption_prior_online_scores = {}
            self._caption_prior_online_details = {}
            self._caption_prior_online_candidate_ids = {}
            self._caption_prior_online_report = None
        self._caption_prior_online_signature = signature
        packets = self._exchange_online_prior_packets(packet)
        world_size = len(packets)
        candidates, occurrence_count = self._merge_online_prior_candidate_packets(
            packets,
        )
        del packets
        cache = getattr(self, '_caption_prior_online_scores', None)
        if not isinstance(cache, dict):
            cache = {}
        detail_cache = getattr(self, '_caption_prior_online_details', None)
        if not isinstance(detail_cache, dict):
            detail_cache = {}
        missing = [
            (key, candidate_id)
            for key, candidate_id in candidates
            if key not in cache
        ]
        computed, computed_details, score_seconds = self._score_online_prior_candidates(
            missing, template, examples, task_type, batch_size, average_examples,
        )
        cache.update(computed)
        detail_cache.update(computed_details)
        self._caption_prior_online_scores = cache
        self._caption_prior_online_details = detail_cache
        online_detail_report = None
        detail_dir = getattr(self, '_caption_prior_detail_dir', None)
        if detail_dir is not None and _is_main_process():
            key_to_candidate = dict(
                getattr(self, '_caption_prior_online_candidate_ids', {})
            )
            key_to_candidate.update(dict(candidates))
            self._caption_prior_online_candidate_ids = key_to_candidate
            keys = sorted(detail_cache)
            if any(key not in key_to_candidate for key in keys):
                raise ValueError(
                    'Online prior detail cache contains an unknown candidate key'
                )
            detail_entries = []
            detail_values = []
            prior_report = getattr(self, 'prior_cache_report', None) or {}
            for key in keys:
                candidate_id = key_to_candidate[key]
                if candidate_id not in self.text_map:
                    raise ValueError(
                        f'Missing corpus text for online prior detail candidate {candidate_id!r}'
                    )
                detail = detail_cache[key]
                detail_entries.append({
                    'key': key,
                    'candidate_id': str(candidate_id),
                    'text_sha256': hashlib.sha256(
                        self.text_map[candidate_id].encode('utf-8')
                    ).hexdigest(),
                    'mean_nll': float(detail.mean_nll),
                    'example_mean_nll': [float(item) for item in detail.example_mean_nll],
                })
                detail_values.append(detail)
            online_detail_report = save_detailed_prior_snapshot(
                detail_dir,
                detail_entries,
                detail_values,
                {
                    'execution': 'online',
                    'dataset': self.data_name,
                    'query_type': self.query_type,
                    'prior_mode': prior_mode,
                    'scoring': prior_report.get('scoring'),
                    'example_manifest': prior_report.get('example_manifest'),
                    'example_sampling': prior_report.get('example_sampling'),
                    'average_example_count': average_examples,
                },
            )
        previous = getattr(self, '_caption_prior_online_report', None)
        if not isinstance(previous, dict):
            previous = {}
        total_occurrences = (
            int(previous.get('candidate_occurrences', 0)) + occurrence_count
        )
        total_computed = (
            int(previous.get('computed_candidates', 0)) + len(missing)
        )
        total_seconds = (
            float(previous.get('score_seconds', 0.0)) + score_seconds
        )
        reused = total_occurrences - len(cache)
        if reused < 0:
            raise ValueError(
                'Dataset-image online prior cache contains candidates not seen in this run'
            )
        report = {
            'scope': (
                'global_run'
                if dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
                else 'run'
            ),
            'world_size': world_size,
            'candidate_occurrences': total_occurrences,
            'unique_candidates': len(cache),
            'computed_candidates': total_computed,
            'reused_candidates': reused,
            'cache_hit_rate': (
                reused / total_occurrences if total_occurrences else 0.0
            ),
            'score_seconds': total_seconds,
            'time_unit': 'seconds',
        }
        if online_detail_report is not None:
            report['per_example_details'] = online_detail_report
        self._caption_prior_online_report = report
        prior_report = getattr(self, 'prior_cache_report', None)
        if isinstance(prior_report, dict):
            prior_report['online_memoization'] = dict(report)
            if online_detail_report is not None:
                prior_report['per_example_details'] = dict(online_detail_report)
        if _is_main_process():
            print(
                '[prior-online-memo] '
                f"scope={report['scope']} world_size={report['world_size']} "
                f"occurrences={report['candidate_occurrences']} "
                f"unique={report['unique_candidates']} "
                f"computed={report['computed_candidates']} "
                f"reused={report['reused_candidates']} "
                f"score_seconds={report['score_seconds']:.3f}",
                flush=True,
            )
        return cache

    def _batch_rerank(self, fusion_run, task_type, template, batch_size, prompt_type,
                      data_args, *, rerank_num, caption=False, modify_type='no', log_likelihood=False,
                      progress_observer=None, prior_scores=None,
                      prior_mode=PRIOR_MODE_TEXT_ONLY, prior_scorer=None):
        validate_rerank_batch_size(batch_size)
        if not fusion_run and progress_observer is None:
            return {}
        if fusion_run:
            configure_rerank_processor(self.model, self.processor, data_args.reps_loc)
        # Empty distributed shards must still enter this observer-controlled
        # loop while peers score their nonempty shards.
        result = {}
        for query_id, run in _stage3_query_progress(fusion_run.items(), progress_observer):
            run = run['docs'] if isinstance(run.get('docs'), dict) else run
            candidates = self._ranked_rerank_candidates(run, rerank_num)
            if not candidates:
                result[query_id] = {}
                continue
            requests = self._requests(query_id, candidates, task_type, template, prompt_type, caption=caption)
            scores: list[float | None] = [None] * len(requests)
            for batch in _stage3_candidate_progress(list(indexed_batches(requests, batch_size, key=lambda item: len(item.images)))):
                batch_requests = [item for _, item in batch]
                if caption:
                    values = [-score for score in self._caption_scores(batch_requests)]
                    if modify_type == 'modify_single':
                        if prior_mode in DATASET_IMAGE_PRIOR_MODES:
                            if prior_scores is None:
                                if prior_scorer is None:
                                    raise ValueError('Dataset-image prior scorer was not prepared')
                                prior_nll = prior_scorer(batch_requests)
                            else:
                                prior_nll = [
                                    prior_scores[candidate_key(item.candidate_id)]
                                    for item in batch_requests
                                ]
                            if len(prior_nll) != len(batch_requests):
                                raise ValueError(
                                    'Dataset-image prior must return one NLL per candidate'
                                )
                            for item in batch_requests:
                                target = item.text[len(item.prefix):]
                                expected = self._caption_prior_texts[item.candidate_id]
                                if target != expected:
                                    raise ValueError(
                                        'Cached dataset-image prior input differs from the current candidate text'
                                    )
                            values = [
                                score + candidate_prior_nll
                                for score, candidate_prior_nll in zip(values, prior_nll)
                            ]
                        elif all(item.text_only_prefix is not None for item in batch_requests):
                            if prior_scores is None:
                                baseline = self._caption_scores(batch_requests, text_only=True)
                            else:
                                for item in batch_requests:
                                    if item.text_only_prefix != template or item.text[len(item.prefix):] != self._caption_prior_texts[item.candidate_id]:
                                        raise ValueError('Cached prior input differs from the existing text-only scoring input')
                                baseline = [prior_scores[candidate_key(item.candidate_id)] for item in batch_requests]
                            values = [score + text_score for score, text_score in zip(values, baseline)]
                else:
                    score_type = 'relevant' if task_type == 'cir' else prompt_type
                    values = self._pointwise_scores(batch_requests, score_type, log_likelihood)
                if len(values) != len(batch):
                    raise ValueError('Reranker must return exactly one score for every candidate in its batch')
                for (position, _), score in zip(batch, values):
                    scores[position] = float(score)
            run = dict(zip(candidates, scores))
            result[query_id] = dict(sorted(run.items(), key=lambda item: item[1], reverse=True))
        return result

    def rerank(self, fusion_run, rerank_type, rerank_num, data_args, training_args, model_args, rerank_batch_size=1,
               rerank_prompt_type='relevant', log_likelihood=False, progress_observer=None):
        from qwen_vl_prompts import is_native_qwen_model, rerank_template
        if is_native_qwen_model(getattr(self, 'model', None)) or any(name in model_args.model_name_or_path for name in ('Qwen2-VL-', 'Qwen2.5-VL-', 'Qwen3-VL-')):
            if rerank_type != 'pointwise':
                raise ValueError('Qwen listwise reranking has no implemented scoring definition')
            template = rerank_template(self.processor, training_args.task_type, self.query_type, rerank_prompt_type)
            with torch.no_grad():
                return self._batch_rerank(fusion_run, training_args.task_type, template,
                                          rerank_batch_size, rerank_prompt_type, data_args,
                                          rerank_num=rerank_num, log_likelihood=log_likelihood,
                                          progress_observer=progress_observer)
        with torch.no_grad(), torch.cuda.amp.autocast() if training_args.fp16 else nullcontext():
            rerank_fusion_run = {}
            if training_args.task_type == 'cir':
                if 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = mistral_fashion_iq_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = mistral_fashion_iq_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = mistral_fashion_iq_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = mistral_fashion_iq_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'please_relevant':
                        rerank_prompt_template = mistral_fashion_iq_please_relevant_prompt
                    elif rerank_prompt_type == 'in_one_word_relevant':
                        rerank_prompt_template = mistral_fashion_iq_in_one_word_relevant_prompt
                    elif rerank_prompt_type == 'role_relevant':
                        rerank_prompt_template = mistral_fashion_iq_role_relevant_prompt
                    elif rerank_prompt_type == 'role_old_relevant':
                        rerank_prompt_template = mistral_fashion_iq_role_old_query_relevant_prompt
                    else:
                        rerank_prompt_template = mistral_fashion_iq_relevant_prompt
                else:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = fashion_iq_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = fashion_iq_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = fashion_iq_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = fashion_iq_origin_old_query_relevant_prompt
                    else:
                        rerank_prompt_template = fashion_iq_relevant_prompt
            elif training_args.task_type == 'tbpr':
                if 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = mistral_person_retrieval_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = mistral_person_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = mistral_person_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = mistral_person_retrieval_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        rerank_prompt_template = mistral_person_retrieval_reverse_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        rerank_prompt_template = mistral_person_retrieval_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        rerank_prompt_template = mistral_person_retrieval_reverse_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'freeret':
                        rerank_prompt_template = mistral_freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = mistral_person_retrieval_relevant_prompt
                elif 'llava-hf-llava-v1.6-vicuna-7b-hf' in model_args.model_name_or_path or 'llava-hf-llava-v1.6-vicuna-13b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_reverse_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        rerank_prompt_template = vicuna_person_retrieval_reverse_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'freeret':
                        rerank_prompt_template = vicuna_freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = vicuna_person_retrieval_query_relevant_prompt
                elif 'llava-hf-llava-v1.6-34b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = llava_34b_person_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        rerank_prompt_template = llava_34b_person_retrieval_reverse_query_relevant_prompt
                elif 'Qwen-Qwen3-VL-8B-Instruct' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = qwen3_person_retrieval_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = qwen3_person_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = qwen3_person_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = qwen3_person_retrieval_origin_old_query_relevant_prompt
                    else:
                        rerank_prompt_template = qwen3_person_retrieval_relevant_prompt
                elif 'LamRA' in model_args.model_name_or_path:
                    if 'Qwen' in model_args.model_name_or_path:
                        rerank_prompt_template = lamra_2_5_text_relevant_prompt
                    else:
                        rerank_prompt_template = lamra_2_text_relevant_prompt
                else:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = person_retrieval_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = person_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = person_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = person_retrieval_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        rerank_prompt_template = person_retrieval_reverse_old_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        rerank_prompt_template = person_retrieval_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        rerank_prompt_template = person_retrieval_reverse_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'freeret':
                        rerank_prompt_template = freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = person_retrieval_relevant_prompt
            elif training_args.task_type == 't2it':
                if 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = mistral_t2it_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = mistral_t2it_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = mistral_t2it_retrieval_origin_old_query_relevant_prompt
                    else:
                        rerank_prompt_template = mistral_t2it_retrieval_old_query_relevant_prompt
                elif 'LamRA' in model_args.model_name_or_path:
                    if 'Qwen' in model_args.model_name_or_path:
                        rerank_prompt_template = lamra_2_5_t2it_relevant_prompt
                    else:
                        rerank_prompt_template = lamra_2_t2it_relevant_prompt
                else:
                    if rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = t2it_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = t2it_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = t2it_retrieval_origin_old_query_relevant_prompt
                    else:
                        rerank_prompt_template = t2it_retrieval_old_query_relevant_prompt
            elif training_args.task_type == 'it2t':
                if 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = mistral_it2t_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = mistral_it2t_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = mistral_it2t_retrieval_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'answer_relevant':
                        rerank_prompt_template = mistral_it2t_retrieval_answer_relevant_prompt
                    else:
                        rerank_prompt_template = mistral_it2t_retrieval_old_query_relevant_prompt
                elif 'LamRA' in model_args.model_name_or_path:
                    if 'Qwen' in model_args.model_name_or_path:
                        rerank_prompt_template = lamra_2_5_it2t_relevant_prompt
                    else:
                        rerank_prompt_template = lamra_2_it2t_relevant_prompt
                else:
                    if rerank_prompt_type == 'old_relevant':
                        rerank_prompt_template = it2t_retrieval_old_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        rerank_prompt_template = it2t_retrieval_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        rerank_prompt_template = it2t_retrieval_origin_old_query_relevant_prompt
                    elif rerank_prompt_type == 'answer_relevant':
                        rerank_prompt_template = it2t_retrieval_answer_relevant_prompt
                    else:
                        rerank_prompt_template = it2t_retrieval_old_query_relevant_prompt
            else:
                if 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = mistral_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'please_relevant':
                        rerank_prompt_template = mistral_please_relevant_prompt
                    elif rerank_prompt_type == 'in_one_word_relevant':
                        rerank_prompt_template = mistral_in_one_word_relevant_prompt
                    elif rerank_prompt_type == 'precise_caption':
                        rerank_prompt_template = mistral_precise_caption_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_origin_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_origin_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_origin_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_origin_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'role_relevant':
                        rerank_prompt_template = mistral_role_relevant_prompt
                    elif rerank_prompt_type == 'role_precise_caption':
                        rerank_prompt_template = mistral_role_precise_caption_prompt
                    elif rerank_prompt_type == 'role_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_role_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = mistral_role_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'first_precise_caption':
                        rerank_prompt_template = mistral_first_precise_caption_prompt
                    elif rerank_prompt_type == 'freeret':
                        if self.query_type == 'image':
                            rerank_prompt_template = mistral_freeret_image_rerank_prompt
                        else:
                            rerank_prompt_template = mistral_freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = mistral_relevant_prompt
                elif 'llava-hf-llava-v1.6-vicuna-7b-hf' in model_args.model_name_or_path or 'llava-hf-llava-v1.6-vicuna-13b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_origin_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_origin_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_origin_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = vicuna_origin_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'freeret':
                        if self.query_type == 'image':
                            rerank_prompt_template = vicuna_freeret_image_rerank_prompt
                        else:
                            rerank_prompt_template = vicuna_freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = mistral_relevant_prompt

                elif 'llava-hf-llava-v1.6-34b-hf' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = llava_34b_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = llava_34b_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = llava_34b_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = llava_34b_text_reverse_query_relevant_prompt

                elif 'Qwen2.5-VL-7B-Instruct' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = qwen2_5_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'please_relevant':
                        rerank_prompt_template = qwen2_5_please_relevant_prompt
                    elif rerank_prompt_type == 'in_one_word_relevant':
                        rerank_prompt_template = qwen2_5_in_one_word_relevant_prompt
                    elif rerank_prompt_type == 'precise_caption':
                        rerank_prompt_template = qwen2_5_precise_caption_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_text_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_origin_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_origin_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_origin_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_origin_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'role_relevant':
                        rerank_prompt_template = qwen2_5_role_relevant_prompt
                    elif rerank_prompt_type == 'role_precise_caption':
                        rerank_prompt_template = qwen2_5_role_precise_caption_prompt
                    elif rerank_prompt_type == 'role_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen2_5_role_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen2_5_role_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'first_precise_caption':
                        rerank_prompt_template = qwen2_5_first_precise_caption_prompt
                    else:
                        rerank_prompt_template = qwen2_5_relevant_prompt
                elif 'Qwen3-VL-8B-Instruct' in model_args.model_name_or_path:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = qwen3_relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'please_relevant':
                        rerank_prompt_template = qwen3_please_relevant_prompt
                    elif rerank_prompt_type == 'in_one_word_relevant':
                        rerank_prompt_template = qwen3_in_one_word_relevant_prompt
                    elif rerank_prompt_type == 'precise_caption':
                        rerank_prompt_template = qwen3_precise_caption_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_text_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_origin_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_origin_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_origin_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_origin_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'role_relevant':
                        rerank_prompt_template = qwen3_role_relevant_prompt
                    elif rerank_prompt_type == 'role_precise_caption':
                        rerank_prompt_template = qwen3_role_precise_caption_prompt
                    elif rerank_prompt_type == 'role_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = qwen3_role_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = qwen3_role_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'first_precise_caption':
                        rerank_prompt_template = qwen3_first_precise_caption_prompt
                    else:
                        rerank_prompt_template = qwen3_relevant_prompt
                elif 'LamRA' in model_args.model_name_or_path:
                    if self.query_type == 'image':
                        rerank_prompt_template = lamra_2_image_relevant_prompt
                    else:
                        rerank_prompt_template = lamra_2_text_relevant_prompt
                else:
                    if rerank_prompt_type == 'relevant':
                        rerank_prompt_template = relevant_prompt
                    elif rerank_prompt_type == 'old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'please_relevant':
                        rerank_prompt_template = please_relevant_prompt
                    elif rerank_prompt_type == 'in_one_word_relevant':
                        rerank_prompt_template = in_one_word_relevant_prompt
                    elif rerank_prompt_type == 'precise_caption':
                        rerank_prompt_template = precise_caption_prompt
                    elif rerank_prompt_type == 'query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = image_query_relevant_prompt
                        else:
                            rerank_prompt_template = text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_query_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = origin_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = origin_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'reverse_origin_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = origin_old_image_reverse_query_relevant_prompt
                        else:
                            rerank_prompt_template = origin_old_text_reverse_query_relevant_prompt
                    elif rerank_prompt_type == 'role_relevant':
                        rerank_prompt_template = role_relevant_prompt
                    elif rerank_prompt_type == 'role_precise_caption':
                        rerank_prompt_template = role_precise_caption_prompt
                    elif rerank_prompt_type == 'role_old_relevant':
                        if self.query_type == 'image':
                            rerank_prompt_template = role_old_image_query_relevant_prompt
                        else:
                            rerank_prompt_template = role_old_text_query_relevant_prompt
                    elif rerank_prompt_type == 'first_precise_caption':
                        rerank_prompt_template = first_precise_caption_prompt
                    elif rerank_prompt_type == 'freeret':
                        if self.query_type == 'image':
                            rerank_prompt_template = freeret_image_rerank_prompt
                        else:
                            rerank_prompt_template = freeret_text_rerank_prompt
                    else:
                        rerank_prompt_template = relevant_prompt
            '''
            conversation = [
                {

                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": 'For the following sentence and image, judge whether they are relevant. Output "Yes" or "No".\nSentence: <sent> Image: <image> Output: '},
                        {"type": "image"},
                    ],
                },
            ]
            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            '''
            if _is_main_process():
                print(rerank_prompt_template)
            if rerank_type == 'pointwise':
                return self._batch_rerank(
                    fusion_run, training_args.task_type, rerank_prompt_template,
                    rerank_batch_size, rerank_prompt_type, data_args,
                    rerank_num=rerank_num, log_likelihood=log_likelihood,
                    progress_observer=progress_observer,
                )
            elif rerank_type == 'listwise':
                pass
            else:
                pass
            return rerank_fusion_run

    def _caption_template(self, training_args, model_args, rerank_prompt_type):
        from qwen_vl_prompts import is_native_qwen_model, rerank_template
        if is_native_qwen_model(getattr(self, 'model', None)) or any(name in model_args.model_name_or_path for name in ('Qwen2-VL-', 'Qwen2.5-VL-', 'Qwen3-VL-')):
            return rerank_template(self.processor, training_args.task_type, self.query_type,
                                   rerank_prompt_type, caption=True)
        config = getattr(getattr(self, 'model', None), 'config', None)
        is_llava_mistral = (getattr(config, 'model_type', None) == 'llava_next'
                            and getattr(getattr(config, 'text_config', None), 'model_type', None) == 'mistral')
        if is_llava_mistral or 'llava-hf-llava-v1.6-mistral-7b-hf' in model_args.model_name_or_path:
            if training_args.task_type == 'tbpr':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = person_retrieval_mistral_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = person_retrieval_mistral_query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'describe_caption_generation':
                    rerank_prompt_template = person_retrieval_mistral_query_generation_paradigm_prompt_2
            elif training_args.task_type == 't2it':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = t2it_retrieval_mistral_query_generation_paradigm_prompt
                else:
                    rerank_prompt_template = t2it_retrieval_mistral_query_generation_paradigm_prompt_1
            elif training_args.task_type == 'it2t':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = it2t_retrieval_mistral_query_generation_paradigm_prompt
                else:
                    rerank_prompt_template = it2t_retrieval_mistral_query_generation_paradigm_prompt_1
            else:
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'detailed_caption_generation':
                    rerank_prompt_template = detailed_mistral_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'detailed_caption_generation_1':
                    rerank_prompt_template = detailed_mistral_query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'caption_generation_4':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_4
                elif rerank_prompt_type == 'caption_generation_5':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_5
                elif rerank_prompt_type == 'caption_generation_2':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_2
                elif rerank_prompt_type == 'caption_generation_3':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_3
                elif rerank_prompt_type == 'caption_generation_6':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_6
                elif rerank_prompt_type == 'caption_generation_7':
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt_7
                else:
                    rerank_prompt_template = mistral_query_generation_paradigm_prompt
        elif 'llava-hf-llava-v1.6-vicuna-7b-hf' in model_args.model_name_or_path or 'llava-hf-llava-v1.6-vicuna-13b-hf' in model_args.model_name_or_path:
            if training_args.task_type == 'tbpr':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = person_retrieval_vicuna_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = person_retrieval_vicuna_query_generation_paradigm_prompt_1
            else:
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = vicuna_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = vicuna_query_generation_paradigm_prompt_1

        elif 'llava-hf-llava-v1.6-34b-hf' in model_args.model_name_or_path:
            if training_args.task_type == 'tbpr':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = person_retrieval_llava_34b_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = person_retrieval_llava_34b_query_generation_paradigm_prompt_1
            else:
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = llava_34b_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = llava_34b_query_generation_paradigm_prompt_1
        elif 'Qwen2.5-VL-7B-Instruct' in model_args.model_name_or_path:
            if rerank_prompt_type == 'caption_generation':
                rerank_prompt_template = qwen2_5_query_generation_paradigm_prompt
            elif rerank_prompt_type == 'what_caption_generation':
                rerank_prompt_template = qwen2_5_query_generation_paradigm_prompt_1
        elif 'Qwen3-VL-8B-Instruct' in model_args.model_name_or_path:
            if training_args.task_type == 'tbpr':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = person_retrieval_qwen3_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = person_retrieval_qwen3_query_generation_paradigm_prompt_1
            else:
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = qwen3_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = qwen3_query_generation_paradigm_prompt_1
        else:
            if training_args.task_type == 'tbpr':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = person_retrieval_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = person_retrieval_query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'describe_caption_generation':
                    rerank_prompt_template = person_retrieval_query_generation_paradigm_prompt_2
            elif training_args.task_type == 't2it':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = t2it_retrieval_query_generation_paradigm_prompt
                else:
                    rerank_prompt_template = t2it_retrieval_query_generation_paradigm_prompt_1
            elif training_args.task_type == 'it2t':
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = it2t_retrieval_query_generation_paradigm_prompt
                else:
                    rerank_prompt_template = it2t_retrieval_query_generation_paradigm_prompt_1
            else:
                if rerank_prompt_type == 'caption_generation':
                    rerank_prompt_template = query_generation_paradigm_prompt
                elif rerank_prompt_type == 'what_caption_generation':
                    rerank_prompt_template = query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'detailed_caption_generation':
                    rerank_prompt_template = detailed_query_generation_paradigm_prompt
                elif rerank_prompt_type == 'detailed_caption_generation_1':
                    rerank_prompt_template = detailed_query_generation_paradigm_prompt_1
                elif rerank_prompt_type == 'caption_generation_4':
                    rerank_prompt_template = query_generation_paradigm_prompt_4
                elif rerank_prompt_type == 'caption_generation_5':
                    rerank_prompt_template = query_generation_paradigm_prompt_5
                elif rerank_prompt_type == 'caption_generation_2':
                    rerank_prompt_template = query_generation_paradigm_prompt_2
                elif rerank_prompt_type == 'caption_generation_3':
                    rerank_prompt_template = query_generation_paradigm_prompt_3
                elif rerank_prompt_type == 'caption_generation_6':
                    rerank_prompt_template = query_generation_paradigm_prompt_6
                elif rerank_prompt_type == 'caption_generation_7':
                    rerank_prompt_template = query_generation_paradigm_prompt_7
                else:
                    rerank_prompt_template = query_generation_paradigm_prompt

        return rerank_prompt_template

    def prepare_caption_prior_cache(self, data_args, training_args, model_args, search_args,
                                    rerank_batch_size=1, rerank_prompt_type='caption_generation',
                                    rerank_type='pointwise', *,
                                    prior_mode=PRIOR_MODE_TEXT_ONLY, example_pool=None,
                                    example_mode='fixed', examples=2,
                                    example_max_tokens=0, example_seed=42,
                                    example_source=None):
        enabled = getattr(search_args, 'use_rerank_prior_cache', False)
        if prior_mode == PRIOR_MODE_TEXT_ONLY and not enabled:
            return None
        prepare_started = time.perf_counter()
        validate_rerank_prior_options(prior_mode, search_args.modify_type, rerank_prompt_type,
                                      training_args.task_type, self.query_type, rerank_type)
        if enabled:
            validate_prior_cache_options(True, search_args.modify_type, rerank_prompt_type,
                                         training_args.task_type, self.query_type, rerank_type)
        validate_rerank_batch_size(rerank_batch_size)
        configure_rerank_processor(self.model, self.processor, data_args.reps_loc)
        template = self._caption_template(training_args, model_args, rerank_prompt_type)
        # text_map is the actual current candidate pool. self.dataset can be a
        # separate training/choice dataset in the original rerank entrypoint.
        candidates = []
        for key, text in self.text_map.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Prior cache requires nonempty candidate text for {key!r}')
            candidates.append((candidate_key(key), text))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            raise ValueError('Cannot precompute a prior for an empty candidate pool')
        selected_examples = None
        example_manifest = None
        example_sampling = None
        if prior_mode == PRIOR_MODE_TEXT_ONLY:
            metadata = prior_metadata(
                self.model, self.processor, model_args, training_args, data_args,
                dataset=self.data_name, query_type=self.query_type, template_name=rerank_prompt_type,
                prefix=template, candidates=candidates,
            )

            def score_batch(batch):
                requests = [RerankRequest(key, template + text, (), template, template) for key, text in batch]
                return self._caption_scores(requests, text_only=True)
        else:
            if example_pool is None:
                raise ValueError(
                    "Dataset-image prior preparation requires an independent example pool"
                )
            selected_examples, example_sampling = self._select_dataset_image_prior_examples(
                example_pool,
                [text for _, text in candidates],
                template,
                training_args.task_type,
                example_mode=example_mode,
                examples=examples,
                max_tokens=example_max_tokens,
                seed=example_seed,
                probe_batch_size=rerank_batch_size,
                progress_factory=tqdm,
            )
            if selected_examples is None:
                raise RuntimeError("Dataset-image prior example selection produced no examples")
            typed_examples = cast(list[dict[str, Any]], selected_examples)
            example_manifest = self._dataset_image_prior_manifest(
                selected_examples, training_args.task_type,
            )
            metadata = prior_metadata(
                self.model, self.processor, model_args, training_args, data_args,
                dataset=self.data_name, query_type=self.query_type,
                template_name=rerank_prompt_type, prefix=template, candidates=candidates,
                prior_mode=prior_mode, example_manifest=example_manifest,
                example_sampling=example_sampling,
                image_mode=getattr(search_args, "ranker_llava_image_mode", None),
                example_source=example_source,
            )

            def score_batch(batch):
                return self._dataset_image_prior_details(
                    batch, template, typed_examples, training_args.task_type,
                    rerank_batch_size,
                )

        detailed_prior = prior_mode != PRIOR_MODE_TEXT_ONLY
        average_examples = (
            int(getattr(search_args, 'rerank_prior_average_examples', 0) or 0)
            if detailed_prior else 0
        )
        if enabled:
            with torch.no_grad(), torch.amp.autocast("cuda") if training_args.fp16 else nullcontext():
                self._caption_prior_scores, self.prior_cache_report = load_or_build_prior_cache(
                    metadata, candidates, score_batch, rerank_batch_size,
                    cache_dir=getattr(search_args, 'rerank_prior_cache_dir', None),
                    progress_factory=tqdm,
                    detailed_prior=detailed_prior,
                    average_examples=average_examples,
                )
        else:
            self._caption_prior_scores = None
            self.prior_cache_report = dict(
                enabled=True,
                execution="online",
                candidate_count=len(candidates),
                scoring=metadata["scoring"],
            )
        self._caption_prior_template = template
        self._caption_prior_texts = dict(self.text_map)
        self._caption_prior_mode = prior_mode
        self._caption_prior_examples = selected_examples
        self._caption_prior_average_examples = average_examples
        self._caption_prior_detail_dir = getattr(
            search_args, 'rerank_prior_detail_dir', None
        )
        if prior_mode == PRIOR_MODE_DATASET_IMAGE_ONLINE and not enabled:
            self._caption_prior_online_scores = {}
            self._caption_prior_online_details = {}
            self._caption_prior_online_candidate_ids = {}
            self._caption_prior_online_signature = None
            self._caption_prior_online_report = None
        self.prior_cache_report['prepare_seconds'] = time.perf_counter() - prepare_started
        if prior_mode != PRIOR_MODE_TEXT_ONLY:
            self.prior_cache_report.update(
                execution=("precomputed" if enabled else "online"),
                prior_mode=prior_mode,
                example_sampling=example_sampling,
                example_manifest=example_manifest,
                average_example_count=(
                    int(average_examples)
                    if average_examples
                    else int((example_sampling or {}).get('actual_count', 0))
                ),
            )
            if example_source is not None:
                self.prior_cache_report["example_source"] = example_source
        if not enabled and prior_mode != PRIOR_MODE_TEXT_ONLY and _is_main_process():
            print(
                f"[prior-online] examples={example_sampling['actual_count']} "
                f"corpus_candidates={len(candidates)} mode={prior_mode}",
                flush=True,
            )
        return self.prior_cache_report

    def caption_generation_rerank(self, fusion_run, rerank_type, rerank_num, data_args, training_args, model_args,
                                  search_args, rerank_batch_size=1, rerank_prompt_type='caption_generation',
                                  progress_observer=None, prior_cache_prepared=False,
                                  distributed_context=None):
        from qwen_vl_prompts import is_native_qwen_model
        if (is_native_qwen_model(getattr(self, 'model', None)) or any(name in model_args.model_name_or_path for name in ('Qwen2-VL-', 'Qwen2.5-VL-', 'Qwen3-VL-'))) and rerank_type != 'pointwise':
            raise ValueError('Qwen listwise reranking has no implemented scoring definition')
        template = self._caption_template(training_args, model_args, rerank_prompt_type)
        prior_mode = getattr(search_args, 'rerank_prior_mode', PRIOR_MODE_TEXT_ONLY)
        validate_rerank_prior_options(prior_mode, search_args.modify_type, rerank_prompt_type,
                                      training_args.task_type, self.query_type, rerank_type)
        prior_scores = None
        prior_scorer = None
        typed_examples = None
        if prior_mode == PRIOR_MODE_TEXT_ONLY:
            if getattr(search_args, 'use_rerank_prior_cache', False):
                validate_prior_cache_options(True, search_args.modify_type, rerank_prompt_type,
                                             training_args.task_type, self.query_type, rerank_type)
                if not prior_cache_prepared:
                    self.prepare_caption_prior_cache(
                        data_args, training_args, model_args, search_args,
                        rerank_batch_size, rerank_prompt_type, rerank_type,
                    )
                if getattr(self, '_caption_prior_template', None) != template:
                    raise ValueError('Caption prior cache was not prepared for the current template')
                prior_scores = self._caption_prior_scores
        else:
            examples = getattr(self, '_caption_prior_examples', None)
            if (
                getattr(self, '_caption_prior_mode', None) != prior_mode
                or getattr(self, '_caption_prior_template', None) != template
                or getattr(self, '_caption_prior_average_examples', 0)
                != int(getattr(search_args, 'rerank_prior_average_examples', 0) or 0)
                or not isinstance(examples, list)
                or not examples
            ):
                raise ValueError(
                    'Dataset-image reranking prior was not prepared for the current mode/template/examples'
                )
            typed_examples = cast(list[dict[str, Any]], examples)
            if prior_mode == PRIOR_MODE_DATASET_IMAGE_PRECOMPUTED:
                if getattr(self, '_caption_prior_scores', None) is None:
                    raise ValueError('Dataset-image prior cache did not produce candidate scores')
                prior_scores = self._caption_prior_scores
            else:
                prior_scorer = lambda requests: self._dataset_image_prior_scorer(
                    requests, template, typed_examples, training_args.task_type,
                    rerank_batch_size,
                )
        with torch.no_grad(), torch.amp.autocast("cuda") if training_args.fp16 else nullcontext():
            if (
                prior_mode == PRIOR_MODE_DATASET_IMAGE_ONLINE
                and distributed_context is not None
            ):
                prior_scores = self._prepare_online_dataset_image_prior_scores(
                    fusion_run,
                    rerank_num,
                    template,
                    cast(list[dict[str, Any]], typed_examples),
                    training_args.task_type,
                    prior_mode,
                    rerank_batch_size,
                )
                prior_scorer = None
            return self._batch_rerank(
                fusion_run, training_args.task_type, template,
                rerank_batch_size, rerank_prompt_type, data_args,
                rerank_num=rerank_num, caption=True,
                modify_type=search_args.modify_type,
                progress_observer=progress_observer,
                prior_scores=prior_scores,
                prior_mode=prior_mode,
                prior_scorer=prior_scorer,
            )
