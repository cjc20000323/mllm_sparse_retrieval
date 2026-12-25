from __future__ import annotations

import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

multiview = import_module("three_stage_retrieval_pipeline_multiview")
adaptive = import_module("three_stage_retrieval_pipeline_adaptive_views")
prior_cache = import_module("rerank_prior_cache")
reranker_module = import_module("reranker")
qwen_vl_encoding = import_module("qwen_vl_encoding")
image_utils = import_module("image_utils")

CONFIGURE_RERANK_PROCESSOR = "configure_rerank_processor"
DATASET_EXAMPLES_FIT = "_dataset_image_prior_examples_fit"
DATASET_REQUEST_TOKENS = "_dataset_image_prior_request_tokens"
CAPTION_SCORES = "_caption_scores"
CAPTION_TOKEN_LOG_PROBS = "_caption_token_log_probabilities"
SELECT_DATASET_EXAMPLES = "_select_dataset_image_prior_examples"
DATASET_PRIOR_NLL = "_dataset_image_prior_nll"
DATASET_PRIOR_DETAILS = "_dataset_image_prior_details"
DATASET_PRIOR_REQUESTS = "_dataset_image_prior_requests"
DATASET_PRIOR_SCORER = "_dataset_image_prior_scorer"
PREPARE_ONLINE_PRIOR = "_prepare_online_dataset_image_prior_scores"
TARGET_TOKEN_LOG_PROBABILITIES = "target_token_log_probabilities"
BATCH_RERANK = "_batch_rerank"
PREPARE_CAPTION_PRIOR_CACHE = "prepare_caption_prior_cache"
PRIOR_METADATA = "prior_metadata"
LOAD_OR_BUILD_PRIOR_CACHE = "load_or_build_prior_cache"
QUERY_PROGRESS = "_stage3_query_progress"
CANDIDATE_PROGRESS = "_stage3_candidate_progress"


def detailed_prior(value):
    return prior_cache.DetailedPriorScore(
        mean_nll=float(value),
        example_mean_nll=(float(value),),
        token_log_probabilities=np.asarray([[-float(value)]], dtype=np.float32),
    )


class IndependentPriorSampler:
    def __init__(self):
        self.calls = []
        self.token_calls = []

    def fit(
        self,
        examples,
        _candidate_text,
        _template,
        _task_type,
        _limit,
        _batch_size=1,
    ):
        self.calls.append(len(examples))
        return len(examples) <= 2

    def tokens(self, examples, _candidate_text, _template, _task_type):
        self.token_calls.append(len(examples))
        return [35] * len(examples)


class FakeProgress:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.updates = []
        self.postfixes = []
        self.closed = False

    def update(self, count):
        self.updates.append(count)

    def set_postfix(self, *, refresh=True, **values):
        del refresh
        self.postfixes.append(values)

    def close(self):
        self.closed = True


class FakeTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        del add_special_tokens
        return list(text)


class MultiviewPriorArgumentsTests(unittest.TestCase):
    def base_argv(self, *extra):
        return [
            "search",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--ranker-model-name-or-path", "ranker",
            *extra,
        ]

    def test_default_remains_text_only(self):
        args = multiview.arguments(self.base_argv())
        explicit_defaults = multiview.arguments(self.base_argv(
            "--rerank-prior-mode", "text_only",
            "--rerank-prior-example-mode", "fixed",
            "--rerank-prior-examples", "2",
            "--rerank-prior-example-max-tokens", "0",
            "--rerank-prior-seed", "42",
            "--rerank-prior-cache-dir", "cache/prior",
        ))
        self.assertEqual(args.rerank_prior_mode, "text_only")
        self.assertFalse(args.use_rerank_prior_cache)
        self.assertEqual(
            multiview.multi_scorer_configuration(args),
            multiview.multi_scorer_configuration(explicit_defaults),
        )

    def test_precomputed_and_online_image_prior_modes(self):
        precomputed = multiview.arguments(self.base_argv(
            "--rerank-prior-mode", "dataset_image_precomputed",
            "--rerank-prior-example-mode", "auto",
            "--rerank-prior-examples", "4",
            "--rerank-prior-cache-dir", "cache/prior",
        ))
        self.assertTrue(precomputed.use_rerank_prior_cache)
        self.assertEqual(precomputed.rerank_prior_example_mode, "auto")
        self.assertEqual(precomputed.rerank_prior_examples, 4)
        self.assertTrue(precomputed.rerank_prior_cache_dir.is_absolute())

        online = multiview.arguments(self.base_argv(
            "--rerank-prior-mode", "dataset_image_online",
        ))
        self.assertFalse(online.use_rerank_prior_cache)

    def test_open_domain_source_is_strict_and_n_controls_examples(self):
        with TemporaryDirectory() as temporary:
            args = multiview.arguments(self.base_argv(
                "--rerank-prior-mode", "dataset_image_precomputed",
                "--rerank-prior-source", "laion",
                "--rerank-prior-source-root", temporary,
                "--rerank-prior-source-limit", "17",
            ))
            self.assertEqual(args.rerank_prior_source, "laion")
            self.assertEqual(args.rerank_prior_source_limit, 17)
            self.assertEqual(args.rerank_prior_examples, 17)
            self.assertEqual(args.rerank_prior_example_mode, "fixed")
            self.assertEqual(
                multiview.prior_source_path_component(args).split("-")[:2],
                ["prior", "laion"],
            )

            with self.assertRaises(SystemExit):
                with patch("sys.stderr"):
                    multiview.arguments(self.base_argv(
                        "--rerank-prior-mode", "dataset_image_online",
                        "--rerank-prior-source", "infoseek",
                        "--rerank-prior-source-root", temporary,
                    ))

    def test_auto_source_resolves_per_retrieval_task(self):
        with TemporaryDirectory() as temporary:
            remuq = multiview.arguments([
                "search",
                "--dataset-name", "remuq",
                "--query-type", "image",
                "--data-root", "data",
                "--retrieval-model-name-or-path", "model",
                "--ranker-model-name-or-path", "ranker",
                "--rerank-template", "caption_generation",
                "--rerank-prior-mode", "dataset_image_online",
                "--rerank-prior-source", "auto",
                "--rerank-prior-source-root", temporary,
            ])
            flickr = multiview.arguments(self.base_argv(
                "--rerank-prior-mode", "dataset_image_online",
                "--rerank-prior-source", "auto",
                "--rerank-prior-source-root", temporary,
            ))
        self.assertEqual(remuq.rerank_prior_source, "infoseek")
        self.assertEqual(flickr.rerank_prior_source, "unified")

    def test_open_domain_source_requires_image_prior_mode(self):
        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                multiview.arguments(self.base_argv(
                    "--rerank-prior-source", "unified",
                ))

    def test_image_prior_accepts_it2t_and_caption_generation(self):
        args = multiview.arguments([
            "search",
            "--dataset-name", "remuq",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--ranker-model-name-or-path", "ranker",
            "--rerank-template", "caption_generation",
            "--rerank-prior-mode", "dataset_image_online",
        ])
        self.assertEqual(args.rerank_template, "caption_generation")
        self.assertEqual(args.modify_type, "modify_single")

    def test_image_prior_examples_are_decoupled_from_view_selection_mode(self):
        all_views = multiview.arguments(self.base_argv(
            "--view-selection-mode", "all",
            "--rerank-prior-mode", "dataset_image_precomputed",
        ))
        multiround = multiview.arguments(self.base_argv(
            "--view-selection-sampling-policy", "corpus_multiround",
            "--rerank-prior-mode", "dataset_image_online",
        ))
        self.assertEqual(all_views.view_selection_mode, "all")
        self.assertEqual(
            multiround.view_selection_sampling_policy,
            "corpus_multiround",
        )

    def test_image_prior_rejects_unsupported_combinations(self):
        cases = (
            ["--dataset-name", "RSTPReid", "--query-type", "text"],
            ["--dataset-name", "flickr", "--query-type", "text"],
        )
        for overrides in cases:
            argv = [
                "search",
                "--data-root", "data",
                "--retrieval-model-name-or-path", "model",
                "--ranker-model-name-or-path", "ranker",
                "--rerank-prior-mode", "dataset_image_precomputed",
                *overrides,
            ]
            with self.subTest(overrides=overrides), self.assertRaises(SystemExit):
                with patch("sys.stderr"):
                    multiview.arguments(argv)
        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                multiview.arguments(self.base_argv(
                    "--rerank-template", "detailed_caption_generation",
                    "--rerank-prior-mode", "dataset_image_precomputed",
                ))


class MultiModelBatchDirectionTests(unittest.TestCase):
    @staticmethod
    def batch_environment(temporary, **overrides):
        values = {
            "DATASETS": "flickr",
            "MODEL_FAMILIES": "llava_mistral llava_llama",
            "CHECKPOINT_ROOT": temporary,
        }
        values.update(overrides)
        return values

    def test_image_prior_modes_run_only_flickr_image_to_text(self):
        cases = {
            "dataset_image_precomputed": [
                "search",
                "--data-root", "data",
                "--rerank-prior-mode", "dataset_image_precomputed",
            ],
            "dataset_image_online": [
                "search",
                "--data-root", "data",
                "--rerank-prior-mode=dataset_image_online",
            ],
        }
        with TemporaryDirectory() as temporary:
            for mode, argv in cases.items():
                with self.subTest(mode=mode):
                    jobs = multiview.batch_jobs(
                        argv,
                        self.batch_environment(
                            temporary,
                            IR_QUERY_TYPES="text",
                        ),
                    )
                    self.assertEqual(
                        [
                            (family, args.dataset_name, args.query_type)
                            for family, args, _ in jobs
                        ],
                        [
                            ("llava_mistral", "flickr", "image"),
                            ("llava_llama", "flickr", "image"),
                        ],
                    )

    def test_image_prior_batch_preserves_other_dataset_directions(self):
        with TemporaryDirectory() as temporary:
            jobs = multiview.batch_jobs(
                [
                    "search",
                    "--data-root", temporary,
                    "--rerank-prior-mode", "dataset_image_precomputed",
                ],
                self.batch_environment(
                    temporary,
                    DATASETS="flickr llava",
                ),
            )
        self.assertEqual(
            [
                (family, args.dataset_name, args.query_type)
                for family, args, _ in jobs
            ],
            [
                ("llava_mistral", "flickr", "image"),
                ("llava_mistral", "llava", "image"),
                ("llava_llama", "flickr", "image"),
                ("llava_llama", "llava", "image"),
            ],
        )

    def test_text_only_batch_keeps_both_flickr_directions(self):
        with TemporaryDirectory() as temporary:
            jobs = multiview.batch_jobs(
                ["search", "--data-root", temporary],
                self.batch_environment(temporary),
            )
        self.assertEqual(
            [
                (family, args.query_type)
                for family, args, _ in jobs
            ],
            [
                ("llava_mistral", "image"),
                ("llava_mistral", "text"),
                ("llava_llama", "image"),
                ("llava_llama", "text"),
            ],
        )

    def test_auto_open_domain_source_is_resolved_per_batch_job(self):
        with TemporaryDirectory() as temporary:
            jobs = multiview.batch_jobs(
                [
                    "search",
                    "--data-root", temporary,
                    "--rerank-prior-mode", "dataset_image_online",
                    "--rerank-prior-source", "auto",
                    "--rerank-prior-source-root", temporary,
                ],
                self.batch_environment(
                    temporary,
                    DATASETS="flickr llava",
                    MODEL_FAMILIES="llava_mistral",
                ),
            )
        self.assertEqual(
            [(args.dataset_name, args.rerank_prior_source) for _, args, _ in jobs],
            [("flickr", "unified"), ("llava", "infoseek")],
        )


class IndependentPriorPoolTests(unittest.TestCase):
    def test_ir_pool_uses_unique_images_only(self):
        records = Mock(return_value=[
            dict(id="a", image="/data/a.jpg", text="ignored"),
            dict(id="b", image="/data/a.jpg", text="ignored"),
            dict(id="c", image="/data/c.jpg", text="ignored"),
        ])
        with patch.dict(
            sys.modules,
            {"qwen_vl_pipeline": SimpleNamespace(dataset_records=records)},
        ):
            pool, report = adaptive._dataset_image_prior_example_pool(
                SimpleNamespace(task_type="ir", query_type="image"),
                object(),
            )
        self.assertEqual([row["id"] for row in pool], ["a", "c"])
        self.assertTrue(all(row["text"] is None for row in pool))
        self.assertEqual(report["mode"], "evaluation")
        records.assert_called_once()
        self.assertEqual(records.call_args.args[1:], ("ir", "image"))

    def test_it2t_pool_uses_query_image_text_pairs(self):
        records = Mock(return_value=[
            dict(id="q1", image={"bytes": b"one"}, text="first"),
            dict(id="q2", image={"bytes": b"two"}, text="second"),
        ])
        with patch.dict(
            sys.modules,
            {"qwen_vl_pipeline": SimpleNamespace(dataset_records=records)},
        ):
            pool, report = adaptive._dataset_image_prior_example_pool(
                SimpleNamespace(task_type="it2t", query_type="image"),
                object(),
            )
        self.assertEqual(
            [(row["id"], row["text"]) for row in pool],
            [("q1", "first"), ("q2", "second")],
        )
        self.assertEqual(report["mode"], "evaluation")
        self.assertEqual(records.call_args.args[1:], ("it2t", "query"))


class PaletteImageConversionTests(unittest.TestCase):
    @staticmethod
    def palette_image():
        image = Image.new("P", (2, 1))
        image.putpalette([255, 0, 0, 0, 255, 0] + [0, 0, 0] * 254)
        image.putdata([0, 1])
        image.info["transparency"] = b"\x00\xff"
        return image

    def test_palette_transparency_bytes_convert_without_warning(self):
        image = self.palette_image()
        expected = list(image.convert("RGBA").convert("RGB").getdata())

        conversions = (
            image_utils.palette_safe_rgb,
            qwen_vl_encoding.read_image,
            getattr(reranker_module.Reranker, "_read_image"),
        )
        for convert in conversions:
            with self.subTest(convert=convert), warnings.catch_warnings(
                record=True,
            ) as caught:
                warnings.simplefilter("always")
                actual = convert(image)

            self.assertEqual(actual.mode, "RGB")
            self.assertEqual(list(actual.getdata()), expected)
            self.assertFalse(any(
                "Palette images with Transparency expressed in bytes" in str(item.message)
                for item in caught
            ))


class DatasetImagePriorScoringTests(unittest.TestCase):
    def ranker(self):
        reranker_class = getattr(reranker_module, "Reranker")
        ranker = reranker_class.__new__(reranker_class)
        ranker.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=128),
        )
        ranker.processor = SimpleNamespace(tokenizer=FakeTokenizer())
        return ranker

    def test_fixed_and_auto_sampling_are_deterministic(self):
        ranker = self.ranker()
        sampler = IndependentPriorSampler()
        pool = [
            dict(id=str(index), image=bytes([index]), text=f"pair {index}")
            for index in range(6)
        ]
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        with (
            patch.object(ranker, DATASET_EXAMPLES_FIT, side_effect=sampler.fit),
            patch.object(ranker, DATASET_REQUEST_TOKENS, side_effect=sampler.tokens),
        ):
            fixed, fixed_config = select_examples(
                pool,
                ["target"],
                "Image <image>\n<sent>\n",
                "it2t",
                example_mode="fixed",
                examples=2,
                max_tokens=0,
                seed=7,
            )
            auto, auto_config = select_examples(
                pool,
                ["target"],
                "Image <image>\n<sent>\n",
                "it2t",
                example_mode="auto",
                examples=5,
                max_tokens=0,
                seed=7,
                progress_factory=None,
            )
        self.assertEqual(len(fixed), 2)
        self.assertEqual(fixed_config["actual_count"], 2)
        self.assertEqual(len(auto), 3)
        self.assertEqual(auto_config["actual_count"], 3)
        self.assertEqual(auto_config["token_budget_scope"], "sampling_set_total_tokens")
        self.assertEqual(auto_config["selection_version"], "dataset_image_total_tokens_v2")
        self.assertEqual(auto_config["probe_batch_size"], 1)
        self.assertEqual(auto_config["selected_tokens"], 105)
        self.assertEqual(auto_config["stop_reason"], "token_budget")
        self.assertEqual([row["id"] for row in auto], [row["id"] for row in fixed[:2]] + [auto[2]["id"]])

    def test_auto_token_count_excludes_padding_per_request(self):
        ranker = self.ranker()
        requests = [SimpleNamespace(text="first"), SimpleNamespace(text="second")]
        ranker._dataset_image_prior_requests = Mock(return_value=requests)
        ranker._batch_images = Mock(return_value=[[b"first"], [b"second"]])
        ranker._processor_batch = Mock(return_value={
            "input_ids": torch.zeros((2, 128), dtype=torch.long),
            "attention_mask": torch.tensor(
                [
                    [1] * 100 + [0] * 28,
                    [1] * 50 + [0] * 78,
                ],
                dtype=torch.long,
            ),
        })

        tokens = getattr(ranker, DATASET_REQUEST_TOKENS)(
            [SimpleNamespace(id="1"), SimpleNamespace(id="2")],
            "candidate",
            "Image <image>\n",
            "ir",
        )

        self.assertEqual(tokens, [100, 50])
        ranker._processor_batch.assert_called_once()
        self.assertFalse(ranker._processor_batch.call_args.kwargs["truncation"])

    def test_auto_reports_token_budget_exhaustion_for_first_request(self):
        ranker = self.ranker()
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        pool = [dict(id="1", image=b"image", text=None)]
        with patch.object(ranker, DATASET_REQUEST_TOKENS, return_value=[129]):
            with self.assertRaisesRegex(
                ValueError,
                "id='1', tokens=129, input_limit=128",
            ):
                select_examples(
                    pool,
                    ["target"],
                    "Image <image>\n",
                    "ir",
                    example_mode="auto",
                    examples=1,
                    max_tokens=0,
                    seed=7,
                    progress_factory=None,
                )

    def test_auto_reports_when_the_entire_pool_fits(self):
        ranker = self.ranker()
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        pool = [
            dict(id=str(index), image=bytes([index]), text=None)
            for index in range(2)
        ]
        with patch.object(
            ranker,
            DATASET_REQUEST_TOKENS,
            side_effect=lambda examples, *_args: [20] * len(examples),
        ):
            selected, sampling = select_examples(
                pool,
                ["target"],
                "Image <image>\n",
                "ir",
                example_mode="auto",
                examples=1,
                max_tokens=0,
                seed=7,
                progress_factory=None,
            )

        self.assertEqual(len(selected), 2)
        self.assertEqual(sampling["actual_count"], 2)
        self.assertEqual(sampling["selected_tokens"], 40)
        self.assertEqual(sampling["stop_reason"], "pool_exhausted")

    def test_auto_progress_tracks_selected_tokens_and_examples(self):
        ranker = self.ranker()
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        created_progress = {}

        def progress_factory(**kwargs):
            progress = FakeProgress(**kwargs)
            created_progress["value"] = progress
            return progress

        pool = [
            dict(id=str(index), image=bytes([index]), text=None)
            for index in range(4)
        ]
        with patch.object(
            ranker,
            DATASET_REQUEST_TOKENS,
            side_effect=lambda examples, *_args: [35] * len(examples),
        ):
            selected, sampling = select_examples(
                pool,
                ["target"],
                "Image <image>\n",
                "ir",
                example_mode="auto",
                examples=1,
                max_tokens=0,
                seed=7,
                probe_batch_size=2,
                progress_factory=progress_factory,
            )

        progress = created_progress["value"]
        self.assertEqual(len(selected), 3)
        self.assertEqual(progress.kwargs["total"], 128)
        self.assertEqual(progress.kwargs["unit"], "token")
        self.assertEqual(progress.updates, [35, 35, 35])
        self.assertEqual(
            progress.postfixes,
            [
                {"examples": 1, "pool": 4},
                {"examples": 2, "pool": 4},
                {"examples": 3, "pool": 4},
            ],
        )
        self.assertTrue(progress.closed)
        self.assertEqual(sampling["selected_tokens"], 105)

    def test_auto_does_not_revalidate_every_candidate_text(self):
        ranker = self.ranker()
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        pool = [
            dict(id=str(index), image=bytes([index]), text=None)
            for index in range(4)
        ]
        token_probe = Mock(side_effect=lambda examples, *_args: [35] * len(examples))
        with patch.object(ranker, DATASET_REQUEST_TOKENS, token_probe):
            select_examples(
                pool,
                ["short", "a much longer candidate", "medium candidate"],
                "Image <image>\n",
                "ir",
                example_mode="auto",
                examples=1,
                max_tokens=0,
                seed=7,
                probe_batch_size=2,
                progress_factory=None,
            )

        self.assertEqual(token_probe.call_count, 2)

    def test_fixed_source_count_selects_all_examples_in_probe_batches(self):
        ranker = self.ranker()
        select_examples = getattr(ranker, SELECT_DATASET_EXAMPLES)
        pool = [
            dict(id=str(index), image=bytes([index]), text=f"pair {index}")
            for index in range(5)
        ]
        with patch.object(
            ranker,
            DATASET_EXAMPLES_FIT,
            return_value=True,
        ) as fit:
            selected, sampling = select_examples(
                pool,
                ["target"],
                "Image <image>\n<sent>\n",
                "it2t",
                example_mode="fixed",
                examples=5,
                max_tokens=0,
                seed=7,
                probe_batch_size=2,
            )
        self.assertEqual(len(selected), 5)
        self.assertEqual(sampling["actual_count"], 5)
        self.assertEqual(fit.call_args.args[-1], 2)

    def test_image_prior_averages_probabilities_before_log_and_returns_nll(self):
        ranker = self.ranker()
        examples = [
            dict(id="1", image=b"one"),
            dict(id="2", image=b"two"),
        ]

        def token_log_probs(requests, **_kwargs):
            if requests[0].candidate_id == "a":
                return (
                    [torch.tensor([math.log(0.9), math.log(0.8)]),
                     torch.tensor([math.log(0.1), math.log(0.6)])],
                    [torch.tensor([11, 12]), torch.tensor([11, 12])],
                )
            return (
                [torch.tensor([math.log(0.4), math.log(0.5)]),
                 torch.tensor([math.log(0.2), math.log(0.5)])],
                [torch.tensor([21, 22]), torch.tensor([21, 22])],
            )

        with patch.object(
            ranker,
            CAPTION_TOKEN_LOG_PROBS,
            side_effect=token_log_probs,
        ) as log_probs:
            values = getattr(ranker, DATASET_PRIOR_NLL)(
                [("a", "target-a"), ("b", "target-b")],
                "Describe the image. ",
                examples,
                "ir",
                batch_size=2,
            )
        self.assertAlmostEqual(values[0], -(math.log(0.5) + math.log(0.7)) / 2)
        self.assertAlmostEqual(values[1], -(math.log(0.3) + math.log(0.5)) / 2)
        self.assertEqual(log_probs.call_count, 2)

    def test_image_prior_rejects_misaligned_target_token_ids(self):
        ranker = self.ranker()
        examples = [dict(id="1", image=b"one"), dict(id="2", image=b"two")]
        log_prob_batches = iter((
            ([torch.tensor([math.log(0.5), math.log(0.5)])], [torch.tensor([11, 12])]),
            ([torch.tensor([math.log(0.5), math.log(0.5)])], [torch.tensor([11, 13])]),
        ))
        with patch.object(
            ranker,
            CAPTION_TOKEN_LOG_PROBS,
            side_effect=lambda requests, **_kwargs: next(log_prob_batches),
        ):
            with self.assertRaisesRegex(ValueError, "different target token IDs"):
                getattr(ranker, DATASET_PRIOR_NLL)(
                    [("a", "target-a")],
                    "Describe the image. ",
                    examples,
                    "ir",
                    batch_size=1,
                )

    def test_image_prior_is_stable_for_tiny_probabilities(self):
        ranker = self.ranker()
        examples = [dict(id="1", image=b"one"), dict(id="2", image=b"two")]
        ids = [torch.tensor([11])]
        log_prob_batches = iter((
            ([torch.tensor([math.log(1e-20)])], ids),
            ([torch.tensor([math.log(3e-20)])], ids),
        ))
        with patch.object(
            ranker,
            CAPTION_TOKEN_LOG_PROBS,
            side_effect=lambda requests, **_kwargs: next(log_prob_batches),
        ):
            values = getattr(ranker, DATASET_PRIOR_NLL)(
                [("a", "target-a")],
                "Describe the image. ",
                examples,
                "ir",
                batch_size=1,
            )
        self.assertTrue(math.isfinite(values[0]))
        self.assertAlmostEqual(values[0], -math.log(2e-20), places=6)

    def test_prior_cache_accepts_signed_log_likelihood(self):
        entries = [{
            "key": "candidate",
            "text_sha256": hashlib.sha256(b"target-a").hexdigest(),
            "mean_nll": -1.5,
        }]
        scores = prior_cache._validated_scores(entries, [("candidate", "target-a")])
        self.assertEqual(scores, {"candidate": -1.5})

    def test_target_token_log_probabilities_align_next_token_logits(self):
        logits = torch.full((1, 4, 4), -10.0)
        logits[0, 1] = torch.zeros(4)
        logits[0, 2] = torch.tensor([0.0, 0.0, 0.0, 2.0])
        labels = torch.tensor([[-100, -100, 2, 3]])
        attention_mask = torch.ones((1, 4), dtype=torch.long)

        log_probs, target_ids = getattr(reranker_module, TARGET_TOKEN_LOG_PROBABILITIES)(
            logits, labels, attention_mask,
        )

        self.assertEqual(target_ids[0].tolist(), [2, 3])
        expected = torch.tensor([
            -math.log(4.0),
            2.0 - math.log(3.0 + math.exp(2.0)),
        ])
        self.assertTrue(torch.allclose(log_probs[0], expected))

    def test_it2t_request_contains_paired_text_and_image(self):
        ranker = self.ranker()
        example = dict(id="q", image=b"image", text="sample sentence")
        requests = getattr(ranker, DATASET_PRIOR_REQUESTS)(
            "candidate",
            "candidate target",
            "Image <image>\n<sent>\nGenerate: ",
            [example],
            "it2t",
        )
        self.assertIn("sample sentence", requests[0].text)
        self.assertIn("candidate target", requests[0].text)
        self.assertEqual(requests[0].images, (b"image",))

    def test_online_and_precomputed_prior_formulas_match(self):
        ranker = self.ranker()
        ranker.text_map = {"a": "target-a", "b": "target-b"}
        examples = [
            dict(id="1", image=b"one"),
            dict(id="2", image=b"two"),
        ]
        batch_requests = [
            reranker_module.RerankRequest("a", "query-target-a", (b"query",), "query-"),
            reranker_module.RerankRequest("b", "query-target-b", (b"query",), "query-"),
        ]
        with patch.object(
            ranker,
            CAPTION_TOKEN_LOG_PROBS,
            side_effect=lambda requests, **_kwargs: (
                [
                    torch.tensor([math.log(0.8), math.log(0.6)])
                    for _ in requests
                ],
                [
                    torch.tensor([100 if item.candidate_id == "a" else 200,
                                  (100 if item.candidate_id == "a" else 200) + 1])
                    for item in requests
                ],
            ),
        ):
            precomputed = getattr(ranker, DATASET_PRIOR_NLL)(
                [("a", "target-a"), ("b", "target-b")],
                "Describe the image. ",
                examples,
                "ir",
                batch_size=2,
            )
            online = getattr(ranker, DATASET_PRIOR_SCORER)(
                batch_requests,
                "Describe the image. ",
                examples,
                "ir",
                batch_size=2,
            )
        self.assertEqual(online, precomputed)

    def test_modify_single_adds_cached_image_prior_nll(self):
        ranker = self.ranker()
        request = reranker_module.RerankRequest(
            "candidate", "prefixcandidate text", (b"image",), "prefix",
        )
        ranker.text_map = {"candidate": "candidate text"}
        ranker._caption_prior_texts = {"candidate": "candidate text"}
        setattr(ranker, "_requests", Mock(return_value=[request]))
        setattr(ranker, CAPTION_SCORES, Mock(return_value=[2.0]))
        prior_scores = {prior_cache.candidate_key("candidate"): 1.5}
        with (
            patch.object(reranker_module, CONFIGURE_RERANK_PROCESSOR),
            patch.object(reranker_module, QUERY_PROGRESS, side_effect=lambda items, _observer: items),
            patch.object(reranker_module, CANDIDATE_PROGRESS, side_effect=lambda items: items),
        ):
            result = getattr(ranker, BATCH_RERANK)(
                {"query": {"candidate": 1.0}},
                "ir",
                "prefix",
                1,
                "what_caption_generation",
                SimpleNamespace(reps_loc="after_pad"),
                rerank_num=1,
                caption=True,
                modify_type="modify_single",
                prior_mode="dataset_image_precomputed",
                prior_scores=prior_scores,
            )
        self.assertAlmostEqual(result["query"]["candidate"], -0.5)

    def test_image_prior_nll_penalizes_higher_example_likelihood(self):
        ranker = self.ranker()
        requests = [
            reranker_module.RerankRequest(
                candidate, f"prefix{candidate} text", (b"image",), "prefix",
            )
            for candidate in ("a", "b")
        ]
        ranker._caption_prior_texts = {
            "a": "a text",
            "b": "b text",
        }
        setattr(ranker, "_requests", Mock(return_value=requests))
        setattr(ranker, CAPTION_SCORES, Mock(return_value=[2.0, 2.0]))
        prior_scores = {
            prior_cache.candidate_key("a"): 1.0,
            prior_cache.candidate_key("b"): 2.0,
        }
        with (
            patch.object(reranker_module, CONFIGURE_RERANK_PROCESSOR),
            patch.object(reranker_module, QUERY_PROGRESS, side_effect=lambda items, _observer: items),
            patch.object(reranker_module, CANDIDATE_PROGRESS, side_effect=lambda items: items),
        ):
            result = getattr(ranker, BATCH_RERANK)(
                {"query": {"a": 1.0, "b": 1.0}},
                "ir",
                "prefix",
                2,
                "what_caption_generation",
                SimpleNamespace(reps_loc="after_pad"),
                rerank_num=2,
                caption=True,
                modify_type="modify_single",
                prior_mode="dataset_image_precomputed",
                prior_scores=prior_scores,
            )
        self.assertEqual(list(result["query"]), ["b", "a"])
        self.assertAlmostEqual(result["query"]["b"], 0.0)
        self.assertAlmostEqual(result["query"]["a"], -1.0)

    def test_text_only_modify_single_branch_is_unchanged(self):
        ranker = self.ranker()
        request = reranker_module.RerankRequest(
            "candidate", "prefixcandidate text", (b"image",), "prefix", "prefix",
        )
        setattr(ranker, "_requests", Mock(return_value=[request]))
        setattr(
            ranker,
            CAPTION_SCORES,
            Mock(side_effect=lambda _requests, text_only=False: [1.5] if text_only else [2.0]),
        )
        with (
            patch.object(reranker_module, CONFIGURE_RERANK_PROCESSOR),
            patch.object(reranker_module, QUERY_PROGRESS, side_effect=lambda items, _observer: items),
            patch.object(reranker_module, CANDIDATE_PROGRESS, side_effect=lambda items: items),
        ):
            result = getattr(ranker, BATCH_RERANK)(
                {"query": {"candidate": 1.0}},
                "ir",
                "prefix",
                1,
                "what_caption_generation",
                SimpleNamespace(reps_loc="after_pad"),
                rerank_num=1,
                caption=True,
                modify_type="modify_single",
                prior_mode="text_only",
            )
        self.assertAlmostEqual(result["query"]["candidate"], -0.5)

    def test_precomputed_and_online_preparation_share_example_set(self):
        ranker = object.__new__(reranker_module.Reranker)
        ranker.text_map = {"candidate": "candidate text"}
        ranker.query_type = "image"
        ranker.data_name = "remuq"
        ranker.model = SimpleNamespace()
        ranker.processor = SimpleNamespace()
        selected = [dict(id="q", image=b"image", text="paired sentence")]
        sampling = dict(mode="fixed", requested_count=1, actual_count=1, seed=42)
        manifest = [dict(id="q", image={"kind": "bytes", "sha256": "a" * 64},
                         text_sha256="b" * 64)]
        setattr(ranker, "_caption_template", Mock(return_value="Image <image>\n<sent>\n"))
        setattr(ranker, SELECT_DATASET_EXAMPLES, Mock(return_value=(selected, sampling)))
        setattr(ranker, "_dataset_image_prior_manifest", Mock(return_value=manifest))
        training = SimpleNamespace(task_type="it2t", fp16=False)
        data = SimpleNamespace(reps_loc="after_pad", dataset_split="test")
        model = SimpleNamespace(model_name_or_path="model")
        with (
            patch.object(reranker_module, CONFIGURE_RERANK_PROCESSOR),
            patch.object(
                reranker_module,
                PRIOR_METADATA,
                return_value={"scoring": "dataset_image_pair_mean_token_probability_nll_v1"},
            ),
            patch.object(
                reranker_module,
                LOAD_OR_BUILD_PRIOR_CACHE,
                return_value=({"candidate": 1.0}, {"cache_hit": False}),
            ) as cache_builder,
        ):
            precomputed = getattr(ranker, PREPARE_CAPTION_PRIOR_CACHE)(
                data, training, model,
                SimpleNamespace(
                    modify_type="modify_single",
                    use_rerank_prior_cache=True,
                    rerank_prior_cache_dir="cache",
                    rerank_prior_mode="dataset_image_precomputed",
                ),
                rerank_prompt_type="what_caption_generation",
                prior_mode="dataset_image_precomputed",
                example_pool=selected,
                example_mode="fixed",
                examples=1,
            )
        self.assertEqual(precomputed["execution"], "precomputed")
        self.assertTrue(cache_builder.called)
        self.assertEqual(getattr(ranker, "_caption_prior_mode"), "dataset_image_precomputed")
        self.assertEqual(getattr(ranker, "_caption_prior_examples"), selected)

        setattr(ranker, SELECT_DATASET_EXAMPLES, Mock(return_value=(selected, sampling)))
        with (
            patch.object(reranker_module, CONFIGURE_RERANK_PROCESSOR),
            patch.object(
                reranker_module,
                PRIOR_METADATA,
                return_value={"scoring": "dataset_image_pair_mean_token_probability_nll_v1"},
            ),
            patch.object(reranker_module, LOAD_OR_BUILD_PRIOR_CACHE) as unused_cache,
        ):
            online = getattr(ranker, PREPARE_CAPTION_PRIOR_CACHE)(
                data, training, model,
                SimpleNamespace(
                    modify_type="modify_single",
                    use_rerank_prior_cache=False,
                    rerank_prior_cache_dir="cache",
                    rerank_prior_mode="dataset_image_online",
                ),
                rerank_prompt_type="what_caption_generation",
                prior_mode="dataset_image_online",
                example_pool=selected,
                example_mode="fixed",
                examples=1,
            )
        self.assertEqual(online["execution"], "online")
        unused_cache.assert_not_called()

    def test_online_prior_reuses_unique_candidates_within_run(self):
        ranker = self.ranker()
        ranker.text_map = {"a": "target-a", "b": "target-b", "c": "target-c"}
        ranker._caption_prior_texts = dict(ranker.text_map)
        ranker.prior_cache_report = {"example_manifest": [{"id": "example"}]}
        first_run = {
            "q1": {"a": 0.9, "b": 0.8},
            "q2": {"b": 0.95, "a": 0.7},
        }
        second_run = {"q3": {"c": 0.9, "b": 0.8}}
        score_calls = []

        def score(candidates, *_args, **_kwargs):
            score_calls.append([candidate_id for candidate_id, _ in candidates])
            return [
                detailed_prior({"a": 1.0, "b": 2.0, "c": 3.0}[candidate_id])
                for candidate_id, _ in candidates
            ]

        with (
            patch.object(ranker, DATASET_PRIOR_DETAILS, side_effect=score),
            patch.object(reranker_module, "_is_main_process", return_value=False),
        ):
            first = getattr(ranker, PREPARE_ONLINE_PRIOR)(
                first_run, 2, "prefix", [{"id": "example"}], "ir",
                "dataset_image_online", 2,
            )
            second = getattr(ranker, PREPARE_ONLINE_PRIOR)(
                second_run, 2, "prefix", [{"id": "example"}], "ir",
                "dataset_image_online", 2,
            )

        self.assertIs(first, second)
        self.assertEqual(
            first,
            {
                prior_cache.candidate_key("a"): 1.0,
                prior_cache.candidate_key("b"): 2.0,
                prior_cache.candidate_key("c"): 3.0,
            },
        )
        self.assertEqual(score_calls, [["a", "b"], ["c"]])
        report = ranker._caption_prior_online_report
        self.assertEqual(report["candidate_occurrences"], 6)
        self.assertEqual(report["unique_candidates"], 3)
        self.assertEqual(report["computed_candidates"], 3)
        self.assertEqual(report["reused_candidates"], 3)
        self.assertEqual(report["cache_hit_rate"], 0.5)
        self.assertEqual(
            ranker.prior_cache_report["online_memoization"],
            report,
        )

    def test_online_prior_merges_candidates_across_rank_packets(self):
        key_a = prior_cache.candidate_key("a")
        key_b = prior_cache.candidate_key("b")
        key_c = prior_cache.candidate_key("c")
        candidates, occurrences = (
            reranker_module.Reranker._merge_online_prior_candidate_packets([
                {
                    "error": None,
                    "signature": "same",
                    "occurrences": 3,
                    "candidates": [(key_a, "a"), (key_b, "b")],
                },
                {
                    "error": None,
                    "signature": "same",
                    "occurrences": 2,
                    "candidates": [(key_b, "b"), (key_c, "c")],
                },
            ])
        )
        self.assertEqual(occurrences, 5)
        self.assertEqual(candidates, sorted([
            (key_a, "a"), (key_b, "b"), (key_c, "c"),
        ]))
        with self.assertRaisesRegex(ValueError, "configuration"):
            reranker_module.Reranker._merge_online_prior_candidate_packets([
                {
                    "error": None, "signature": "left", "occurrences": 1,
                    "candidates": [(key_a, "a")],
                },
                {
                    "error": None, "signature": "right", "occurrences": 1,
                    "candidates": [(key_b, "b")],
                },
            ])

    def test_online_prior_partitions_unique_candidates_across_ranks(self):
        ranker = self.ranker()
        ranker.text_map = {"a": "target-a", "b": "target-b"}
        ranker._caption_prior_texts = dict(ranker.text_map)
        key_a = prior_cache.candidate_key("a")
        key_b = prior_cache.candidate_key("b")
        candidates = [(key_a, "a"), (key_b, "b")]
        score = Mock(return_value=[detailed_prior(2.0)])

        def gather(packet):
            return [
                {
                    "error": None,
                    "entries": [(key_a, 1.0, detailed_prior(1.0))],
                    "seconds": 0.25,
                },
                packet,
            ]

        with (
            patch.object(reranker_module.dist, "is_available", return_value=True),
            patch.object(reranker_module.dist, "is_initialized", return_value=True),
            patch.object(reranker_module.dist, "get_rank", return_value=1),
            patch.object(reranker_module.dist, "get_world_size", return_value=2),
            patch.object(ranker, DATASET_PRIOR_DETAILS, score),
            patch.object(ranker, "_exchange_online_prior_packets", side_effect=gather),
        ):
            scores, _, seconds = ranker._score_online_prior_candidates(
                candidates, "prefix", [{"id": "example"}], "ir", 1,
            )

        self.assertEqual(scores, {key_a: 1.0, key_b: 2.0})
        self.assertEqual(seconds, 0.25)
        self.assertEqual(
            score.call_args.args[0],
            [("b", "target-b")],
        )

    def test_online_prior_collective_error_fails_every_rank(self):
        ranker = self.ranker()
        ranker.text_map = {"a": "target-a"}
        ranker._caption_prior_texts = dict(ranker.text_map)
        key_a = prior_cache.candidate_key("a")

        def gather(packet):
            return [
                {
                    "error": "rank 0: RuntimeError: failed",
                    "entries": [],
                    "seconds": 0.1,
                },
                packet,
            ]

        with (
            patch.object(reranker_module.dist, "is_available", return_value=True),
            patch.object(reranker_module.dist, "is_initialized", return_value=True),
            patch.object(reranker_module.dist, "get_rank", return_value=1),
            patch.object(reranker_module.dist, "get_world_size", return_value=2),
            patch.object(
                ranker,
                DATASET_PRIOR_DETAILS,
                return_value=[detailed_prior(1.0)],
            ),
            patch.object(ranker, "_exchange_online_prior_packets", side_effect=gather),
        ):
            with self.assertRaisesRegex(RuntimeError, "rank 0"):
                ranker._score_online_prior_candidates(
                    [(key_a, "a")], "prefix", [{"id": "example"}], "ir", 1,
                )

    def test_online_prior_rejects_candidate_text_changed_after_prepare(self):
        ranker = self.ranker()
        ranker.text_map = {"a": "new target"}
        ranker._caption_prior_texts = {"a": "prepared target"}
        key_a = prior_cache.candidate_key("a")
        with patch.object(
            ranker,
            "_exchange_online_prior_packets",
            side_effect=lambda packet: [packet],
        ):
            with self.assertRaisesRegex(RuntimeError, "differs from the prepared snapshot"):
                ranker._score_online_prior_candidates(
                    [(key_a, "a")], "prefix", [{"id": "example"}], "ir", 1,
                )

    def test_caption_rerank_uses_online_memo_when_context_is_supplied(self):
        ranker = self.ranker()
        ranker.query_type = "image"
        ranker._caption_prior_mode = "dataset_image_online"
        ranker._caption_prior_template = "prefix"
        ranker._caption_prior_examples = [{"id": "example"}]
        search_args = SimpleNamespace(
            modify_type="modify_single",
            use_rerank_prior_cache=False,
            rerank_prior_mode="dataset_image_online",
            rerank_prior_cache_dir=None,
            ranker_llava_image_mode=None,
        )
        online_scores = {prior_cache.candidate_key("a"): 1.0}
        with (
            patch.object(ranker, "_caption_template", return_value="prefix"),
            patch.object(
                ranker,
                PREPARE_ONLINE_PRIOR,
                return_value=online_scores,
            ) as prepare,
            patch.object(ranker, BATCH_RERANK, return_value={}) as batch_rerank,
        ):
            ranker.caption_generation_rerank(
                {"query": {"a": 1.0}},
                "pointwise",
                1,
                SimpleNamespace(reps_loc="after_pad"),
                SimpleNamespace(task_type="ir", fp16=False),
                SimpleNamespace(model_name_or_path="ranker"),
                search_args,
                distributed_context=SimpleNamespace(is_distributed=True),
            )

        prepare.assert_called_once()
        self.assertEqual(batch_rerank.call_args.kwargs["prior_scores"], online_scores)
        self.assertIsNone(batch_rerank.call_args.kwargs["prior_scorer"])

    def test_adaptive_dispatch_passes_distributed_context_to_caption_rerank(self):
        ranker = Mock()
        ranker.caption_generation_rerank.return_value = {}
        context = SimpleNamespace(is_distributed=True, is_main=True)
        args = SimpleNamespace(
            rerank_batch_size=1,
            rerank_template="caption_generation",
            modify_type="modify_single",
            use_rerank_prior_cache=False,
            rerank_prior_cache_dir=None,
            rerank_prior_mode="dataset_image_online",
            ranker_llava_image_mode=None,
            rerank_type="pointwise",
            rerank_num=2,
        )
        adaptive._dispatch_stage3_rerank(
            ranker,
            {},
            args,
            SimpleNamespace(),
            SimpleNamespace(),
            SimpleNamespace(),
            distributed_context=context,
        )
        self.assertIs(
            ranker.caption_generation_rerank.call_args.kwargs["distributed_context"],
            context,
        )

    def test_prior_metadata_keeps_legacy_text_only_shape(self):
        model = SimpleNamespace(
            config=SimpleNamespace(),
            dtype="float16",
            use_output_embedding_cluster=False,
        )
        tokenizer = SimpleNamespace(
            backend_tokenizer=None,
            get_vocab=lambda: {"a": 0},
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            padding_side="left",
            truncation_side="right",
            model_max_length=32,
            chat_template=None,
            init_kwargs={},
        )
        processor = SimpleNamespace(tokenizer=tokenizer)
        model_args = SimpleNamespace(model_name_or_path="model", lora=False)
        data_args = SimpleNamespace(dataset_split="test")
        candidates = [("key", "candidate")]
        legacy = prior_cache.prior_metadata(
            model, processor, model_args,
            SimpleNamespace(task_type="ir", fp16=False),
            data_args,
            dataset="flickr",
            query_type="image",
            template_name="what_caption_generation",
            prefix="Image <image>\n",
            candidates=candidates,
        )
        self.assertEqual(legacy["scoring"], "existing_text_only_mean_target_nll_v1")
        self.assertNotIn("prior_mode", legacy)
        self.assertNotIn("image_processing", legacy)
        image_mode = prior_cache.prior_metadata(
            model, processor, model_args,
            SimpleNamespace(task_type="ir", fp16=False),
            data_args,
            dataset="flickr",
            query_type="image",
            template_name="what_caption_generation",
            prefix="Image <image>\n",
            candidates=candidates,
            prior_mode="dataset_image_precomputed",
            example_manifest=[{"id": "1"}],
            example_sampling={"mode": "fixed"},
            image_mode="anyres",
            example_source={
                "mode": "open_domain",
                "source": "laion",
                "root": "/data/LAION-115M",
                "selected_count": 1,
            },
        )
        self.assertEqual(
            image_mode["scoring"],
            "dataset_image_mean_token_probability_nll_v1",
        )
        self.assertEqual(image_mode["prior_mode"], "dataset_image_precomputed")
        self.assertEqual(image_mode["example_count"], 1)
        self.assertEqual(image_mode["example_source"]["source"], "laion")
        self.assertEqual(image_mode["image_processing"]["image_mode"], "anyres")
        total_token_budget = prior_cache.prior_metadata(
            model, processor, model_args,
            SimpleNamespace(task_type="ir", fp16=False),
            data_args,
            dataset="flickr",
            query_type="image",
            template_name="what_caption_generation",
            prefix="Image <image>\n",
            candidates=candidates,
            prior_mode="dataset_image_precomputed",
            example_manifest=[{"id": "1"}],
            example_sampling={
                "mode": "auto",
                "token_budget_scope": "sampling_set_total_tokens",
                "selected_tokens": 96,
            },
            image_mode="anyres",
        )
        self.assertNotEqual(
            prior_cache.fingerprint(image_mode),
            prior_cache.fingerprint(total_token_budget),
        )

    def test_image_preprocessing_changes_dataset_image_cache_key(self):
        tokenizer = SimpleNamespace(
            backend_tokenizer=None,
            get_vocab=lambda: {"a": 0},
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            padding_side="left",
            truncation_side="right",
            model_max_length=32,
            chat_template=None,
            init_kwargs={},
        )
        processor = SimpleNamespace(
            tokenizer=tokenizer,
            image_processor=SimpleNamespace(
                to_dict=lambda: {
                    "size": {"shortest_edge": 336},
                    "min_pixels": 100,
                    "max_pixels": 200,
                },
            ),
        )
        model = SimpleNamespace(
            config=SimpleNamespace(),
            dtype="float16",
            use_output_embedding_cluster=False,
        )
        model_args = SimpleNamespace(model_name_or_path="model", lora=False)
        data_args = SimpleNamespace(dataset_split="test")
        common = dict(
            model=model,
            processor=processor,
            model_args=model_args,
            training_args=SimpleNamespace(task_type="ir", fp16=False),
            data_args=data_args,
            dataset="flickr",
            query_type="image",
            template_name="what_caption_generation",
            prefix="Image <image>\n",
            candidates=[("key", "candidate")],
            prior_mode="dataset_image_precomputed",
            example_manifest=[{"id": "1"}],
            example_sampling={"mode": "fixed"},
        )
        anyres = prior_cache.prior_metadata(**common, image_mode="anyres")
        base = prior_cache.prior_metadata(**common, image_mode="base")
        self.assertNotEqual(
            prior_cache.fingerprint(anyres),
            prior_cache.fingerprint(base),
        )
        processor.image_processor = SimpleNamespace(
            to_dict=lambda: {
                "size": {"shortest_edge": 224},
                "min_pixels": 100,
                "max_pixels": 200,
            },
        )
        resized = prior_cache.prior_metadata(**common, image_mode="anyres")
        self.assertNotEqual(
            prior_cache.fingerprint(anyres),
            prior_cache.fingerprint(resized),
        )
        examples = [{"id": "1"}, {"id": "2"}]
        forward = prior_cache.prior_metadata(
            **{**common, "example_manifest": examples},
            image_mode="anyres",
        )
        reversed_examples = prior_cache.prior_metadata(
            **{**common, "example_manifest": list(reversed(examples))},
            image_mode="anyres",
        )
        it2t = prior_cache.prior_metadata(
            **{
                **common,
                "training_args": SimpleNamespace(task_type="it2t", fp16=False),
                "example_manifest": examples,
            },
            image_mode="anyres",
        )
        self.assertNotEqual(
            prior_cache.fingerprint(forward),
            prior_cache.fingerprint(reversed_examples),
        )
        self.assertNotEqual(
            prior_cache.fingerprint(forward),
            prior_cache.fingerprint(it2t),
        )

    def test_open_domain_cache_path_identifies_source_and_count(self):
        metadata = {
            "model": {"path": "/models/ranker"},
            "dataset": "flickr",
            "split": "test",
            "example_source": {
                "mode": "open_domain",
                "source": "laion",
                "root": "/data/LAION-115M",
                "selected_count": 1000,
            },
        }
        path = prior_cache.prior_cache_path(
            Path("/cache"),
            metadata,
            "a" * 64,
        )
        self.assertIn("prior-laion-n1000-", path.as_posix())
        changed = {
            **metadata,
            "example_source": {
                **metadata["example_source"],
                "root": "/data/other-laion",
            },
        }
        self.assertNotEqual(
            path,
            prior_cache.prior_cache_path(
                Path("/cache"),
                changed,
                "a" * 64,
            ),
        )


class PriorValidationAndShellTests(unittest.TestCase):
    def test_source_manifest_is_written_with_readable_provenance(self):
        with TemporaryDirectory() as temporary:
            path = multiview.write_prior_source_manifest(
                Path(temporary),
                {
                    "example_sampling": {"actual_count": 2},
                    "example_manifest": [{"id": "example"}],
                },
                {
                    "mode": "open_domain",
                    "source": "infoseek",
                    "root": "/data/InfoSeek_MBEIR_test_1000",
                    "selected_count": 2,
                },
                [{"id": "infoseek:q1"}],
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path.name, "prior_source_manifest.json")
        self.assertEqual(payload["source"]["source"], "infoseek")
        self.assertEqual(payload["source_records"][0]["id"], "infoseek:q1")

    def test_validation_rejects_wrong_template_and_task(self):
        with self.assertRaisesRegex(ValueError, "support only what_caption_generation"):
            prior_cache.validate_rerank_prior_options(
                "dataset_image_online", "modify_single",
                "detailed_caption_generation", "ir", "image",
            )
        with self.assertRaisesRegex(ValueError, "support only image-to-text IR and it2t"):
            prior_cache.validate_rerank_prior_options(
                "dataset_image_online", "modify_single",
                "what_caption_generation", "tbpr", "text",
            )
        with self.assertRaisesRegex(ValueError, "support only image-to-text IR and it2t"):
            prior_cache.validate_rerank_prior_options(
                "dataset_image_online", "no",
                "what_caption_generation", "ir", "text",
            )

    def test_validation_reports_pointwise_and_modify_requirements_separately(self):
        with self.assertRaisesRegex(ValueError, "require pointwise reranking"):
            prior_cache.validate_rerank_prior_options(
                "dataset_image_online", "modify_single",
                "what_caption_generation", "ir", "image",
                rerank_type="listwise",
            )
        with self.assertRaisesRegex(ValueError, "require modify_single scoring"):
            prior_cache.validate_rerank_prior_options(
                "dataset_image_online", "no",
                "what_caption_generation", "ir", "image",
            )

    def test_shell_exposes_prior_controls(self):
        script = (ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview.sh").read_text(
            encoding="utf-8",
        )
        for value in (
            "RERANK_PRIOR_MODE",
            "RERANK_PRIOR_EXAMPLE_MODE",
            "RERANK_PRIOR_EXAMPLES",
            "RERANK_PRIOR_EXAMPLE_MAX_TOKENS",
            "RERANK_PRIOR_SEED",
            "RERANK_PRIOR_CACHE_DIR",
            "RERANK_PRIOR_SOURCE",
            "RERANK_PRIOR_SOURCE_ROOT",
            "RERANK_PRIOR_SOURCE_LIMIT",
            "--rerank-prior-mode",
            "--rerank-prior-example-mode",
            "--rerank-prior-source",
            "--rerank-prior-source-root",
            "--rerank-prior-source-limit",
        ):
            self.assertIn(value, script)

    def test_image_prior_launcher_defaults_to_generated_image_mode(self):
        script = (
            ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview_image_prior.sh"
        ).read_text(encoding="utf-8")
        for value in (
            'PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/mllm_retrieval/bin/python}"',
            'DEEPSPEED_BIN="${DEEPSPEED_BIN:-/opt/conda/envs/mllm_retrieval/bin/deepspeed}"',
            'DATASETS="${DATASETS:-flickr llava remuq}"',
            'MODEL_FAMILY=llava_mistral',
            'export STOP_AFTER_STAGE2=false',
            'QUERY_TYPE="${QUERY_TYPE:-image}"',
            'RERANK_TEMPLATE="${RERANK_TEMPLATE:-what_caption_generation}"',
            'MODIFY_TYPE="${MODIFY_TYPE:-modify_single}"',
            'RERANK_PRIOR_MODE="${RERANK_PRIOR_MODE:-generated_image_precomputed}"',
            'RERANK_PRIOR_EXAMPLE_MODE="${RERANK_PRIOR_EXAMPLE_MODE:-fixed}"',
            'RERANK_PRIOR_EXAMPLES="${RERANK_PRIOR_EXAMPLES:-2}"',
            'RERANK_PRIOR_EXAMPLE_MAX_TOKENS='
            '"${RERANK_PRIOR_EXAMPLE_MAX_TOKENS:-0}"',
            'RERANK_PRIOR_SEED="${RERANK_PRIOR_SEED:-42}"',
            "generated_image_precomputed|generated_image_online|text_only)",
            "dataset_image_precomputed|dataset_image_online)",
            'RERANK_PRIOR_SOURCE="${RERANK_PRIOR_SOURCE:-auto}"',
            'RERANK_PRIOR_SOURCE_LIMIT="${RERANK_PRIOR_SOURCE_LIMIT:-1000}"',
            'target_launcher="three_stage_retrieval_pipeline_multiview_generated_image_prior.sh"',
            'target_launcher="three_stage_retrieval_pipeline_multiview.sh"',
            'command -v "$DEEPSPEED_BIN"',
            'exec bash "$SCRIPT_DIR/$target_launcher" "$@"',
        ):
            self.assertIn(value, script)
        generated_route = script.split(
            "generated_image_precomputed|generated_image_online|text_only)",
            1,
        )[1].split(";;", 1)[0]
        self.assertNotIn("RERANK_PRIOR_SOURCE", generated_route)

    def test_image_prior_launcher_uses_all_views_mean_first(self):
        script = (
            ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview_image_prior.sh"
        ).read_text(encoding="utf-8")
        for value in (
            "export RETRIEVAL_ORDER=mean_first",
            "export STAGE1_METHOD=dense",
            "export STAGE2_SCORER=mean_views_with_whole",
            "export STAGE2_SCORERS=",
            "export VIEW_SELECTION_MODE=all",
            "export USE_HIERARCHICAL_VIEWS=true",
            "export VIEW_SELECTION_SAMPLING_POLICY=legacy",
        ):
            self.assertIn(value, script)


if __name__ == "__main__":
    unittest.main()
