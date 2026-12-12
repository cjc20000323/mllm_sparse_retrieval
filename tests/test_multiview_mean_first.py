from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from importlib import import_module
import pickle
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

multiview = import_module("three_stage_retrieval_pipeline_multiview")
adaptive_views = import_module("adaptive_views")
adaptive_api = import_module("three_stage_retrieval_pipeline_adaptive_views")
adaptive_view_encoding = import_module("adaptive_view_encoding")
qwen_pipeline = import_module("qwen_vl_pipeline")


class MeanFirstArgumentsTests(unittest.TestCase):
    def base_argv(self, *extra):
        return [
            "encode",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            *extra,
        ]

    def search_argv(self, *extra):
        return [
            "search",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--ranker-model-name-or-path", "ranker",
            *extra,
        ]

    def test_default_remains_three_stage(self):
        args = multiview.arguments(self.base_argv())
        self.assertEqual(args.retrieval_order, multiview.THREE_STAGE)
        self.assertEqual(args.stage2_scorers, ("aligned",))
        self.assertEqual(args.stage2_scorer, "aligned")

    def test_stage2_scorers_accepts_a_space_separated_list(self):
        args = multiview.arguments(self.base_argv(
            "--stage2-scorers", "mean_views", "aligned", "maxsim",
        ))
        self.assertEqual(args.stage2_scorers, ("mean_views", "aligned", "maxsim"))
        self.assertEqual(args.stage2_scorer, "mean_views")

    def test_stage2_scorer_cannot_be_repeated(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--stage2-scorer", "aligned",
                    "--stage2-scorer", "mean_views",
                ))

    def test_stage2_scorer_and_list_cannot_be_combined(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--stage2-scorer", "aligned",
                    "--stage2-scorers", "mean_views",
                ))

    def test_stage2_scorers_option_cannot_be_repeated(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--stage2-scorers", "aligned",
                    "--stage2-scorers", "mean_views",
                ))

    def test_duplicate_values_in_stage2_scorer_list_are_rejected(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--stage2-scorers", "aligned", "aligned",
                ))

    def test_ranker_model_paths_accepts_a_space_separated_list(self):
        args = multiview.arguments(self.base_argv(
            "--ranker-model-name-or-paths", "ranker-a", "ranker-b",
        ))
        self.assertEqual(
            args.ranker_model_name_or_paths,
            (str(Path("ranker-a").resolve()), str(Path("ranker-b").resolve())),
        )
        self.assertEqual(
            args.ranker_model_name_or_path,
            str(Path("ranker-a").resolve()),
        )

    def test_single_ranker_model_path_remains_supported(self):
        args = multiview.arguments(self.base_argv(
            "--ranker-model-name-or-path", "ranker-a",
        ))
        self.assertEqual(
            args.ranker_model_name_or_paths,
            (str(Path("ranker-a").resolve()),),
        )

    def test_ranker_model_single_and_list_cannot_be_combined(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--ranker-model-name-or-path", "ranker-a",
                    "--ranker-model-name-or-paths", "ranker-b",
                ))

    def test_ranker_model_options_cannot_be_repeated(self):
        for arguments in (
            ("--ranker-model-name-or-path", "ranker-a",
             "--ranker-model-name-or-path", "ranker-b"),
            ("--ranker-model-name-or-paths", "ranker-a",
             "--ranker-model-name-or-paths", "ranker-b"),
        ):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    multiview.arguments(self.base_argv(*arguments))

    def test_duplicate_ranker_model_paths_are_rejected(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--ranker-model-name-or-paths", "ranker-a", "ranker-a",
                ))

    def test_mean_first_accepts_both_mean_scorers(self):
        for scorer in multiview.MEAN_SCORERS:
            with self.subTest(scorer=scorer):
                args = multiview.arguments(self.base_argv(
                    "--retrieval-order", "mean_first", "--stage2-scorer", scorer,
                ))
                self.assertEqual(args.retrieval_order, multiview.MEAN_FIRST)
                self.assertEqual(args.stage2_scorer, scorer)

    def test_mean_first_accepts_multiple_mean_scorers(self):
        args = multiview.arguments(self.base_argv(
            "--retrieval-order", "mean_first",
            "--stage2-scorers", "mean_views", "mean_views_with_whole",
        ))
        self.assertEqual(
            args.stage2_scorers,
            ("mean_views", "mean_views_with_whole"),
        )

    def test_mean_first_rejects_non_mean_scorer(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--retrieval-order", "mean_first", "--stage2-scorer", "aligned",
                ))

    def test_mean_first_rejects_mixed_mean_and_view_scorers(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--retrieval-order", "mean_first",
                    "--stage2-scorers", "mean_views", "aligned",
                ))

    def test_mean_first_rejects_sparse_stage1(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.base_argv(
                    "--retrieval-order", "mean_first",
                    "--stage2-scorer", "mean_views",
                    "--stage1-method", "sparse",
                ))

    def test_mean_first_rejects_stop_after_stage2(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.search_argv(
                    "--retrieval-order", "mean_first",
                    "--stage2-scorer", "mean_views",
                    "--stop-after-stage2",
                ))

    def test_mean_first_ignores_stage2_depth_for_repo_examples(self):
        cases = (
            ("--stage1-depth", "10", "--stage2-depth", "20", "--rerank-num", "10"),
            ("--stage1-depth", "200", "--stage2-depth", "20", "--rerank-num", "50"),
        )
        for extra in cases:
            with self.subTest(extra=extra):
                args = multiview.arguments(self.search_argv(
                    "--retrieval-order", "mean_first",
                    "--stage2-scorer", "mean_views",
                    *extra,
                ))
                self.assertEqual(args.retrieval_order, multiview.MEAN_FIRST)

    def test_mean_first_rejects_rerank_beyond_stage1_depth(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments(self.search_argv(
                    "--retrieval-order", "mean_first",
                    "--stage2-scorer", "mean_views",
                    "--stage1-depth", "10",
                    "--rerank-num", "11",
                ))

    def test_three_stage_keeps_stage2_depth_contract(self):
        cases = (
            ("--stage1-depth", "10", "--stage2-depth", "20", "--rerank-num", "10"),
            ("--stage1-depth", "200", "--stage2-depth", "20", "--rerank-num", "50"),
        )
        for extra in cases:
            with self.subTest(extra=extra):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        multiview.arguments(self.search_argv(
                            "--retrieval-order", "three_stage",
                            "--stage2-scorer", "aligned",
                            *extra,
                        ))

    def test_recover_stage2_uses_encoding_arguments_and_requires_staging_root(self):
        args = multiview.arguments([
            "recover-stage2",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--staging-root", "staging",
        ])
        self.assertTrue(args.recover_stage2)
        self.assertEqual(args.action, "encode")
        self.assertEqual(args.staging_root.name, "staging")

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments([
                    "recover-stage2",
                    "--dataset-name", "flickr",
                    "--query-type", "image",
                    "--data-root", "data",
                    "--retrieval-model-name-or-path", "model",
                ])

    def test_shell_exposes_recover_stage2(self):
        script = (
            ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('STAGING_ROOT="${STAGING_ROOT-}"', script)
        self.assertIn(
            "encode|prepare|all|search|recover-stage2",
            script,
        )
        self.assertIn(
            "recover-stage2 does not support batch mode.",
            script,
        )
        self.assertIn(
            "recover-stage2 requires STAGING_ROOT or --staging-root.",
            script,
        )
        self.assertIn(
            'extra+=(--staging-root "$requested_staging_root")',
            script,
        )

    def test_recover_stage2_requires_one_scorer(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments([
                    "recover-stage2",
                    "--dataset-name", "flickr",
                    "--query-type", "image",
                    "--data-root", "data",
                    "--retrieval-model-name-or-path", "model",
                    "--staging-root", "staging",
                    "--stage2-scorers", "aligned", "mean_views",
                ])


class MeanVectorTests(unittest.TestCase):
    def test_mean_views_matches_component_mean(self):
        view_sums = np.array([[2.0, 0.0], [0.0, 4.0]], dtype=np.float32)
        actual = multiview.mean_vectors(view_sums, None, 2, ["a", "b"], "corpus")
        expected = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(actual, expected)

    def test_mean_views_with_whole_uses_selected_count_plus_one(self):
        view_sums = np.array([[1.0, 2.0]], dtype=np.float32)
        whole = np.array([[3.0, 2.0]], dtype=np.float32)
        actual = multiview.mean_vectors(view_sums, whole, 1, ["a"], "corpus")
        expected_raw = np.array([[2.0, 2.0]], dtype=np.float32)
        expected = expected_raw / np.linalg.norm(expected_raw, axis=1, keepdims=True)
        np.testing.assert_allclose(actual, expected)

    def test_zero_norm_is_rejected(self):
        with self.assertRaises(ValueError):
            multiview.mean_vectors(np.zeros((1, 3), dtype=np.float32), None, 1, ["a"], "corpus")


class Stage2BundleEncodingTests(unittest.TestCase):
    def test_bundle_derives_exact_views_sums_and_whole_from_one_encoder_call(self):
        import torch
        import torch.nn.functional as F

        raw_views = torch.tensor(
            [
                [[3.0, 4.0], [0.0, 2.0]],
                [[1.0, 0.0], [1.0, 1.0]],
            ],
            dtype=torch.float32,
        )
        packed_whole = torch.tensor(
            [[5.0, 12.0], [2.0, -1.0]],
            dtype=torch.float32,
        )

        class FakeEncoder:
            selected = [{"label": "A"}, {"label": "B"}]

            def __init__(self):
                self.calls = 0

            def encode_dense_view_bundle(self, _batch):
                self.calls += 1
                return raw_views, packed_whole

        encoder = FakeEncoder()
        actual = multiview.encode_stage2_bundle_batch(
            encoder, [{"id": "q1"}, {"id": "q2"}], dimension=2,
        )
        self.assertEqual(encoder.calls, 1)
        np.testing.assert_array_equal(
            actual.views,
            F.normalize(raw_views, dim=-1).numpy(),
        )
        np.testing.assert_array_equal(actual.view_sums, raw_views.sum(dim=1).numpy())
        np.testing.assert_array_equal(actual.packed_whole, packed_whole.numpy())

    def test_build_stage2_writes_all_three_representations(self):
        records = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        first = multiview.Stage2BatchEncoding(
            views=np.asarray([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32),
            view_sums=np.asarray([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32),
            packed_whole=np.asarray([[6.0, 7.0], [8.0, 9.0]], dtype=np.float32),
        )
        second = multiview.Stage2BatchEncoding(
            views=np.asarray([[[-1.0, 0.0]]], dtype=np.float32),
            view_sums=np.asarray([[10.0, 11.0]], dtype=np.float32),
            packed_whole=np.asarray([[12.0, 13.0]], dtype=np.float32),
        )
        encoder = SimpleNamespace(selected=[{"label": "A"}])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(
                    multiview,
                    "encode_stage2_bundle_batch",
                    side_effect=[first, second],
                ),
                redirect_stderr(io.StringIO()),
            ):
                multiview.build_stage2(
                    root, encoder, records, dimension=2, batch_size=2,
                )
            np.testing.assert_array_equal(
                np.load(root / "views.npy"),
                np.concatenate((first.views, second.views)).astype(np.float16),
            )
            np.testing.assert_array_equal(
                np.load(root / "view_sums.npy"),
                np.concatenate((first.view_sums, second.view_sums)),
            )
            np.testing.assert_array_equal(
                np.load(root / "packed_whole_raw.npy"),
                np.concatenate((first.packed_whole, second.packed_whole)),
            )

    def test_mean_first_with_whole_uses_packed_whole_without_stage1_encoder(self):
        view_sums = np.asarray([[1.0, 2.0]], dtype=np.float32)
        packed_whole = np.asarray([[3.0, 2.0]], dtype=np.float32)
        encoding = multiview.Stage2BatchEncoding(
            views=np.asarray([[[1.0, 0.0]]], dtype=np.float32),
            view_sums=view_sums,
            packed_whole=packed_whole,
        )
        args = SimpleNamespace(stage2_scorer=multiview.MEAN_WITH_WHOLE)
        aspect = SimpleNamespace(selected=[{"label": "A"}])
        with (
            patch.object(
                multiview, "encode_stage2_bundle_batch", return_value=encoding,
            ),
            patch.object(multiview, "encode_stage1_batch") as stage1_encode,
        ):
            actual = multiview.encode_mean_query_batch(
                args, aspect, [{"id": "q"}], dimension=2,
            )
        stage1_encode.assert_not_called()
        expected = multiview.mean_vectors(
            view_sums, packed_whole, 1, ["q"], "query",
        )
        np.testing.assert_array_equal(actual, expected)

    def test_three_stage_with_whole_uses_stage1_whole_not_packed_whole(self):
        inverse_root_two = np.float32(1.0 / np.sqrt(2.0))
        corpus_views = np.asarray([[[1.0, 0.0]]], dtype=np.float16)
        corpus_sums = np.asarray([[1.0, 0.0]], dtype=np.float32)
        corpus_whole = np.asarray([[0.0, 1.0]], dtype=np.float32)
        packed_decoy = np.asarray([[1.0, 0.0]], dtype=np.float32)
        encoding = multiview.Stage2BatchEncoding(
            views=np.asarray([[[0.0, 1.0]]], dtype=np.float32),
            view_sums=np.asarray([[0.0, 1.0]], dtype=np.float32),
            packed_whole=packed_decoy,
        )
        query_whole = np.asarray(
            [[inverse_root_two, inverse_root_two]], dtype=np.float32,
        )
        pooled_query = encoding.view_sums + query_whole
        pooled_query = pooled_query / np.linalg.norm(pooled_query, axis=-1, keepdims=True)
        pooled_corpus = corpus_sums + corpus_whole
        pooled_corpus = pooled_corpus / np.linalg.norm(
            pooled_corpus, axis=-1, keepdims=True,
        )
        expected_scores = {
            "aligned_with_whole": float(inverse_root_two) / 2.0,
            "maxsim_with_whole": (1.0 + float(inverse_root_two)) / 2.0,
            "mean_views_with_whole": float(pooled_query[0] @ pooled_corpus[0]),
        }
        decoy_scores = {
            "aligned_with_whole": 0.0,
            "maxsim_with_whole": 1.0,
            "mean_views_with_whole": 1.0,
        }

        def corpus_vectors(_path, filename, _ids, _shape, _dtype):
            if filename == multiview.STAGE2_VIEWS_FILE:
                return corpus_views
            if filename == multiview.STAGE2_VIEW_SUMS_FILE:
                return corpus_sums
            if filename == multiview.STAGE2_PACKED_WHOLE_FILE:
                raise AssertionError(
                    "three-stage with-whole must not read the packed whole corpus component"
                )
            if filename == "whole_raw.npy":
                return corpus_whole
            raise AssertionError(filename)

        for scorer, expected in expected_scores.items():
            with self.subTest(scorer=scorer):
                # The decoy packed whole differs from the Stage 1 whole on both
                # sides, so any packed-whole reuse shifts the score.
                self.assertNotAlmostEqual(expected, decoy_scores[scorer], places=2)
                args = SimpleNamespace(
                    stage2_scorer=scorer,
                    retrieval_batch_size=1,
                    stage1_depth=1,
                    stage2_depth=1,
                )
                encoder = SimpleNamespace(selected=[{"label": "A"}])
                with (
                    patch.object(
                        multiview, "encode_stage2_bundle_batch", return_value=encoding,
                    ),
                    patch.object(
                        multiview, "load_corpus_vectors", side_effect=corpus_vectors,
                    ),
                    patch.object(adaptive_api, "_top_ids", return_value=["d1"]),
                    redirect_stderr(io.StringIO()),
                ):
                    actual = multiview.rank_stage2(
                        args,
                        {"q": {"d1": 1.0}},
                        Path("stage2"),
                        encoder,
                        [{"id": "q"}],
                        ["d1"],
                        dimension=2,
                        whole_path=Path("stage1"),
                        whole_queries={"q": query_whole[0]},
                    )
                self.assertAlmostEqual(actual["q"]["d1"], expected, places=5)


class EncodingArtifactFingerprintTests(unittest.TestCase):
    def selection(self):
        return {
            "selected": [{"label": "A", "aspect": "entity"}],
            "views_fingerprint": "views",
        }

    def test_stage2_fingerprint_is_scorer_and_order_independent(self):
        config = {"version": multiview.IMAGE_ENCODING_VERSION, "corpus": "digest"}
        first, _ = multiview.aspect_artifact_configuration(
            config, "llava_llama", self.selection(), "ir", "type",
            multiview.DEFAULT_VIEW_POSITION_MODE,
            retrieval_batch_size=2, device_type="cuda",
        )
        second, _ = multiview.aspect_artifact_configuration(
            dict(config), "llava_llama", self.selection(), "ir", "type",
            multiview.DEFAULT_VIEW_POSITION_MODE,
            retrieval_batch_size=2, device_type="cuda",
        )
        self.assertEqual(first, second)
        self.assertEqual(
            first["stage2_encoding_bundle_version"],
            multiview.STAGE2_ENCODING_BUNDLE_VERSION,
        )
        self.assertEqual(
            set(first["representations"]),
            {"views", "view_sums", "packed_whole"},
        )

    def test_stage1_fingerprint_always_declares_raw_whole(self):
        args = SimpleNamespace(stage1_method="dense", sparse_length=30)
        encoder = SimpleNamespace(sparse=False)
        config = {"version": multiview.IMAGE_ENCODING_VERSION, "corpus": "digest"}
        actual = multiview.stage1_artifact_configuration(
            config,
            args,
            encoder,
            execution={"device_type": "cuda", "retrieval_batch_size": 1},
        )
        self.assertTrue(actual["stores_raw_whole"])
        self.assertEqual(
            actual["stage1_encoding_bundle_version"],
            multiview.STAGE1_RAW_BUNDLE_VERSION,
        )

    def test_execution_settings_change_stage2_fingerprint(self):
        config = {"version": multiview.IMAGE_ENCODING_VERSION, "corpus": "digest"}
        first, _ = multiview.aspect_artifact_configuration(
            config, "llava_llama", self.selection(), "ir", "type",
            multiview.DEFAULT_VIEW_POSITION_MODE,
            retrieval_batch_size=1, device_type="cuda",
        )
        second, _ = multiview.aspect_artifact_configuration(
            config, "llava_llama", self.selection(), "ir", "type",
            multiview.DEFAULT_VIEW_POSITION_MODE,
            retrieval_batch_size=2, device_type="cuda",
        )
        self.assertNotEqual(first, second)


class QueryProgressTests(unittest.TestCase):
    def test_progress_label_includes_rank_only_when_distributed(self):
        self.assertEqual(multiview.query_progress_label("Stage 1", 0, 1), "Stage 1 queries")
        self.assertEqual(
            multiview.query_progress_label("Stage 2", 1, 2),
            "Stage 2 queries rank=1/2",
        )

    def test_rerank_observer_uses_stage_two_label_and_query_count(self):
        class FakeProgress:
            def __init__(self, **kwargs):
                self.total = kwargs["total"]
                self.desc = kwargs["desc"]
                self.unit = kwargs["unit"]
                self.updated = 0

            def __enter__(self):
                return self

            def __exit__(self, _exc_type, _exc, _traceback):
                return False

            def update(self, count):
                self.updated += count

        created = []

        def factory(**kwargs):
            progress = FakeProgress(**kwargs)
            created.append(progress)
            return progress

        observer = multiview.QueryProgressObserver("Stage 2 rerank", 0, 4)
        observed = list(observer.progress(
            [{"count": 1}, {"count": 2}],
            total=2,
            total_items=3,
            item_count=lambda item: item["count"],
            progress_factory=factory,
            desc="ignored",
            unit="query",
        ))
        self.assertEqual(len(observed), 2)
        progress, = created
        self.assertEqual(progress.total, 3)
        self.assertEqual(progress.updated, 3)
        self.assertEqual(progress.desc, "Stage 2 rerank queries rank=0/4")
        self.assertEqual(progress.unit, "query")


class MeanMetadataTests(unittest.TestCase):
    def test_mean_index_version_does_not_overwrite_corpus_version(self):
        config = {"version": multiview.IMAGE_ENCODING_VERSION, "corpus": "digest"}
        actual = multiview.mean_index_configuration(
            config,
            "mean_views",
            3,
            "stage2-fingerprint",
            multiview.WHOLE_SOURCE_NONE,
        )
        self.assertEqual(actual["version"], multiview.IMAGE_ENCODING_VERSION)
        self.assertEqual(actual["mean_index_version"], 2)
        self.assertEqual(actual["stage2_artifact_fingerprint"], "stage2-fingerprint")

    def test_mean_first_metadata_uses_clear_artifact_fields(self):
        metadata = multiview.mean_first_metadata(
            {"version": multiview.IMAGE_ENCODING_VERSION},
            mean_index_path=Path("mean-index"),
            views_path=Path("views"),
            selection={"fingerprint": "selection"},
            scorer="mean_views_with_whole",
            whole_source=multiview.WHOLE_SOURCE_STAGE2,
            stage2_artifact_fingerprint="stage2-fingerprint",
            stage1_depth=200,
            device="cuda",
            retrieval_batch_size=1,
        )
        self.assertEqual(metadata["stage1_artifact"], "mean-index")
        self.assertEqual(metadata["views_artifact"], "views")
        self.assertEqual(
            metadata["packed_whole_artifact"],
            str(Path("views") / "packed_whole_raw.npy"),
        )
        self.assertEqual(metadata["whole_source"], multiview.WHOLE_SOURCE_STAGE2)
        self.assertEqual(
            metadata["stage2_artifact_fingerprint"],
            "stage2-fingerprint",
        )
        self.assertNotIn("stage2_depth", metadata)
        self.assertNotIn("stage2_artifact", metadata)


class MultiScorerConfigurationTests(unittest.TestCase):
    def arguments(self):
        return multiview.arguments([
            "search",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--ranker-model-name-or-paths", "ranker-a", "ranker-b",
            "--stage2-scorers", "aligned", "mean_views",
        ])

    def test_configuration_ignores_rank_and_preserves_scorer_order(self):
        args = self.arguments()
        args.local_rank = 0
        first = multiview.multi_scorer_configuration(args)
        args.local_rank = 3
        second = multiview.multi_scorer_configuration(args)
        self.assertEqual(first, second)

        args.stage2_scorers = ("mean_views", "aligned")
        reordered = multiview.multi_scorer_configuration(args)
        self.assertNotEqual(first["stage2_scorers"], reordered["stage2_scorers"])

        args.ranker_model_name_or_paths = ("ranker-b", "ranker-a")
        rankers_reordered = multiview.multi_scorer_configuration(args)
        self.assertNotEqual(
            first["ranker_model_name_or_paths"],
            rankers_reordered["ranker_model_name_or_paths"],
        )

    def test_scorer_namespaces_are_isolated_in_order(self):
        args = self.arguments()
        invocations = multiview.stage2_scorer_namespaces(args)
        self.assertEqual(
            [invocation.stage2_scorer for invocation in invocations],
            ["aligned", "mean_views"],
        )
        self.assertTrue(all(invocation is not args for invocation in invocations))
        self.assertEqual(invocations[0].stage2_scorers, ("aligned",))
        self.assertEqual(invocations[1].stage2_scorers, ("mean_views",))

    def test_single_scorer_keeps_the_original_namespace(self):
        args = self.arguments()
        args.stage2_scorers = ("aligned",)
        args.stage2_scorer = "aligned"
        invocation, = multiview.stage2_scorer_namespaces(args)
        self.assertIs(invocation, args)

    def test_ranker_namespaces_are_isolated_in_order(self):
        args = self.arguments()
        invocations = multiview.ranker_model_namespaces(args)
        self.assertEqual(
            [invocation.ranker_model_name_or_path for invocation in invocations],
            list(args.ranker_model_name_or_paths),
        )
        self.assertTrue(all(invocation is not args for invocation in invocations))
        self.assertEqual(
            [invocation.stage2_scorer for invocation in invocations],
            ["aligned", "aligned"],
        )
        self.assertEqual(
            [len(invocation.ranker_model_name_or_paths) for invocation in invocations],
            [1, 1],
        )


class MultiScorerBatchTests(unittest.TestCase):
    def batch_environment(self, temporary, **overrides):
        values = {
            "DATASETS": "flickr",
            "MODEL_FAMILIES": "llava_mistral",
            "IR_QUERY_TYPES": "image",
            "CHECKPOINT_ROOT": str(Path(temporary) / "checkpoints"),
            "GPUS": "2",
            "NUM_NODES": "1",
            "MASTER_PORT": "29501",
        }
        values.update(overrides)
        return values

    def test_batch_keeps_scorers_in_one_model_dataset_job(self):
        with TemporaryDirectory() as temporary:
            jobs = multiview.batch_jobs(
                [
                    "search",
                    "--data-root", temporary,
                    "--stage2-scorers", "aligned", "mean_views",
                ],
                {
                    "DATASETS": "flickr",
                    "MODEL_FAMILIES": "llava_mistral",
                    "IR_QUERY_TYPES": "image",
                    "CHECKPOINT_ROOT": temporary,
                    "DATA_ROOT": temporary,
                    "RANKER_MODEL_PATH": str(Path(temporary) / "ignored-global-ranker"),
                    "RANKER_MODEL_PATH_LLAVA_MISTRAL": (
                        str(Path(temporary) / "ignored-family-ranker")
                    ),
                    "RANKER_MODEL_PATHS": (
                        f"{Path(temporary) / 'ranker-a'} "
                        f"{Path(temporary) / 'ranker-b'}"
                    ),
                    "GPUS": "2",
                    "NUM_NODES": "1",
                    "MASTER_PORT": "29501",
                },
            )
        self.assertEqual(len(jobs), 1)
        family, args, job_argv = jobs[0]
        self.assertEqual(family, "llava_mistral")
        self.assertEqual(args.stage2_scorers, ("aligned", "mean_views"))
        self.assertEqual(job_argv.count("--stage2-scorers"), 1)
        scorer_list_index = job_argv.index("--stage2-scorers")
        self.assertEqual(job_argv[scorer_list_index + 1:scorer_list_index + 3],
                         ["aligned", "mean_views"])
        self.assertEqual(args.ranker_model_name_or_paths, (
            str((Path(temporary) / "ranker-a").resolve()),
            str((Path(temporary) / "ranker-b").resolve()),
        ))
        ranker_list_index = job_argv.index("--ranker-model-name-or-paths")
        self.assertEqual(
            job_argv[ranker_list_index + 1:ranker_list_index + 3],
            list(args.ranker_model_name_or_paths),
        )

    def test_batch_family_ranker_remains_the_single_model_fallback(self):
        with TemporaryDirectory() as temporary:
            ranker = Path(temporary) / "family-ranker"
            jobs = multiview.batch_jobs(
                ["search", "--data-root", temporary],
                {
                    "DATASETS": "flickr",
                    "MODEL_FAMILIES": "llava_mistral",
                    "IR_QUERY_TYPES": "image",
                    "CHECKPOINT_ROOT": temporary,
                    "RANKER_MODEL_PATH_LLAVA_MISTRAL": str(ranker),
                    "GPUS": "2",
                    "NUM_NODES": "1",
                    "MASTER_PORT": "29501",
                },
            )
        self.assertEqual(len(jobs), 1)
        _, args, _ = jobs[0]
        self.assertEqual(
            args.ranker_model_name_or_paths,
            (str(ranker.resolve()),),
        )

    def test_batch_resolves_ranker_families_with_single_path_overrides(self):
        with TemporaryDirectory() as temporary:
            custom = Path(temporary) / "custom-qwen"
            env = self.batch_environment(
                temporary,
                RANKER_FAMILIES="qwen25 llava_mistral",
                RANKER_PATH_QWEN25=str(custom),
            )
            jobs = multiview.batch_jobs(
                ["search", "--data-root", temporary],
                env,
            )
        self.assertEqual(len(jobs), 1)
        _, args, _ = jobs[0]
        root = Path(env["CHECKPOINT_ROOT"])
        self.assertEqual(args.ranker_model_name_or_paths, (
            str(custom.resolve()),
            str((root / "llava-hf-llava-v1.6-mistral-7b-hf").resolve()),
        ))

    def test_rankers_family_singular_overrides_plural(self):
        with TemporaryDirectory() as temporary:
            jobs = multiview.batch_jobs(
                ["search", "--data-root", temporary],
                self.batch_environment(
                    temporary,
                    RANKER_FAMILY="qwen3",
                    RANKER_FAMILIES="llava_mistral",
                ),
            )
        _, args, _ = jobs[0]
        self.assertEqual(len(args.ranker_model_name_or_paths), 1)
        self.assertTrue(
            args.ranker_model_name_or_path.endswith("Qwen-Qwen3-VL-8B-Instruct")
        )

    def test_invalid_or_duplicate_ranker_families_are_rejected(self):
        with TemporaryDirectory() as temporary:
            for extra in (
                {"RANKER_FAMILIES": "unknown"},
                {"RANKER_FAMILIES": "qwen25 qwen25"},
            ):
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    multiview.batch_jobs(
                        ["search", "--data-root", temporary],
                        self.batch_environment(temporary, **extra),
                    )

    def test_explicit_ranker_cli_overrides_environment_families(self):
        with TemporaryDirectory() as temporary:
            explicit = Path(temporary) / "explicit-ranker"
            jobs = multiview.batch_jobs(
                [
                    "search",
                    "--data-root", temporary,
                    "--ranker-model-name-or-paths", str(explicit),
                ],
                self.batch_environment(
                    temporary,
                    RANKER_FAMILIES="qwen25 llava_mistral",
                ),
            )
        _, args, _ = jobs[0]
        self.assertEqual(
            args.ranker_model_name_or_paths,
            (str(explicit.resolve()),),
        )


class MeanIndexArtifactTests(unittest.TestCase):
    def write_components(self, root, ids, view_sums, packed_whole=None):
        root.mkdir()
        (root / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
        np.save(root / "view_sums.npy", np.asarray(view_sums, dtype=np.float32))
        if packed_whole is not None:
            np.save(
                root / "packed_whole_raw.npy",
                np.asarray(packed_whole, dtype=np.float32),
            )

    def read_shards(self, path):
        shards = []
        for shard in sorted(path.glob("corpus_*.pkl")):
            with shard.open("rb") as stream:
                shards.append(pickle.load(stream))
        return shards

    def test_single_rank_artifact(self):
        ids = ["a", "b"]
        view_sums = np.array([[1.0, 3.0], [4.0, 2.0]], dtype=np.float32)
        whole = np.array([[3.0, 1.0], [0.0, 2.0]], dtype=np.float32)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            views = root / "views"
            mean = root / "mean"
            mean.mkdir()
            self.write_components(views, ids, view_sums, whole)
            multiview.build_mean_index(
                mean, views, ids, 2, selected_count=1,
                whole_source=multiview.WHOLE_SOURCE_STAGE2,
                rank=0, world=1,
            )
            multiview.finalize_mean_index(mean, ids, 1)
            (vectors, shard_ids), = self.read_shards(mean)
            self.assertEqual(shard_ids, ids)
            np.testing.assert_allclose(
                np.asarray(vectors, dtype=np.float32),
                np.asarray(multiview.mean_vectors(view_sums, whole, 1, ids, "corpus"), dtype=np.float32),
            )
            self.assertEqual(json.loads((mean / "ids.json").read_text(encoding="utf-8")), ids)

    def test_two_rank_shards_preserve_global_order(self):
        ids = ["a", "b", "c", "d"]
        view_sums = np.arange(8, dtype=np.float32).reshape(4, 2) + 1
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            views = root / "views"
            mean = root / "mean"
            mean.mkdir()
            self.write_components(views, ids, view_sums)
            multiview.build_mean_index(
                mean, views, ids, 2, selected_count=2,
                whole_source=multiview.WHOLE_SOURCE_NONE,
                rank=0, world=2,
            )
            multiview.build_mean_index(
                mean, views, ids, 2, selected_count=2,
                whole_source=multiview.WHOLE_SOURCE_NONE,
                rank=1, world=2,
            )
            multiview.finalize_mean_index(mean, ids, 2)
            shards = self.read_shards(mean)
            self.assertEqual([shard_ids for _, shard_ids in shards], [ids[:2], ids[2:]])
            merged = np.concatenate([vectors for vectors, _ in shards], axis=0)
            np.testing.assert_allclose(
                np.asarray(merged, dtype=np.float32),
                np.asarray(multiview.mean_vectors(view_sums, None, 2, ids, "corpus"), dtype=np.float32),
            )

    def test_finalize_rejects_missing_rank_shard(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "corpus_rank00000000.pkl").write_bytes(b"")
            with self.assertRaises(ValueError):
                multiview.finalize_mean_index(root, ["a"], 2)


class ShardedArtifactTests(unittest.TestCase):
    def test_staging_root_absolute_path_does_not_resolve_symlinks(self):
        with patch("pathlib.Path.resolve", side_effect=AssertionError("resolve must not be called")):
            actual = multiview.absolute_path_without_resolving(Path("staging-link"))
        self.assertTrue(actual.is_absolute())
        self.assertEqual(actual.name, "staging-link")

    def test_recovery_rejects_symlink_before_publication(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            staging = root / "staging"
            staging.mkdir()
            final = root / "final"
            with (
                patch("pathlib.Path.is_symlink", return_value=True),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(ValueError, "must not be a symbolic link"):
                    multiview.recover_stage2_artifact(
                        staging, final, [], dimension=2, view_count=2, pooled=False,
                        configuration={},
                    )
            self.assertFalse(final.exists())
            self.assertEqual(list(staging.iterdir()), [])

    def test_two_rank_stage2_bundle_finalize_keeps_shards_and_loads_global_rows(self):
        records = [{"id": identifier} for identifier in ("a", "b", "c", "d")]
        specifications = (
            ("views", np.float16, (4, 2, 3)),
            ("view_sums", np.float32, (4, 3)),
            ("packed_whole_raw", np.float32, (4, 3)),
        )
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = {}
            for base, dtype, shape in specifications:
                vector_count = int(np.prod(shape))
                vectors = np.arange(vector_count, dtype=dtype).reshape(shape)
                expected[base] = vectors
                np.save(root / f"{base}_rank0000.npy", vectors[:2])
                np.save(root / f"{base}_rank0001.npy", vectors[2:])
            with redirect_stdout(io.StringIO()):
                multiview.finalize_stage2(
                    root, records, dimension=3, view_count=2, world=2,
                )
            self.assertEqual(
                json.loads((root / "ids.json").read_text(encoding="utf-8")),
                ["a", "b", "c", "d"],
            )
            for base, dtype, shape in specifications:
                self.assertFalse((root / f"{base}.npy").exists())
                self.assertTrue((root / f"{base}_rank0000.npy").exists())
                self.assertTrue((root / f"{base}_rank0001.npy").exists())
                loaded = multiview.load_corpus_vectors(
                    root, f"{base}.npy", ["a", "b", "c", "d"], shape, dtype,
                )
                self.assertIsInstance(loaded, multiview.ShardedCorpusVectors)
                np.testing.assert_array_equal(
                    loaded[[3, 0, 2, 1]], expected[base][[3, 0, 2, 1]],
                )
                np.testing.assert_array_equal(loaded[1:3], expected[base][1:3])
                loaded.close()

    def test_legacy_global_stage2_artifact_still_loads(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = ["a", "b"]
            (root / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
            vectors = np.arange(8, dtype=np.float16).reshape(2, 2, 2)
            np.save(root / "views.npy", vectors)
            loaded = multiview.load_corpus_vectors(
                root, "views.npy", ids, vectors.shape, np.float16,
            )
            np.testing.assert_array_equal(loaded[:], vectors)
            loaded._mmap.close()

    def test_recover_stage2_archives_partial_global_and_publishes_shards(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            staging = root / ".views-abc12345-recovery"
            staging.mkdir()
            records = [{"id": identifier} for identifier in ("a", "b", "c", "d")]
            vectors = np.arange(16, dtype=np.float16).reshape(4, 2, 2)
            np.save(staging / "views_rank0000.npy", vectors[:2])
            np.save(staging / "views_rank0001.npy", vectors[2:])
            partial = staging / "views.npy"
            partial.write_bytes(b"partial")
            configuration = {"version": multiview.IMAGE_ENCODING_VERSION, "recovered": True}
            final = root / "views-abc12345"
            with redirect_stdout(io.StringIO()):
                recovered = multiview.recover_stage2_artifact(
                    staging, final, records, dimension=2, view_count=2, pooled=False,
                    configuration=configuration,
                )
            self.assertEqual(recovered, final.resolve())
            self.assertFalse(staging.exists())
            self.assertTrue((final / "views.partial.npy").exists())
            self.assertFalse((final / "views.npy").exists())
            self.assertEqual(
                json.loads((final / "manifest.json").read_text(encoding="utf-8")),
                configuration,
            )
            loaded = multiview.load_corpus_vectors(
                final, "views.npy", ["a", "b", "c", "d"], vectors.shape, np.float16,
            )
            np.testing.assert_array_equal(loaded[:], vectors)
            loaded.close()

    def test_recover_stage2_bundle_validates_and_publishes_all_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            staging = root / ".views-bundle-recovery"
            staging.mkdir()
            records = [{"id": identifier} for identifier in ("a", "b", "c", "d")]
            specifications = (
                ("views", np.float16, (4, 2, 2)),
                ("view_sums", np.float32, (4, 2)),
                ("packed_whole_raw", np.float32, (4, 2)),
            )
            expected = {}
            for base, dtype, shape in specifications:
                vectors = np.arange(
                    int(np.prod(shape)), dtype=dtype,
                ).reshape(shape)
                expected[base] = vectors
                np.save(staging / f"{base}_rank0000.npy", vectors[:2])
                np.save(staging / f"{base}_rank0001.npy", vectors[2:])
            (staging / "packed_whole_raw.npy").write_bytes(b"partial")
            configuration = {
                "stage2_encoding_bundle_version": multiview.STAGE2_ENCODING_BUNDLE_VERSION,
                "recovered": True,
            }
            final = root / "views-bundle"
            with redirect_stdout(io.StringIO()):
                recovered = multiview.recover_stage2_artifact(
                    staging,
                    final,
                    records,
                    dimension=2,
                    view_count=2,
                    pooled=False,
                    configuration=configuration,
                )
            self.assertEqual(recovered, final.resolve())
            self.assertTrue((final / "packed_whole_raw.partial.npy").exists())
            self.assertFalse((final / "packed_whole_raw.npy").exists())
            for base, dtype, shape in specifications:
                loaded = multiview.load_corpus_vectors(
                    final,
                    f"{base}.npy",
                    ["a", "b", "c", "d"],
                    shape,
                    dtype,
                )
                np.testing.assert_array_equal(loaded[:], expected[base])
                loaded.close()

    def test_multirank_whole_raw_shards_are_preserved(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [{"id": identifier} for identifier in ("a", "b", "c", "d")]
            vectors = np.arange(16, dtype=np.float32).reshape(4, 4)
            np.save(root / "whole_raw_rank0000.npy", vectors[:2])
            np.save(root / "whole_raw_rank0001.npy", vectors[2:])
            multiview.finalize_stage1(
                root, records, dimension=4, keep_raw=True, sparse=False, world=2,
            )
            self.assertFalse((root / "whole_raw.npy").exists())
            loaded = multiview.load_corpus_vectors(
                root, "whole_raw.npy", ["a", "b", "c", "d"], vectors.shape, np.float32,
            )
            np.testing.assert_array_equal(loaded[:], vectors)
            loaded.close()


class MeanFirstPipelineFlowTests(unittest.TestCase):
    def test_main_saves_mean_stage1_and_rerank_stage2_only(self):
        args = SimpleNamespace(
            action="all",
            local_rank=-1,
            retrieval_order=multiview.MEAN_FIRST,
            stage1_method="dense",
            stage2_scorer="mean_views",
            stop_after_stage2=False,
            ranker_llava_image_mode="anyres",
            ranker_model_name_or_path="ranker",
            rerank_template="what_caption_generation",
            dataset_name="flickr",
            dataset_split="test",
            output_root=Path("unused"),
        )
        context = SimpleNamespace(is_distributed=False, is_main=True, rank=0, world_size=1)
        first = {"q": {"d1": 0.9, "d2": 0.8}}
        local_first = {"q": {"d1": 0.9, "d2": 0.8}}
        second = {"q": {"d2": 0.7}}
        metadata = {"model": {"family": "llava_llama"}}
        written = []

        def record_json(path, _value):
            written.append(Path(path).name)

        adaptive_api = import_module("three_stage_retrieval_pipeline_adaptive_views")
        adaptive_views = import_module("adaptive_views")
        rerank = Mock(return_value=second)
        multiview_patches = {
            "arguments": Mock(return_value=args),
            "retrieve": Mock(return_value={
                "first": first,
                "second": {},
                "local_first": local_first,
                "local_second": {},
                "metadata": metadata,
                "elapsed": {"stage1": 1.0},
            }),
        }
        adaptive_patches = {
            "_initialise_distributed": Mock(return_value=context),
            "_shutdown_distributed": Mock(),
            "run_stage3": rerank,
            "_gather_run": Mock(side_effect=lambda run, _context: run),
            "_build_recall_evaluation": Mock(return_value=SimpleNamespace(k_values=(1,))),
            "evaluate_recall": Mock(return_value=[]),
            "write_trec_run": Mock(),
            "write_recall_metrics_csv": Mock(),
        }
        with (
            patch.dict(multiview.__dict__, multiview_patches),
            patch.dict(adaptive_api.__dict__, adaptive_patches),
            patch.dict(adaptive_views.__dict__, {
                "atomic_json": Mock(side_effect=record_json),
                "checkpoint_identity": Mock(return_value={"path": "ranker"}),
            }),
            patch("torch.cuda.is_available", return_value=False),
            redirect_stdout(io.StringIO()),
        ):
            multiview.main([])

        rerank.assert_called_once()
        call = rerank.call_args
        self.assertEqual(call.args, (args, local_first, context))
        self.assertIsInstance(call.kwargs["progress_observer"], multiview.QueryProgressObserver)
        self.assertIn("stage1_run.json", written)
        self.assertIn("stage2_run.json", written)
        self.assertNotIn("stage3_run.json", written)


class MultiScorerPipelineFlowTests(unittest.TestCase):
    def arguments(self, root):
        args = multiview.arguments([
            "all",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", str(root / "data"),
            "--retrieval-model-name-or-path", str(root / "model"),
            "--ranker-model-name-or-paths",
            str(root / "ranker-a"), str(root / "ranker-b"),
            "--output-root", str(root / "results"),
            "--stage2-scorers", "aligned", "mean_views",
        ])
        args.local_rank = -1
        return args

    def test_main_runs_each_scorer_with_one_context_and_writes_summary(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.arguments(root)
            context = SimpleNamespace(
                is_distributed=True, is_main=True, rank=0, local_rank=0, world_size=2,
            )
            calls = []

            def run_scorer(
                invocation,
                active_context,
                *,
                output_parent=None,
                multi_scorers=False,
                multi_rankers=False,
            ):
                self.assertTrue(multi_scorers)
                self.assertTrue(multi_rankers)
                self.assertIs(active_context, context)
                calls.append((invocation.stage2_scorer, output_parent))
                scorer = invocation.stage2_scorer
                summaries = []
                for ranker in invocation.ranker_model_name_or_paths:
                    output_dir = (
                        output_parent / scorer
                        / multiview.ranker_directory_name(ranker)
                    )
                    output_dir.mkdir(parents=True, exist_ok=True)
                    summaries.append({
                        "stage2_scorer": scorer,
                        "ranker_model_name_or_path": ranker,
                        "artifacts": {
                            "stage1": "stage1",
                            "stage2": f"views-{scorer}",
                            "mean_index": None,
                        },
                        "output": str(output_dir),
                        "elapsed": {
                            "stage1": 1.0, "stage2": 2.0, "stage3": 3.0,
                        },
                        "reports": [{
                            "stage": "stage2",
                            "variant": scorer,
                            "category": "all",
                            "query_count": 2,
                            "min_candidates": 1,
                            "max_candidates": 1,
                            "hits": {"1": 1},
                            "recall": {"1": 0.5},
                        }],
                        "k_values": [1],
                    })
                return summaries

            adaptive_api = import_module("three_stage_retrieval_pipeline_adaptive_views")
            with (
                patch.dict(multiview.__dict__, {
                    "arguments": Mock(return_value=args),
                    "_run_scorer": Mock(side_effect=run_scorer),
                }),
                patch.dict(adaptive_api.__dict__, {
                    "_initialise_distributed": Mock(return_value=context),
                    "_shutdown_distributed": Mock(),
                }),
                redirect_stdout(io.StringIO()),
            ):
                multiview.main([])

            self.assertEqual(
                [scorer for scorer, _ in calls],
                ["aligned", "mean_views"],
            )
            parent, = (root / "results" / "flickr" / "test").glob("multi-*")
            self.assertEqual(
                sorted(path.name for path in parent.iterdir() if path.is_dir()),
                ["aligned", "mean_views"],
            )
            for scorer_dir in parent.iterdir():
                if scorer_dir.is_dir():
                    self.assertEqual(
                        len([path for path in scorer_dir.iterdir() if path.is_dir()]),
                        2,
                    )
            metadata = json.loads(
                (parent / "pipeline_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(
                [
                    (row["stage2_scorer"], row["ranker_model_name_or_path"])
                    for row in metadata["methods"]
                ],
                [
                    (scorer, ranker)
                    for scorer in ("aligned", "mean_views")
                    for ranker in args.ranker_model_name_or_paths
                ],
            )
            recall_csv = (parent / "recall_metrics.csv").read_text(encoding="utf-8-sig")
            self.assertIn("stage2_scorer", recall_csv)
            self.assertIn("aligned", recall_csv)
            self.assertIn("mean_views", recall_csv)
            self.assertIn("ranker_model_name_or_path", recall_csv)

    def test_two_stage_scorer_skips_reranking(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                action="all",
                retrieval_order=multiview.THREE_STAGE,
                stage1_method="dense",
                stage2_scorer="aligned",
                stage2_scorers=("aligned",),
                stop_after_stage2=True,
                output_root=root,
                dataset_name="flickr",
                dataset_split="test",
            )
            context = SimpleNamespace(
                is_distributed=False, is_main=True, rank=0, world_size=1,
            )
            first = {"q": {"d1": 0.9}}
            second = {"q": {"d1": 0.8}}
            result = {
                "first": first,
                "second": second,
                "local_first": first,
                "local_second": second,
                "metadata": {"model": {"family": "llava_llama"}},
                "elapsed": {"stage1": 1.0, "stage2": 2.0},
                "artifacts": {
                    "stage1": "stage1",
                    "stage2": "stage2",
                    "mean_index": None,
                },
            }
            adaptive_api = import_module("three_stage_retrieval_pipeline_adaptive_views")
            adaptive_views = import_module("adaptive_views")
            rerank = Mock()
            with (
                patch.dict(multiview.__dict__, {"retrieve": Mock(return_value=result)}),
                patch.dict(adaptive_api.__dict__, {
                    "run_stage3": rerank,
                    "_build_recall_evaluation": Mock(
                        return_value=SimpleNamespace(k_values=(1,))
                    ),
                    "evaluate_recall": Mock(return_value=[]),
                    "write_trec_run": Mock(),
                    "write_recall_metrics_csv": Mock(),
                }),
                patch.dict(adaptive_views.__dict__, {"atomic_json": Mock()}),
            ):
                summaries = multiview._run_scorer(
                    args, context, output_parent=root,
                )

            rerank.assert_not_called()
            summary, = summaries
            self.assertEqual(summary["stage2_scorer"], "aligned")
            self.assertEqual(set(summary["elapsed"]), {"stage1", "stage2"})


class MultiRankerFlowTests(unittest.TestCase):
    def test_scorer_retrieves_once_then_reuses_result_for_each_ranker(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            ranker_a = root / "ranker-a"
            ranker_b = root / "ranker-b"
            args = multiview.arguments([
                "all",
                "--dataset-name", "flickr",
                "--query-type", "image",
                "--data-root", str(root / "data"),
                "--retrieval-model-name-or-path", str(root / "model"),
                "--ranker-model-name-or-paths", str(ranker_a), str(ranker_b),
                "--output-root", str(root / "results"),
                "--stage2-scorer", "aligned",
            ])
            args.local_rank = -1
            context = SimpleNamespace(
                is_distributed=True, is_main=True, rank=0, world_size=2,
            )
            first = {"q": {"d1": 0.9}}
            second = {"q": {"d1": 0.8}}
            result = {
                "first": first,
                "second": second,
                "local_first": first,
                "local_second": second,
                "metadata": {"model": {"family": "llava_llama"}},
                "elapsed": {"stage1": 1.0, "stage2": 2.0},
                "artifacts": {
                    "stage1": "stage1",
                    "stage2": "stage2",
                    "mean_index": None,
                },
            }
            calls = []

            def run_ranker(
                invocation,
                active_context,
                shared_result,
                common_stages,
                evaluation,
                *,
                output_dir,
                multiple,
                multi_rankers,
            ):
                self.assertIs(active_context, context)
                self.assertIs(shared_result, result)
                self.assertEqual(len(common_stages), 2)
                self.assertTrue(evaluation is not None)
                self.assertTrue(multiple)
                self.assertTrue(multi_rankers)
                calls.append((invocation.ranker_model_name_or_path, output_dir))
                return {
                    "stage2_scorer": invocation.stage2_scorer,
                    "ranker_model_name_or_path": invocation.ranker_model_name_or_path,
                    "artifacts": shared_result["artifacts"],
                    "output": str(output_dir),
                    "elapsed": {**shared_result["elapsed"], "stage3": 3.0},
                    "reports": [],
                    "k_values": [1],
                }

            adaptive_api = import_module("three_stage_retrieval_pipeline_adaptive_views")
            synchronize = Mock()
            retrieve = Mock(return_value=result)
            with (
                patch.dict(multiview.__dict__, {
                    "retrieve": retrieve,
                    "_run_ranker": Mock(side_effect=run_ranker),
                    "synchronize_multi_scorers": synchronize,
                }),
                patch.dict(adaptive_api.__dict__, {
                    "_build_recall_evaluation": Mock(
                        return_value=SimpleNamespace(k_values=(1,))
                    ),
                }),
            ):
                summaries = multiview._run_scorer(
                    args,
                    context,
                    output_parent=root / "results" / "nested",
                    multi_scorers=False,
                    multi_rankers=True,
                )

            retrieve.assert_called_once()
            self.assertEqual(synchronize.call_count, 2)
            self.assertEqual(
                [ranker for ranker, _ in calls],
                list(args.ranker_model_name_or_paths),
            )
            self.assertNotEqual(calls[0][1], calls[1][1])
            self.assertEqual(
                [summary["ranker_model_name_or_path"] for summary in summaries],
                list(args.ranker_model_name_or_paths),
            )


class RecordingArtifact:
    """Record every artifact path, fingerprint and configuration retrieve() asks for."""

    def __init__(self):
        self.records = {}
        self.paths = {}

    def __call__(self, _context, path, config, *, prepare, build, finalize):
        del prepare, build, finalize
        name = Path(path).name.rsplit("-", 1)[0]
        self.records[name] = (adaptive_views.digest(config)[:16], config)
        self.paths[name] = path
        return path


class CrossMethodEncodingReuseTests(unittest.TestCase):
    """Drive the real retrieve() to lock cross-method encoding reuse guarantees."""

    corpus_records = [
        dict(id=f"d{index}", text=f"caption {index}", image=f"images/{index}.jpg")
        for index in range(6)
    ]
    query_records = [
        dict(id=f"q{index}", image=f"queries/{index}.jpg")
        for index in range(3)
    ]
    query_ids = [row["id"] for row in query_records]

    def retrieve(self, *extra, artifact_spy=None, action="encode"):
        fake_model = SimpleNamespace(
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4)),
        )
        selection = {
            "selected": [{"label": "A", "aspect": "entity"}],
            "views_fingerprint": "views-fp",
            "fingerprint": "selection-fp",
        }
        corpus_kind = qwen_pipeline.corpus_kind("ir", "image")

        def fake_records(_dataset, _task, kind):
            source = self.corpus_records if kind == corpus_kind else self.query_records
            return [dict(row) for row in source]

        argv = [
            action,
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            *extra,
        ]
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(
                multiview, "load_encoder",
                return_value=(fake_model, object(), "llava_mistral"),
            ))
            stack.enter_context(patch.object(
                adaptive_views, "model_identity",
                return_value={"family": "llava_mistral"},
            ))
            stack.enter_context(patch.object(
                adaptive_views, "checkpoint_identity",
                side_effect=lambda path: {"path": str(path)},
            ))
            stack.enter_context(patch.object(
                adaptive_api, "build_dataset", return_value=object(),
            ))
            stack.enter_context(patch.object(
                qwen_pipeline, "dataset_records", side_effect=fake_records,
            ))
            stack.enter_context(patch.object(
                multiview, "select_views", return_value=selection,
            ))
            stack.enter_context(patch.object(
                multiview, "WholeEncoder", return_value=SimpleNamespace(sparse=False),
            ))
            stack.enter_context(patch.object(
                adaptive_view_encoding, "AdaptiveEncoder",
                return_value=SimpleNamespace(selected=selection["selected"]),
            ))
            if artifact_spy is not None:
                stack.enter_context(patch.object(
                    multiview, "distributed_artifact", side_effect=artifact_spy,
                ))
            return multiview.retrieve(
                multiview.arguments(argv),
                distributed_context=SimpleNamespace(
                    is_distributed=False, is_main=True, rank=0, world_size=1,
                    local_rank=0,
                ),
            )

    def test_three_stage_methods_share_one_stage1_and_one_stage2_fingerprint(self):
        spy = RecordingArtifact()
        runs = []
        for scorer in multiview.STAGE2_SCORERS:
            spy.records.clear()
            self.retrieve("--stage2-scorer", scorer, artifact_spy=spy)
            runs.append(dict(spy.records))
        for run in runs:
            self.assertEqual(set(run), {"whole-dense", "views"})
        for name in ("whole-dense", "views"):
            fingerprints = {run[name][0] for run in runs}
            self.assertEqual(len(fingerprints), 1, name)
        # The stored configurations must be identical too, not just truncated.
        self.assertEqual(runs[0]["views"][1], runs[-1]["views"][1])
        self.assertEqual(runs[0]["whole-dense"][1], runs[-1]["whole-dense"][1])

    def test_mean_first_methods_reuse_stage2_fingerprint_and_skip_stage1(self):
        spy = RecordingArtifact()
        three_stage = self.retrieve("--stage2-scorer", "aligned", artifact_spy=spy)
        self.assertIsNotNone(three_stage["artifacts"]["stage1"])
        self.assertEqual(set(spy.records), {"whole-dense", "views"})
        views_config = spy.records["views"][1]
        views_fingerprint = adaptive_views.digest(views_config)
        mean_fingerprints = {}
        for scorer, whole_source in (
            ("mean_views", multiview.WHOLE_SOURCE_NONE),
            ("mean_views_with_whole", multiview.WHOLE_SOURCE_STAGE2),
        ):
            with self.subTest(scorer=scorer):
                spy.records.clear()
                result = self.retrieve(
                    "--retrieval-order", "mean_first", "--stage2-scorer", scorer,
                    artifact_spy=spy,
                )
                self.assertIsNone(result["artifacts"]["stage1"])
                self.assertEqual(set(spy.records), {"views", f"mean-{scorer}"})
                self.assertEqual(spy.records["views"][1], views_config)
                mean_config = spy.records[f"mean-{scorer}"][1]
                self.assertEqual(mean_config["whole_source"], whole_source)
                self.assertEqual(
                    mean_config["stage2_artifact_fingerprint"], views_fingerprint,
                )
                mean_fingerprints[scorer] = spy.records[f"mean-{scorer}"][0]
        self.assertNotEqual(
            mean_fingerprints["mean_views"],
            mean_fingerprints["mean_views_with_whole"],
        )

    def test_second_method_reuses_published_artifacts_without_rebuilding(self):
        with TemporaryDirectory() as temporary:
            builds = {
                name: Mock()
                for name in ("build_stage1", "finalize_stage1", "build_stage2", "finalize_stage2")
            }
            with (
                patch.object(multiview, "build_stage1", builds["build_stage1"]),
                patch.object(multiview, "finalize_stage1", builds["finalize_stage1"]),
                patch.object(multiview, "build_stage2", builds["build_stage2"]),
                patch.object(multiview, "finalize_stage2", builds["finalize_stage2"]),
            ):
                first = self.retrieve(
                    "--artifact-root", str(temporary), "--stage2-scorer", "aligned",
                )
                second = self.retrieve(
                    "--artifact-root", str(temporary),
                    "--stage2-scorer", "aligned_with_whole",
                )
            for build in builds.values():
                self.assertEqual(build.call_count, 1)
            # Non-with-whole methods must still store raw whole vectors so the
            # with-whole methods can reuse the same Stage 1 artifact.
            self.assertIs(builds["build_stage1"].call_args.kwargs["keep_raw"], True)
            self.assertEqual(first["artifacts"], second["artifacts"])
            self.assertIsNotNone(first["artifacts"]["stage1"])

    def test_query_side_whole_source_follows_retrieval_order(self):
        covered = {qid: {"d0": 1.0} for qid in self.query_ids}
        reranked = {qid: {"d0": 0.5} for qid in self.query_ids}
        raw_whole = {
            qid: np.asarray([1.0, 0.0], dtype=np.float32) for qid in self.query_ids
        }

        def run_case(order, scorer, *extra):
            spy = RecordingArtifact()

            def fake_recall(_args, _path, _whole, _queries, _ids, _dimension, *, keep_raw, **_rest):
                # The real recall_stage1 only collects raw query whole vectors
                # when keep_raw is requested.
                return dict(covered), dict(raw_whole) if keep_raw else None

            recall_stage1 = Mock(side_effect=fake_recall)
            rank_stage2 = Mock(return_value=dict(reranked))
            recall_mean = Mock(return_value=dict(covered))
            with (
                patch.object(multiview, "recall_stage1", recall_stage1),
                patch.object(multiview, "rank_stage2", rank_stage2),
                patch.object(multiview, "recall_mean_stage1", recall_mean),
            ):
                result = self.retrieve(
                    "--retrieval-order", order, "--stage2-scorer", scorer, *extra,
                    artifact_spy=spy, action="search",
                )
            return spy, result, recall_stage1, rank_stage2, recall_mean

        spy, result, recall_stage1, rank_stage2, _ = run_case(
            "three_stage", "aligned", "--stop-after-stage2",
        )
        self.assertEqual(result["metadata"]["whole_source"], multiview.WHOLE_SOURCE_NONE)
        self.assertIs(recall_stage1.call_args.kwargs["keep_raw"], False)
        self.assertIsNone(rank_stage2.call_args.kwargs["whole_path"])
        self.assertIsNone(rank_stage2.call_args.kwargs["whole_queries"])
        self.assertEqual(
            result["artifacts"]["stage1"], str(spy.paths["whole-dense"]),
        )

        for scorer in ("aligned_with_whole", "maxsim_with_whole", "mean_views_with_whole"):
            with self.subTest(scorer=scorer):
                spy, result, recall_stage1, rank_stage2, _ = run_case(
                    "three_stage", scorer, "--stop-after-stage2",
                )
                self.assertEqual(
                    result["metadata"]["whole_source"], multiview.WHOLE_SOURCE_STAGE1,
                )
                self.assertIs(recall_stage1.call_args.kwargs["keep_raw"], True)
                self.assertEqual(
                    rank_stage2.call_args.kwargs["whole_path"],
                    spy.paths["whole-dense"],
                )
                self.assertEqual(rank_stage2.call_args.kwargs["whole_queries"], raw_whole)

        for scorer, whole_source in (
            ("mean_views", multiview.WHOLE_SOURCE_NONE),
            ("mean_views_with_whole", multiview.WHOLE_SOURCE_STAGE2),
        ):
            with self.subTest(scorer=scorer):
                spy, result, recall_stage1, rank_stage2, recall_mean = run_case(
                    "mean_first", scorer,
                )
                self.assertIsNone(result["artifacts"]["stage1"])
                self.assertEqual(result["metadata"]["whole_source"], whole_source)
                recall_stage1.assert_not_called()
                rank_stage2.assert_not_called()
                recall_mean.assert_called_once()
                self.assertEqual(set(spy.paths), {"views", f"mean-{scorer}"})
                self.assertEqual(
                    result["artifacts"]["mean_index"],
                    str(spy.paths[f"mean-{scorer}"]),
                )


class ScorerDefinitionTests(unittest.TestCase):
    def test_every_scorer_matches_its_standalone_definition(self):
        rng = np.random.default_rng(1)
        dimension, view_count, docs, query_count = 6, 3, 10, 4
        corpus_raw = rng.normal(size=(docs, view_count, dimension)).astype(np.float32)
        corpus_stage1 = rng.normal(size=(docs, dimension)).astype(np.float32)
        query_raw = rng.normal(size=(query_count, view_count, dimension)).astype(np.float32)
        query_packed = rng.normal(size=(query_count, dimension)).astype(np.float32)
        query_stage1 = rng.normal(size=(query_count, dimension)).astype(np.float32)

        def normalize(values, axis=-1):
            return values / np.linalg.norm(values, axis=axis, keepdims=True)

        corpus_views = np.ascontiguousarray(normalize(corpus_raw).astype(np.float16))
        pristine = corpus_views.copy()
        corpus_sums = np.ascontiguousarray(corpus_raw.sum(axis=1, dtype=np.float32))
        corpus_ids = [f"d{index}" for index in range(docs)]
        queries = [{"id": f"q{index}"} for index in range(query_count)]
        query_index = {row["id"]: index for index, row in enumerate(queries)}
        encoder = SimpleNamespace(
            selected=[{"label": f"V{index}"} for index in range(view_count)],
        )
        stage1 = {
            row["id"]: {doc: 1.0 - 0.001 * order for order, doc in enumerate(corpus_ids)}
            for row in queries
        }

        def bundle(_encoder, batch, _dimension):
            rows = [query_index[row["id"]] for row in batch]
            return multiview.Stage2BatchEncoding(
                views=np.ascontiguousarray(normalize(query_raw[rows])),
                view_sums=np.ascontiguousarray(query_raw[rows].sum(axis=1, dtype=np.float32)),
                packed_whole=np.ascontiguousarray(query_packed[rows]),
            )

        def corpus_vectors(_path, filename, ids, _shape, _dtype):
            self.assertEqual(list(ids), corpus_ids)
            if filename == multiview.STAGE2_VIEWS_FILE:
                return corpus_views
            if filename == multiview.STAGE2_VIEW_SUMS_FILE:
                return corpus_sums
            if filename == "whole_raw.npy":
                return corpus_stage1
            raise AssertionError(filename)

        query_views = normalize(query_raw)
        candidate_views = normalize(corpus_views.astype(np.float32))
        aligned = np.einsum("qvd,nvd->qnv", query_views, candidate_views)
        cross = np.einsum("qvd,nwd->qnvw", query_views, candidate_views)
        whole = np.einsum("qd,nd->qn", normalize(query_stage1), normalize(corpus_stage1))
        query_with_whole = normalize(
            np.concatenate((query_raw, query_stage1[:, None]), axis=1),
        )
        candidate_with_whole = np.concatenate(
            (candidate_views, normalize(corpus_stage1)[:, None]), axis=1,
        )
        cross_with_whole = np.einsum("qvd,nwd->qnvw", query_with_whole, candidate_with_whole)
        expected = {
            "aligned": aligned.mean(axis=2),
            "maxsim": cross.max(axis=3).mean(axis=2),
            "aligned_with_whole": (aligned.sum(axis=2) + whole) / (view_count + 1),
            "maxsim_with_whole": cross_with_whole.max(axis=3).mean(axis=2),
            "mean_views": np.einsum(
                "qd,nd->qn",
                normalize(query_raw.sum(axis=1, dtype=np.float32)),
                normalize(corpus_sums),
            ),
            "mean_views_with_whole": np.einsum(
                "qd,nd->qn",
                normalize(query_raw.sum(axis=1, dtype=np.float32) + query_stage1),
                normalize(corpus_sums + corpus_stage1),
            ),
        }

        for scorer in multiview.STAGE2_SCORERS:
            with self.subTest(scorer=scorer):
                args = SimpleNamespace(
                    stage2_scorer=scorer,
                    retrieval_batch_size=1,
                    stage1_depth=docs,
                    stage2_depth=docs,
                )
                with (
                    patch.object(multiview, "encode_stage2_bundle_batch", side_effect=bundle),
                    patch.object(multiview, "load_corpus_vectors", side_effect=corpus_vectors),
                    redirect_stderr(io.StringIO()),
                ):
                    run = multiview.rank_stage2(
                        args, stage1, Path("views"), encoder, queries, corpus_ids, dimension,
                        whole_path=Path("whole") if scorer in multiview.WHOLE_SCORERS else None,
                        whole_queries={
                            row["id"]: query_stage1[index]
                            for index, row in enumerate(queries)
                        },
                    )
                actual = np.asarray([
                    [run[row["id"]][doc] for doc in corpus_ids] for row in queries
                ])
                np.testing.assert_allclose(actual, expected[scorer], rtol=0, atol=2e-6)
        # Pooled scoring must not write its sums back into the loaded artifact.
        np.testing.assert_array_equal(corpus_views, pristine)


if __name__ == "__main__":
    unittest.main()
