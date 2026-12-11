from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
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
            "views-fingerprint",
            None,
        )
        self.assertEqual(actual["version"], multiview.IMAGE_ENCODING_VERSION)
        self.assertEqual(actual["mean_index_version"], 1)

    def test_mean_first_metadata_uses_clear_artifact_fields(self):
        metadata = multiview.mean_first_metadata(
            {"version": multiview.IMAGE_ENCODING_VERSION},
            mean_index_path=Path("mean-index"),
            views_path=Path("views"),
            whole_path=Path("whole"),
            selection={"fingerprint": "selection"},
            scorer="mean_views_with_whole",
            stage1_depth=200,
            device="cuda",
            retrieval_batch_size=1,
        )
        self.assertEqual(metadata["stage1_artifact"], "mean-index")
        self.assertEqual(metadata["views_artifact"], "views")
        self.assertEqual(metadata["whole_raw_artifact"], "whole")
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
    def write_components(self, root, ids, view_sums, whole=None):
        root.mkdir()
        (root / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
        np.save(root / "view_sums.npy", np.asarray(view_sums, dtype=np.float32))
        if whole is not None:
            np.save(root / "whole_raw.npy", np.asarray(whole, dtype=np.float32))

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
            whole_dir = root / "whole"
            mean = root / "mean"
            mean.mkdir()
            self.write_components(views, ids, view_sums)
            self.write_components(whole_dir, ids, view_sums, whole)
            multiview.build_mean_index(
                mean, views, whole_dir, ids, 2, selected_count=1, rank=0, world=1,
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
                mean, views, None, ids, 2, selected_count=2, rank=0, world=2,
            )
            multiview.build_mean_index(
                mean, views, None, ids, 2, selected_count=2, rank=1, world=2,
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

    def test_two_rank_stage2_finalize_keeps_shards_and_loads_global_rows(self):
        records = [{"id": identifier} for identifier in ("a", "b", "c", "d")]

        for pooled in (False, True):
            with self.subTest(pooled=pooled), TemporaryDirectory() as temporary:
                root = Path(temporary)
                row_shape = (3,) if pooled else (2, 3)
                dtype = np.float32 if pooled else np.float16
                vector_count = int(np.prod((4, *row_shape)))
                global_vectors = np.arange(vector_count, dtype=dtype).reshape(4, *row_shape)
                base = "view_sums" if pooled else "views"
                np.save(root / f"{base}_rank0000.npy", global_vectors[:2])
                np.save(root / f"{base}_rank0001.npy", global_vectors[2:])
                with redirect_stdout(io.StringIO()):
                    multiview.finalize_stage2(
                        root, records, dimension=3, pooled=pooled, view_count=2, world=2,
                    )
                self.assertFalse((root / f"{base}.npy").exists())
                self.assertEqual(
                    json.loads((root / "ids.json").read_text(encoding="utf-8")),
                    ["a", "b", "c", "d"],
                )
                self.assertTrue((root / f"{base}_rank0000.npy").exists())
                self.assertTrue((root / f"{base}_rank0001.npy").exists())
                loaded = multiview.load_corpus_vectors(
                    root, f"{base}.npy", ["a", "b", "c", "d"],
                    (4, *row_shape), dtype,
                )
                self.assertIsInstance(loaded, multiview.ShardedCorpusVectors)
                np.testing.assert_array_equal(loaded[[3, 0, 2, 1]], global_vectors[[3, 0, 2, 1]])
                np.testing.assert_array_equal(loaded[1:3], global_vectors[1:3])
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


if __name__ == "__main__":
    unittest.main()
