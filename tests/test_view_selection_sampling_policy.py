from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

adaptive_view_encoding = import_module("adaptive_view_encoding")
adaptive_view_examples = import_module("adaptive_view_examples")
adaptive_view_overlap = import_module("adaptive_view_overlap")
adaptive_encode_batch = import_module("adaptive_encode_batch")
adaptive_retrieval_batch = import_module("adaptive_retrieval_batch")
adaptive_views = import_module("adaptive_views")
adaptive_views_seed_experiment = import_module("adaptive_views_seed_experiment")
adaptive_views_topk_experiment = import_module("adaptive_views_topk_experiment")
multiview = import_module("three_stage_retrieval_pipeline_multiview")
prompt_constraints = import_module("freeret_prompt_constraints")

EXAMPLE_CONFIGURATION = "configuration"
EXAMPLE_VALIDATE_CONFIGURATION = "validate_configuration"
PROMPT_CONSTRAINTS_ACTIVE = "active"


def sampling_options(policy):
    options = adaptive_views.AdaptiveViewArguments(
        view_selection_modality="both",
        view_selection_sampling_policy=policy,
        view_selection_rounds=20,
        view_selection_seed=42,
        view_example_mode="auto",
        view_example_max_tokens=16384,
        view_texts_per_round=7,
        view_images_per_round=3,
    )
    if policy != "legacy":
        options.view_selection_source_fingerprint = "a" * 64
    return options


class SamplingPolicyTests(unittest.TestCase):
    def test_ir_direction_is_part_of_selection_cache_key(self):
        identity = {"family": "llava_mistral", "path": "/models/retriever"}
        sampling = {"rounds": 20, "seed": 42}
        common = dict(
            identity=identity,
            dataset="flickr",
            source_split="test",
            mode="text",
            sampling=sampling,
            data_root=ROOT / "data",
            pmi=True,
            source_fingerprint="a" * 64,
        )
        image_key = adaptive_views.selection_cache_key(
            **common,
            retrieval_query_type="image",
        )
        text_key = adaptive_views.selection_cache_key(
            **common,
            retrieval_query_type="text",
        )
        self.assertEqual(image_key["retrieval_query_type"], "image")
        self.assertEqual(text_key["retrieval_query_type"], "text")
        self.assertNotEqual(
            adaptive_views.digest(image_key),
            adaptive_views.digest(text_key),
        )
        image_path = adaptive_views.selection_cache_path(
            ROOT / "sparse",
            "/models/retriever",
            "flickr",
            image_key,
        )
        text_path = adaptive_views.selection_cache_path(
            ROOT / "sparse",
            "/models/retriever",
            "flickr",
            text_key,
        )
        self.assertNotEqual(image_path, text_path)

    def test_legacy_sampling_metadata_is_unchanged(self):
        options = sampling_options("legacy")
        with (
            patch.object(adaptive_view_examples, EXAMPLE_CONFIGURATION, return_value={"mode": "auto"}),
            patch.object(adaptive_view_examples, EXAMPLE_VALIDATE_CONFIGURATION),
        ):
            sampling = adaptive_views.selection_sampling(options, "both", model_config=None)
        self.assertEqual(sampling["rounds"], 20)
        self.assertNotIn("sampling_policy", sampling)
        self.assertNotIn("source_scope", sampling)

    def test_corpus_multiround_records_policy_and_keeps_rounds(self):
        options = sampling_options("corpus_multiround")
        options.view_selection_source_fingerprint = "b" * 64
        with (
            patch.object(adaptive_view_examples, EXAMPLE_CONFIGURATION, return_value={"mode": "auto"}),
            patch.object(adaptive_view_examples, EXAMPLE_VALIDATE_CONFIGURATION),
        ):
            sampling = adaptive_views.selection_sampling(options, "both", model_config=None)
        self.assertEqual(sampling["rounds"], 20)
        self.assertEqual(sampling["sampling_policy"], "corpus_multiround")
        self.assertEqual(sampling["source_scope"], "corpus")
        self.assertEqual(sampling["source_corpus_fingerprint"], "b" * 64)

    def test_single_fixed_forces_one_round_and_counts(self):
        options = sampling_options("corpus_single_fixed")
        output = io.StringIO()
        with redirect_stdout(output):
            sampling = adaptive_views.selection_sampling(options, "both", model_config=None)
        self.assertEqual(sampling["rounds"], 1)
        self.assertEqual(sampling["texts_per_round"], 7)
        self.assertEqual(sampling["images_per_round"], 3)
        self.assertEqual(options.view_example_mode, "fixed")
        self.assertEqual(sampling["sampling_policy"], "corpus_single_fixed")
        self.assertIn("overrides VIEW_SELECTION_ROUNDS=20 to 1", output.getvalue())
        self.assertIn("overrides VIEW_EXAMPLE_MODE=auto to fixed", output.getvalue())

    def test_single_auto_forces_one_round_and_auto_examples(self):
        options = sampling_options("corpus_single_auto")
        with (
            patch.object(adaptive_view_examples, EXAMPLE_CONFIGURATION, return_value={"mode": "auto"}),
            patch.object(adaptive_view_examples, EXAMPLE_VALIDATE_CONFIGURATION),
            redirect_stdout(io.StringIO()),
        ):
            sampling = adaptive_views.selection_sampling(options, "both", model_config=None)
        self.assertEqual(sampling["rounds"], 1)
        self.assertIsNone(sampling["texts_per_round"])
        self.assertIsNone(sampling["images_per_round"])
        self.assertEqual(options.view_example_mode, "auto")

    def test_corpus_sampling_requires_source_fingerprint(self):
        options = sampling_options("corpus_multiround")
        del options.view_selection_source_fingerprint
        with (
            patch.object(adaptive_view_examples, EXAMPLE_CONFIGURATION, return_value={"mode": "auto"}),
            patch.object(adaptive_view_examples, EXAMPLE_VALIDATE_CONFIGURATION),
            self.assertRaisesRegex(ValueError, "source_corpus_fingerprint"),
        ):
            adaptive_views.selection_sampling(options, "both", model_config=None)

    def test_generic_policy_resolution_ignores_ambient_environment(self):
        options = adaptive_views.AdaptiveViewArguments(
            view_selection_modality="both",
            view_selection_rounds=20,
            view_selection_seed=42,
            view_example_mode="fixed",
            view_texts_per_round=7,
            view_images_per_round=3,
        )
        with (
            patch.dict(os.environ, {"VIEW_SELECTION_SAMPLING_POLICY": "corpus_single_fixed"}),
            patch.object(adaptive_view_examples, EXAMPLE_VALIDATE_CONFIGURATION),
        ):
            sampling = adaptive_views.selection_sampling(options, "both")
            self.assertEqual(
                adaptive_views.requested_sampling_policy(None, use_environment=True),
                "corpus_single_fixed",
            )
        self.assertNotIn("sampling_policy", sampling)
        self.assertEqual(sampling["rounds"], 20)

    def test_batch_entrypoint_explicitly_reads_policy_environment(self):
        environment = {"VIEW_SELECTION_SAMPLING_POLICY": "corpus_single_fixed"}
        controls = adaptive_encode_batch.encoding_controls(environment)
        controls["VIEW_SELECTION_RUN_ID"] = ""
        options = adaptive_retrieval_batch.selection_options(environment, controls)
        self.assertEqual(
            options.view_selection_sampling_policy,
            "corpus_single_fixed",
        )

    def test_legacy_experiment_helpers_do_not_opt_into_environment_policy(self):
        topk_options = adaptive_views_topk_experiment.selection_options({}, adaptive_views)
        seed_options = adaptive_views_seed_experiment.selection_options(
            SimpleNamespace(
                use_hierarchical_views=False,
                use_view_token_variants=False,
                use_view_prefix_tokens=False,
                shuffle_view_options=False,
                view_selection_run_id=None,
                view_selection_modality="both",
                use_view_pmi=False,
                view_pmi_prior_prompt_mode=None,
                view_selection_rounds=20,
                view_example_mode="fixed",
                view_example_max_tokens=0,
                view_texts_per_round=8,
                view_images_per_round=2,
            ),
            adaptive_views,
        )
        self.assertIsNone(topk_options.view_selection_sampling_policy)
        self.assertIsNone(seed_options.view_selection_sampling_policy)

    def test_batch_selection_location_uses_corpus_source_context(self):
        fingerprint = "c" * 64
        options = adaptive_view_overlap.OverlapViewArguments(
            view_selection_sampling_policy="corpus_multiround",
            view_selection_modality="both",
            view_selection_rounds=20,
            view_selection_seed=42,
            view_example_mode="fixed",
            view_texts_per_round=8,
            view_images_per_round=2,
            adaptive_data_root=str(ROOT / "data"),
        )
        settings = SimpleNamespace(
            options=options,
            selection_split="test",
            roots={"data": ROOT / "data", "sparse": ROOT / "sparse"},
        )
        backend = SimpleNamespace(
            make_args=lambda *_args: SimpleNamespace(dataset_split=None),
            pipeline_module=lambda: object(),
            selection_source_pools=lambda _args, _api, _mode, *, sampling_policy: (
                [], [], "image", fingerprint,
            ),
        )
        model = SimpleNamespace(model_name_or_path="model")
        data = SimpleNamespace(dataset_name="RSTPReid", query_type="text")
        training = SimpleNamespace(task_type="tbpr")
        identity = {"family": "llava_mistral", "path": "model"}
        _, key, _ = adaptive_retrieval_batch.selection_location(
            settings, model, data, training, identity, backend=backend,
        )
        self.assertEqual(key["selection_modality"], "image")
        self.assertNotIn("retrieval_query_type", key)
        self.assertEqual(key["source_corpus_fingerprint"], fingerprint)
        self.assertEqual(
            key["sampling"]["source_corpus_fingerprint"],
            fingerprint,
        )

    def test_batch_ir_selection_location_includes_query_direction(self):
        fingerprint = "d" * 64
        options = adaptive_view_overlap.OverlapViewArguments(
            view_selection_sampling_policy="corpus_multiround",
            view_selection_modality="both",
            view_selection_rounds=20,
            view_selection_seed=42,
            view_example_mode="fixed",
            view_texts_per_round=8,
            view_images_per_round=2,
            adaptive_data_root=str(ROOT / "data"),
        )
        settings = SimpleNamespace(
            options=options,
            selection_split="test",
            roots={"data": ROOT / "data", "sparse": ROOT / "sparse"},
        )
        backend = SimpleNamespace(
            make_args=lambda *_args: SimpleNamespace(dataset_split=None),
            pipeline_module=lambda: object(),
            selection_source_pools=lambda _args, _api, _mode, *, sampling_policy: (
                [], [], "text", fingerprint,
            ),
        )
        model = SimpleNamespace(model_name_or_path="model")
        data = SimpleNamespace(dataset_name="flickr", query_type="image")
        training = SimpleNamespace(task_type="ir", encode_type="text")
        identity = {"family": "llava_mistral", "path": "model"}
        path, key, _ = adaptive_retrieval_batch.selection_location(
            settings, model, data, training, identity, backend=backend,
        )
        self.assertEqual(key["selection_modality"], "text")
        self.assertEqual(key["retrieval_query_type"], "image")
        self.assertIn("view_selection", path.as_posix())

    def test_reused_selection_rejects_missing_corpus_provenance(self):
        selection = {"sampling": {"sampling_policy": "corpus_multiround"}}
        selection["fingerprint"] = adaptive_views.digest(selection)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "view_selection.json"
            path.write_text(json.dumps(selection), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source_corpus_fingerprint"):
                adaptive_views.load_selection(path)

    def test_loaded_selection_inherits_policy_but_explicit_mismatch_fails(self):
        selection = {"sampling": {"sampling_policy": "corpus_single_fixed"}}
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                adaptive_views.resolve_sampling_policy(None, selection=selection),
                "corpus_single_fixed",
            )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            adaptive_views.resolve_sampling_policy(
                "legacy", selection=selection,
            )

    def test_multiview_cli_exposes_corpus_policy(self):
        args = multiview.arguments([
            "encode",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
            "--view-selection-sampling-policy", "corpus_single_fixed",
            "--view-texts-per-round", "7",
            "--view-images-per-round", "3",
        ])
        self.assertEqual(
            args.view_selection_sampling_policy,
            "corpus_single_fixed",
        )
        self.assertEqual(args.view_texts_per_round, 7)
        self.assertEqual(args.view_images_per_round, 3)
        with patch.dict(
            os.environ,
            {"VIEW_SELECTION_SAMPLING_POLICY": "corpus_single_auto"},
        ):
            environment_args = multiview.arguments([
                "encode",
                "--dataset-name", "flickr",
                "--query-type", "image",
                "--data-root", "data",
                "--retrieval-model-name-or-path", "model",
            ])
        self.assertEqual(
            environment_args.view_selection_sampling_policy,
            "corpus_single_auto",
        )

    def test_all_views_rejects_corpus_sampling_policy(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                multiview.arguments([
                    "encode",
                    "--dataset-name", "flickr",
                    "--query-type", "image",
                    "--data-root", "data",
                    "--retrieval-model-name-or-path", "model",
                    "--view-selection-mode", "all",
                    "--view-selection-sampling-policy", "corpus_multiround",
                ])

    def test_round_and_modality_averages_are_equal_weight(self):
        pool = [
            {"label": "A", "aspect": "first"},
            {"label": "B", "aspect": "second"},
        ]
        ranking = adaptive_views.rank_probabilities(
            [[0.8, 0.2], [0.6, 0.4]],
            [[0.2, 0.8], [0.4, 0.6]],
            pool,
            selection_modality="both",
        )
        self.assertEqual(ranking["selected"][0]["label"], "A")
        self.assertAlmostEqual(ranking["scores"][0], 0.5)
        self.assertAlmostEqual(ranking["scores"][1], 0.5)


class CorpusSourcePoolTests(unittest.TestCase):
    def args(self, task_type, query_type):
        return SimpleNamespace(
            task_type=task_type,
            query_type=query_type,
            dataset_name="dataset",
            dataset_split="train",
            use_freeret_prompt_constraints=False,
            use_freeret_full_prompt=False,
            use_freeret_dense=False,
        )

    def test_ir_image_query_uses_text_corpus_only(self):
        dataset = SimpleNamespace(text_dict={"a": "red shirt", "b": "red shirt"})
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        records = Mock()
        with (
            patch.dict(
                sys.modules,
                {"qwen_vl_pipeline": SimpleNamespace(dataset_records=records)},
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, fingerprint = adaptive_view_encoding.selection_source_pools(
                self.args("ir", "image"), api, sampling_policy="corpus_multiround",
            )
        self.assertEqual(len(texts), 1)
        self.assertEqual(images, [])
        self.assertEqual(mode, "text")
        self.assertEqual(len(fingerprint), 64)
        records.assert_not_called()

    def test_ir_text_query_uses_image_corpus_only(self):
        dataset = SimpleNamespace(text_dict={"query": "must not be selected"})
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        calls = []

        def records(_dataset, task_type, kind):
            calls.append((task_type, kind))
            return [
                {"id": "img1", "text": "caption", "image": "/data/a.jpg"},
                {"id": "img2", "text": "another", "image": "/data/a.jpg"},
            ]

        with (
            patch.dict(
                sys.modules,
                {"qwen_vl_pipeline": SimpleNamespace(dataset_records=Mock(side_effect=records))},
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, fingerprint = adaptive_view_encoding.selection_source_pools(
                self.args("ir", "text"), api, sampling_policy="corpus_multiround",
            )
        self.assertEqual(texts, [])
        self.assertEqual(len(images), 1)
        self.assertEqual(mode, "image")
        self.assertEqual(calls, [("ir", "image")])
        self.assertEqual(len(fingerprint), 64)

    def test_ir_legacy_sampling_keeps_both_modalities(self):
        dataset = SimpleNamespace(text_dict={"a": "red shirt"})
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        records = Mock(return_value=[
            {"id": "img", "text": "caption", "image": "/data/a.jpg"},
        ])
        with (
            patch.dict(
                sys.modules,
                {"qwen_vl_pipeline": SimpleNamespace(dataset_records=records)},
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, fingerprint = adaptive_view_encoding.selection_source_pools(
                self.args("ir", "text"), api, sampling_policy="legacy",
            )
        self.assertEqual(len(texts), 1)
        self.assertEqual(len(images), 1)
        self.assertEqual(mode, "both")
        self.assertIsNone(fingerprint)
        records.assert_called_once_with(dataset, "ir", "image")

    def test_tbpr_uses_images_only(self):
        dataset = SimpleNamespace(text_dict={"query": "person description"})
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "qwen_vl_pipeline": SimpleNamespace(dataset_records=Mock(return_value=[
                        {"id": "img", "text": "ignored", "image": "/data/p.jpg"},
                    ])),
                },
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, _ = adaptive_view_encoding.selection_source_pools(
                self.args("tbpr", "text"), api, sampling_policy="corpus_multiround",
            )
        self.assertEqual(texts, [])
        self.assertEqual(len(images), 1)
        self.assertEqual(mode, "image")

    def test_cir_is_rejected_before_reading_corpus_records(self):
        api = SimpleNamespace(build_dataset=Mock(side_effect=AssertionError("must not load dataset")))
        with self.assertRaisesRegex(ValueError, "CIR/Fashion-IQ"):
            adaptive_view_encoding.selection_source_pools(
                self.args("cir", "composed"),
                api,
                sampling_policy="corpus_multiround",
            )
        api.build_dataset.assert_not_called()

    def test_fused_uses_corpus_both_modalities_and_never_queries(self):
        dataset = SimpleNamespace()
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        calls = []

        def records(_dataset, task_type, kind):
            calls.append(kind)
            if kind == "query":
                return [{"id": "query-only", "text": "must not be sampled", "image": "/q.jpg"}]
            return [
                {"id": "c1", "text": "corpus text", "image": "/c1.jpg"},
                {"id": "c2", "text": "", "image": "/c2.jpg"},
            ]

        with (
            patch.dict(
                sys.modules,
                {"qwen_vl_pipeline": SimpleNamespace(dataset_records=Mock(side_effect=records))},
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, _ = adaptive_view_encoding.selection_source_pools(
                self.args("t2it", "text"), api, sampling_policy="corpus_multiround",
            )
        self.assertEqual([row["id"] for row in texts], ["c1"])
        self.assertEqual([row["id"] for row in images], ["c1", "c2"])
        self.assertEqual(mode, "both")
        self.assertEqual(calls, ["corpus"])

    def test_fused_text_only_corpus_uses_text_mode(self):
        dataset = SimpleNamespace()
        api = SimpleNamespace(
            build_dataset=lambda _args: dataset,
            _plain_text=lambda value: value,
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "qwen_vl_pipeline": SimpleNamespace(dataset_records=Mock(return_value=[
                        {"id": "c", "text": "target text", "image": None},
                    ])),
                },
            ),
            patch.object(prompt_constraints, PROMPT_CONSTRAINTS_ACTIVE, return_value=False),
        ):
            texts, images, mode, _ = adaptive_view_encoding.selection_source_pools(
                self.args("it2t", "image"), api, sampling_policy="corpus_multiround",
            )
        self.assertEqual(len(texts), 1)
        self.assertEqual(images, [])
        self.assertEqual(mode, "text")


class ShellPolicyPropagationTests(unittest.TestCase):
    def test_multiview_launcher_supports_all_views_and_corpus_only_pmi(self):
        script = (
            ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview.sh"
        ).read_text(encoding="utf-8")
        default = (
            'VIEW_SELECTION_SAMPLING_POLICY='
            '"${VIEW_SELECTION_SAMPLING_POLICY:-corpus_multiround}"'
        )
        self.assertIn(default, script)
        self.assertLess(script.index(default), script.index("source "))
        self.assertIn(
            "legacy|corpus_multiround|corpus_single_fixed|corpus_single_auto",
            script,
        )
        self.assertIn(
            "VIEW_SELECTION_SAMPLING_POLICY must be legacy or corpus_*.",
            script,
        )
        self.assertIn(
            '--view-selection-sampling-policy '
            '"$VIEW_SELECTION_SAMPLING_POLICY"',
            script,
        )
        self.assertIn(
            "VIEW_SELECTION_MODE=all requires "
            "VIEW_SELECTION_SAMPLING_POLICY=legacy.",
            script,
        )
        self.assertIn(
            "VIEW_SELECTION_MODE=probability_mass requires a corpus_* "
            "sampling policy.",
            script,
        )
        self.assertIn(
            "--view-selection-mode all requires "
            "--view-selection-sampling-policy legacy.",
            script,
        )
        self.assertIn(
            "--view-selection-mode probability_mass requires a corpus_* "
            "sampling policy.",
            script,
        )
        self.assertIn(
            'VIEW_SELECTION_SPLIT="${VIEW_SELECTION_SPLIT:-$DATASET_SPLIT}"',
            script,
        )

    def test_all_three_stage_and_adaptive_encode_scripts_share_policy(self):
        scripts = ROOT / "scripts"
        targets = sorted(scripts.glob("three_stage_retrieval_pipeline*.sh"))
        targets += sorted(scripts.glob("encode_adaptive_views*.sh"))
        self.assertGreater(len(targets), 20)
        for path in targets:
            with self.subTest(path=path.name):
                self.assertIn(
                    "view_selection_sampling_policy.sh",
                    path.read_text(encoding="utf-8-sig"),
                )


if __name__ == "__main__":
    unittest.main()
