from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from generated_image_prior import (
    ImageGenerationConfig,
    build_question_prompt,
    build_question_style_profile,
    detect_image_model_kind,
    generate_image_pool,
    generate_it2t_questions,
    resolve_image_generation_settings,
    sample_corpus_text_records,
    validate_generated_question,
)


class FakeImageGenerator:
    def __init__(self, model_name="fake-image-model"):
        self.model_name = model_name
        self.calls = []

    def identity(self):
        return {"path": self.model_name}

    def generate(self, prompts, seed):
        self.calls.append((list(prompts), seed))
        config = self.config
        return [
            Image.new("RGB", (config.width, config.height), (seed % 255, len(prompt) % 255, 17))
            for prompt in prompts
        ]

    def close(self):
        pass


def generation_config(**overrides):
    values = dict(
        width=32,
        height=24,
        steps=4,
        guidance_scale=3.0,
        dtype="float16",
        variant="fp16",
        device="cpu",
        batch_size=2,
        negative_prompt="",
        prompt_template="image of {caption}",
        seed=19,
    )
    values.update(overrides)
    return ImageGenerationConfig(**values)


class GeneratedImagePoolTests(unittest.TestCase):
    def test_sampling_is_deterministic_and_strict(self):
        records = [
            {"id": f"item-{index}", "text": f"caption number {index}"}
            for index in range(10)
        ]
        first = sample_corpus_text_records(records, 4, 42)
        second = sample_corpus_text_records(reversed(records), 4, 42)
        self.assertEqual(first, second)
        self.assertEqual(len({row["id"] for row in first}), 4)
        with self.assertRaisesRegex(ValueError, "only 10"):
            sample_corpus_text_records(records, 11, 42)

    def test_generated_pool_is_generated_verified_and_reused(self):
        sources = [
            {"id": "a", "text": "a red bus"},
            {"id": "b", "text": "a blue bicycle"},
            {"id": "c", "text": "a green train"},
        ]
        config = generation_config()
        generator = FakeImageGenerator()
        generator.config = config
        with tempfile.TemporaryDirectory() as temporary:
            progress = []
            pool, report, records = generate_image_pool(
                sources,
                config=config,
                generator=generator,
                artifact_root=temporary,
                scope={"dataset": "fixture", "split": "test"},
                progress_callback=progress.append,
            )
            self.assertEqual(len(progress), 4)
            self.assertIn(
                "images 0/3: generating images 1-2 "
                "(batch 1/2, generated=0, cached=0",
                progress[0],
            )
            self.assertIn(
                "images 2/3: generating images 3-3 "
                "(batch 2/2, generated=2, cached=0",
                progress[1],
            )
            self.assertIn(
                "images 3/3: validating images and writing manifest",
                progress[2],
            )
            self.assertRegex(
                progress[3],
                r"images 3/3: complete "
                r"\(generated=3, cached=0, elapsed=",
            )
            self.assertEqual(len(pool), 3)
            self.assertEqual(len(records), 3)
            self.assertEqual([call[0] for call in generator.calls], [
                ["image of a red bus", "image of a blue bicycle"],
                ["image of a green train"],
            ])
            self.assertEqual([call[1] for call in generator.calls], [19, 21])
            for row in pool:
                self.assertIsNone(row["text"])
                self.assertTrue(Path(row["image"]).is_file())
            manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["images"]), 3)
            # Recorded seeds follow the per-batch generator seeds, not the row index.
            self.assertEqual([row["seed"] for row in manifest["images"]], [19, 19, 21])

            calls_before = len(generator.calls)
            reuse_progress = []
            reused_pool, reused_report, _ = generate_image_pool(
                sources,
                config=config,
                generator=generator,
                artifact_root=temporary,
                scope={"dataset": "fixture", "split": "test"},
                progress_callback=reuse_progress.append,
            )
            self.assertEqual(len(reuse_progress), 1)
            self.assertRegex(
                reuse_progress[0],
                r"images 3/3: cache hit "
                r"\(generated=0, cached=3, elapsed=",
            )
            self.assertEqual(len(generator.calls), calls_before)
            self.assertEqual(pool, reused_pool)
            self.assertEqual(report["cache_key"], reused_report["cache_key"])

            changed_generator = FakeImageGenerator("another-image-model")
            changed_generator.config = config
            _, changed_report, _ = generate_image_pool(
                sources,
                config=config,
                generator=changed_generator,
                artifact_root=temporary,
                scope={"dataset": "fixture", "split": "test"},
            )
            self.assertNotEqual(report["cache_key"], changed_report["cache_key"])

    def test_progress_reports_cached_and_regenerated_batches(self):
        sources = [
            {"id": "a", "text": "a red bus"},
            {"id": "b", "text": "a blue bicycle"},
            {"id": "c", "text": "a green train"},
        ]
        config = generation_config()
        generator = FakeImageGenerator()
        generator.config = config
        with tempfile.TemporaryDirectory() as temporary:
            pool, report, _ = generate_image_pool(
                sources,
                config=config,
                generator=generator,
                artifact_root=temporary,
                scope={"dataset": "fixture"},
            )
            Path(report["manifest"]).unlink()
            Path(pool[1]["image"]).unlink()
            generator.calls.clear()
            progress = []
            _, _, _ = generate_image_pool(
                sources,
                config=config,
                generator=generator,
                artifact_root=temporary,
                scope={"dataset": "fixture"},
                progress_callback=progress.append,
            )
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(
            generator.calls[0][0],
            ["image of a red bus", "image of a blue bicycle"],
        )
        self.assertIn("generated=0, cached=0", progress[0])
        self.assertIn(
            "images 3/3: cached batch 2/2 "
            "(generated=2, cached=1",
            progress[1],
        )
        self.assertRegex(
            progress[-1],
            r"images 3/3: complete "
            r"\(generated=2, cached=1, elapsed=",
        )


class ImageModelProfileTests(unittest.TestCase):
    def test_auto_detects_realvisxl_sdxl_and_zimage_turbo(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sdxl = root / "stable-diffusion-xl-base-1.0"
            realvis = root / "RealVisXL_V5.0"
            zimage = root / "Z-Image-Turbo"
            for path in (sdxl, realvis, zimage):
                path.mkdir()
            (sdxl / "model_index.json").write_text(
                '{"_class_name": "StableDiffusionXLPipeline"}',
                encoding="utf-8",
            )
            (realvis / "model_index.json").write_text(
                '{"_class_name": "StableDiffusionXLPipeline"}',
                encoding="utf-8",
            )
            (zimage / "model_index.json").write_text(
                '{"_class_name": "ZImagePipeline"}',
                encoding="utf-8",
            )
            self.assertEqual(detect_image_model_kind(sdxl), "sdxl")
            self.assertEqual(detect_image_model_kind(realvis), "realvisxl")
            self.assertEqual(detect_image_model_kind(zimage), "zimage_turbo")

            _, sdxl_settings = resolve_image_generation_settings(sdxl)
            _, realvis_settings = resolve_image_generation_settings(realvis)
            _, zimage_settings = resolve_image_generation_settings(zimage)
        self.assertEqual(sdxl_settings, {
            "model_kind": "sdxl",
            "dtype": "float16",
            "variant": "fp16",
            "steps": 25,
            "guidance_scale": 7.0,
        })
        self.assertEqual(realvis_settings, {
            "model_kind": "realvisxl",
            "dtype": "float16",
            "variant": "fp16",
            "steps": 32,
            "guidance_scale": 5.5,
        })
        self.assertEqual(zimage_settings, {
            "model_kind": "zimage_turbo",
            "dtype": "bfloat16",
            "variant": None,
            "steps": 9,
            "guidance_scale": 0.0,
        })

    def test_profile_defaults_can_be_explicitly_overridden(self):
        profile, settings = resolve_image_generation_settings(
            Path("Z-Image-Turbo"),
            model_kind="zimage_turbo",
            dtype="float32",
            variant="",
            steps=15,
            guidance_scale=2.5,
        )
        self.assertEqual(profile.pipeline_class, "ZImagePipeline")
        self.assertEqual(settings, {
            "model_kind": "zimage_turbo",
            "dtype": "float32",
            "variant": None,
            "steps": 15,
            "guidance_scale": 2.5,
        })


class It2tQuestionTests(unittest.TestCase):
    # The style profile now comes from the dataset's own query questions,
    # mirroring Imagetext2TextRetrievalDataset.id2query.
    corpus = [
        {"id": "a", "text": "What color is the red bus?"},
        {"id": "b", "text": "Where is the black cat sitting?"},
        {"id": "c", "text": "Is the white dog running quickly?"},
        {"id": "d", "text": "Can the small bird fly outside?"},
        {"id": "e", "text": "Which person is holding the ball?"},
        {"id": "f", "text": "What object is beside the blue car?"},
    ]

    def make_image_sources(self, root: Path):
        generator = FakeImageGenerator()
        generator.config = generation_config(batch_size=1)
        pool, _, records = generate_image_pool(
            [{"id": "a", "text": "What color is the red bus?"},
             {"id": "b", "text": "Where is the black cat sitting?"}],
            config=generation_config(batch_size=1),
            generator=generator,
            artifact_root=root,
            scope={"dataset": "fixture"},
        )
        return pool, records

    def test_style_prompt_matches_dataset_questions(self):
        profile = build_question_style_profile(self.corpus)
        self.assertEqual(profile["modal_sentence_count"], 1)
        self.assertGreater(profile["question_mark_fraction"], 0.5)
        self.assertTrue(profile["opening_phrases"])
        prompt = build_question_prompt(profile)
        self.assertIn("Real questions from the dataset", prompt)
        self.assertIn(profile["opening_phrases"][0]["phrase"], prompt)
        self.assertNotIn("corpus", prompt)
        self.assertIn("- Common question openings:", prompt)
        self.assertIn("Is the white dog running quickly?", prompt)

    def test_question_prompt_can_omit_dataset_demonstrations(self):
        profile = build_question_style_profile(self.corpus)
        prompt = build_question_prompt(profile, use_demonstrations=False)
        self.assertNotIn("Real questions from the dataset", prompt)
        self.assertNotIn("shown below", prompt)
        for record in profile["demonstrations"]:
            self.assertNotIn(record["text"], prompt)
        self.assertIn("Length: median", prompt)
        self.assertIn("- Common question openings:", prompt)
        self.assertIn("matches the dataset question style inferred below", prompt)
        self.assertIn("Return only the new question.", prompt)

    def test_validation_accepts_real_questions_and_rejects_declarations(self):
        profile = build_question_style_profile(self.corpus)
        accepted = validate_generated_question("What is parked beside the fence?", profile)
        self.assertEqual(accepted, "What is parked beside the fence?")
        with self.assertRaisesRegex(ValueError, "not written as a question"):
            validate_generated_question("A red bus is parked beside the fence.", profile)
        with self.assertRaisesRegex(ValueError, "copied a real dataset question"):
            validate_generated_question(self.corpus[0]["text"], profile)
        self.assertEqual(
            validate_generated_question(
                self.corpus[0]["text"],
                profile,
                use_demonstrations=False,
            ),
            self.corpus[0]["text"],
        )

    def test_question_generation_without_demonstrations_has_a_distinct_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool, records = self.make_image_sources(Path(temporary))
            profile = build_question_style_profile(self.corpus)
            outputs_with_demonstrations = iter([
                "What is inside the red box?",
                "What is beside the green door?",
            ])
            _, report_with, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=lambda *_: next(outputs_with_demonstrations),
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )

            prompts = []
            outputs_without_demonstrations = iter([
                self.corpus[0]["text"],
                "What is above the yellow shelf?",
            ])

            def without_demonstrations(prompt, image_path, maximum_tokens):
                prompts.append(prompt)
                return next(outputs_without_demonstrations)

            updated, report_without, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=without_demonstrations,
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
                use_demonstrations=False,
            )
            self.assertEqual(
                [row["text"] for row in updated],
                [
                    self.corpus[0]["text"],
                    "What is above the yellow shelf?",
                ],
            )
            self.assertFalse(report_without["use_demonstrations"])
            self.assertTrue(report_with["use_demonstrations"])
            self.assertNotEqual(report_with["cache_key"], report_without["cache_key"])
            self.assertEqual(len(prompts), 2)
            for prompt in prompts:
                self.assertNotIn("Real questions from the dataset", prompt)
                for record in profile["demonstrations"]:
                    self.assertNotIn(record["text"], prompt)
            manifest = json.loads(
                Path(report_without["manifest"]).read_text(encoding="utf-8")
            )
            self.assertFalse(manifest["use_demonstrations"])
            reused, reused_report, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=lambda *_: self.fail(
                    "without-demonstrations cache was not reused"
                ),
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
                use_demonstrations=False,
            )
            self.assertEqual(updated, reused)
            self.assertEqual(
                report_without["cache_key"],
                reused_report["cache_key"],
            )

    def test_question_generation_retries_and_caches(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool, records = self.make_image_sources(Path(temporary))
            profile = build_question_style_profile(self.corpus)
            outputs = iter([
                "Answer: a bus",
                "What is inside the red box?",
                "What is beside the green door?",
            ])
            calls = []

            def question_generator(prompt, image_path, maximum_tokens):
                calls.append((prompt, image_path, maximum_tokens))
                return next(outputs)

            updated, report, updated_records = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=question_generator,
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            self.assertEqual([row["text"] for row in updated], [
                "What is inside the red box?",
                "What is beside the green door?",
            ])
            self.assertEqual(len(calls), 3)
            self.assertTrue(Path(report["manifest"]).is_file())
            self.assertEqual(len(updated_records), 2)
            self.assertEqual(report["dropped_count"], 0)
            manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["questions"]), {"a", "b"})
            self.assertEqual(manifest["dropped"], {})

            updated_again, second_report, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=lambda *_: self.fail("cache was not reused"),
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            self.assertEqual(updated, updated_again)
            self.assertEqual(report["cache_key"], second_report["cache_key"])

    def test_three_failures_drop_the_example_instead_of_failing(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool, records = self.make_image_sources(Path(temporary))
            profile = build_question_style_profile(self.corpus)
            outputs = iter([
                "Answer: a bus", "Answer: a bus", "Answer: a bus",
                "What is stored inside the red box?",
            ])
            calls = []

            def question_generator(prompt, image_path, maximum_tokens):
                calls.append(records[0]["id"])
                return next(outputs)

            updated, report, updated_records = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=question_generator,
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            self.assertEqual(len(calls), 4)
            self.assertEqual([row["id"] for row in updated], ["generated-image:b"])
            self.assertEqual(len(updated_records), 1)
            self.assertEqual(report["dropped"], ["a"])
            self.assertEqual(report["dropped_count"], 1)
            manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["questions"]), {"b"})
            self.assertIn("reason", manifest["dropped"]["a"])

            updated_again, second_report, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=lambda *_: self.fail("dropped examples must not be retried"),
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            self.assertEqual(updated_again, updated)
            self.assertEqual(second_report["cache_key"], report["cache_key"])
            self.assertEqual(second_report["dropped"], ["a"])

    def test_partial_manifest_resumes_only_missing_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool, records = self.make_image_sources(Path(temporary))
            profile = build_question_style_profile(self.corpus)
            outputs = iter([
                "What is inside the red box?",
                "What is beside the green door?",
            ])

            def first_run_generator(prompt, image_path, maximum_tokens):
                return next(outputs)

            _, report, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=first_run_generator,
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            manifest_path = Path(report["manifest"])
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            # Simulate an interrupted run that only finished the first question.
            payload["questions"].pop(records[1]["id"])
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")

            calls = []

            def resumed_generator(prompt, image_path, maximum_tokens):
                calls.append(image_path)
                return "What is painted on the garage door?"

            updated, second_report, _ = generate_it2t_questions(
                pool,
                records,
                profile=profile,
                question_generator=resumed_generator,
                question_model_identity={"path": "fake-mllm"},
                artifact_root=temporary,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual([row["text"] for row in updated], [
                "What is inside the red box?",
                "What is painted on the garage door?",
            ])
            self.assertEqual(second_report["cache_key"], report["cache_key"])
            self.assertEqual(second_report["dropped_count"], 0)


class GeneratedPriorShellTests(unittest.TestCase):
    def test_shell_preserves_batch_and_selects_new_entry(self):
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.sh"
        ).read_text(encoding="utf-8")
        for required in (
            "DATASETS",
            "MODEL_FAMILIES",
            "RANKER_MODEL_PATHS",
            "STAGE2_SCORERS",
            "USE_VIEW_PMI",
            "generated_image_precomputed",
            "RERANK_PRIOR_IMAGE_MODEL_PATHS",
            "RERANK_PRIOR_IMAGE_MODEL_KIND",
            "RERANK_PRIOR_EXAMPLES",
            "RERANK_PRIOR_AVERAGE_EXAMPLES",
            "RERANK_PRIOR_AVERAGE_SWEEP",
            "RERANK_PRIOR_QUESTION_USE_DEMONSTRATIONS",
            "forced_single_query_args",
            '*" coco "*|*" flickr "*',
            "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.py",
            "--rerank-prior-average-sweep",
            "--rerank-prior-image-model-kind",
            "--no-rerank-prior-question-use-demonstrations",
        ):
            self.assertIn(required, script)
        self.assertNotIn("--rerank-prior-source ", script)
        self.assertNotIn("--rerank-prior-source-limit", script)
        self.assertNotIn("RERANK_PRIOR_SOURCE_LIMIT", script)
        self.assertIn(
            'RERANK_PRIOR_IMAGE_MODEL_KIND="${RERANK_PRIOR_IMAGE_MODEL_KIND:-auto}"',
            script,
        )
        self.assertIn(
            'RERANK_PRIOR_IMAGE_DTYPE="${RERANK_PRIOR_IMAGE_DTYPE:-auto}"',
            script,
        )
        self.assertIn(
            'RERANK_PRIOR_IMAGE_VARIANT="${RERANK_PRIOR_IMAGE_VARIANT-auto}"',
            script,
        )
        self.assertIn(
            'RERANK_PRIOR_IMAGE_STEPS="${RERANK_PRIOR_IMAGE_STEPS:-auto}"',
            script,
        )
        self.assertIn(
            "_DEFAULT_RERANK_PRIOR_IMAGE_PROMPT_TEMPLATE='RAW candid "
            "documentary photograph of the following scene: {caption}.",
            script,
        )
        self.assertIn(
            "_DEFAULT_RERANK_PRIOR_IMAGE_NEGATIVE_PROMPT='illustration, "
            "painting, drawing, cartoon, anime, comic, 3D render, CGI,",
            script,
        )
        self.assertIn(
            'RERANK_PRIOR_IMAGE_PROMPT_TEMPLATE='
            '"${RERANK_PRIOR_IMAGE_PROMPT_TEMPLATE:-'
            '$_DEFAULT_RERANK_PRIOR_IMAGE_PROMPT_TEMPLATE}"',
            script,
        )
        self.assertIn(
            '${DEPLOYMENT_ROOT}/checkpoints/stable-diffusion-xl-base-1.0',
            script,
        )
        self.assertNotIn(
            '${PROJECT}/checkpoints/stable-diffusion-xl-base-1.0',
            script,
        )
        # The direction override must only fire when this invocation reranks.
        self.assertIn("rerank_will_run", script)
        self.assertIn("cli_stop_after_stage2", script)

        python_entry = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("--rerank-prior-source-limit", python_entry)
        self.assertNotIn("rerank_prior_source_limit", python_entry)
        # The it2t question style profile must come from dataset queries, not
        # the candidate answer passages that are sampled for image generation.
        self.assertIn("_generated_prior_question_records", python_entry)
        self.assertIn('dataset_records(dataset, "it2t", "query")', python_entry)
        self.assertIn("build_question_style_profile(question_records)", python_entry)
        self.assertIn(
            "--rerank-prior-question-use-demonstrations", python_entry
        )
        self.assertIn("use_demonstrations=", python_entry)
        self.assertIn('if image_prior_batch and task == "ir":', python_entry)
        self.assertNotIn(
            'if image_prior_batch and dataset == "flickr":',
            python_entry,
        )
        self.assertNotIn("generation_source_ids", python_entry)


if __name__ == "__main__":
    unittest.main()
