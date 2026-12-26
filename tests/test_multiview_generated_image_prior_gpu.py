from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import three_stage_retrieval_pipeline_multiview_generated_image_prior as gpu_multiview


class GeneratedPriorGpuEntryTests(unittest.TestCase):
    def test_entrypoint_resolves_model_profiles_and_allows_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zimage = root / "Z-Image-Turbo"
            realvis = root / "RealVisXL_V5.0"
            zimage.mkdir()
            realvis.mkdir()
            (zimage / "model_index.json").write_text(
                '{"_class_name": "ZImagePipeline"}',
                encoding="utf-8",
            )
            (realvis / "model_index.json").write_text(
                '{"_class_name": "StableDiffusionXLPipeline"}',
                encoding="utf-8",
            )
            common = ["--rerank-prior-mode", "generated_image_precomputed"]
            zargs = gpu_multiview.arguments([
                *common,
                "--rerank-prior-image-model-name-or-path",
                str(zimage),
            ])
            rargs = gpu_multiview.arguments([
                *common,
                "--rerank-prior-image-model-name-or-path",
                str(realvis),
            ])
            overridden = gpu_multiview.arguments([
                *common,
                "--rerank-prior-image-model-name-or-path",
                str(zimage),
                "--rerank-prior-image-dtype",
                "float32",
                "--rerank-prior-image-variant",
                "custom",
                "--rerank-prior-image-steps",
                "15",
                "--rerank-prior-image-guidance-scale",
                "2.5",
            ])
            multi = gpu_multiview.generated_image_model_namespaces(
                gpu_multiview.arguments([
                    *common,
                    "--rerank-prior-image-model-name-or-paths",
                    str(zimage),
                    str(realvis),
                ])
            )
        self.assertEqual(
            (
                zargs.rerank_prior_image_dtype,
                zargs.rerank_prior_image_variant,
                zargs.rerank_prior_image_steps,
                zargs.rerank_prior_image_guidance_scale,
            ),
            ("bfloat16", None, 9, 0.0),
        )
        self.assertEqual(
            (
                rargs.rerank_prior_image_dtype,
                rargs.rerank_prior_image_variant,
                rargs.rerank_prior_image_steps,
                rargs.rerank_prior_image_guidance_scale,
            ),
            ("float16", "fp16", 32, 5.5),
        )
        self.assertEqual(
            (
                overridden.rerank_prior_image_dtype,
                overridden.rerank_prior_image_variant,
                overridden.rerank_prior_image_steps,
                overridden.rerank_prior_image_guidance_scale,
            ),
            ("float32", "custom", 15, 2.5),
        )
        self.assertEqual(
            [
                (
                    Path(item.rerank_prior_image_model_name_or_path).name,
                    item.rerank_prior_image_dtype,
                    item.rerank_prior_image_variant,
                    item.rerank_prior_image_steps,
                    item.rerank_prior_image_guidance_scale,
                )
                for item in multi
            ],
            [
                ("Z-Image-Turbo", "bfloat16", None, 9, 0.0),
                ("RealVisXL_V5.0", "float16", "fp16", 32, 5.5),
            ],
        )

    def test_question_demonstrations_flag_defaults_true_and_can_be_disabled(self):
        default = gpu_multiview.arguments([])
        enabled = gpu_multiview.arguments([
            "--rerank-prior-question-use-demonstrations",
        ])
        disabled = gpu_multiview.arguments([
            "--no-rerank-prior-question-use-demonstrations",
        ])
        self.assertTrue(default.rerank_prior_question_use_demonstrations)
        self.assertTrue(enabled.rerank_prior_question_use_demonstrations)
        self.assertFalse(disabled.rerank_prior_question_use_demonstrations)

        with tempfile.TemporaryDirectory() as temporary:
            image_model = Path(temporary) / "sdxl"
            image_model.mkdir()
            common = [
                "--dataset-name",
                "remuq",
                "--rerank-prior-mode",
                "generated_image_precomputed",
                "--rerank-prior-image-model-name-or-path",
                str(image_model),
            ]
            enabled_args = gpu_multiview.arguments(common)
            disabled_args = gpu_multiview.arguments([
                *common,
                "--no-rerank-prior-question-use-demonstrations",
            ])
            with_demonstrations = gpu_multiview.multi_scorer_configuration(
                enabled_args,
                include_rankers=False,
            )["arguments"]
            without_demonstrations = gpu_multiview.multi_scorer_configuration(
                disabled_args,
                include_rankers=False,
            )["arguments"]
            base_metadata = {"retrieval": "same"}
            enabled_metadata = {
                **base_metadata,
                **gpu_multiview.question_demonstration_configuration(
                    enabled_args
                ),
            }
            disabled_metadata = {
                **base_metadata,
                **gpu_multiview.question_demonstration_configuration(
                    disabled_args
                ),
            }
            enabled_dir = gpu_multiview._result_output_dir(
                enabled_args,
                {"metadata": enabled_metadata},
                None,
                multi_scorers=False,
                multi_rankers=False,
                multi_generators=False,
            )
            disabled_dir = gpu_multiview._result_output_dir(
                disabled_args,
                {"metadata": disabled_metadata},
                None,
                multi_scorers=False,
                multi_rankers=False,
                multi_generators=False,
            )
        self.assertEqual(enabled_metadata, base_metadata)
        self.assertEqual(disabled_metadata, {
            **base_metadata,
            "rerank_prior_question_use_demonstrations": False,
        })
        self.assertNotEqual(enabled_dir, disabled_dir)
        self.assertNotIn(
            "rerank_prior_question_use_demonstrations",
            with_demonstrations,
        )
        self.assertFalse(
            without_demonstrations[
                "rerank_prior_question_use_demonstrations"
            ]
        )

    def test_both_entrypoints_put_question_mode_in_retrieval_metadata(self):
        for filename in (
            "three_stage_retrieval_pipeline_multiview_generated_image_prior.py",
            "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.py",
        ):
            source = (SRC / filename).read_text(encoding="utf-8")
            self.assertIn(
                "metadata.update(question_demonstration_configuration(args))",
                source,
            )
            self.assertIn(
                "progress_callback=lambda message: print(message, flush=True)",
                source,
            )

    def test_gpu_shell_and_python_remove_npu_runtime(self):
        root = ROOT
        script = (
            root
            / "scripts"
            / "three_stage_retrieval_pipeline_multiview_generated_image_prior.sh"
        ).read_text(encoding="utf-8")
        python_entry = (
            root
            / "src"
            / "three_stage_retrieval_pipeline_multiview_generated_image_prior.py"
        ).read_text(encoding="utf-8")

        for required in (
            "GPUS",
            "CUDA_VISIBLE_DEVICES",
            "LAUNCHER",
            "DEEPSPEED_BIN",
            "TORCHRUN_BIN",
            "DATASETS",
            "MODEL_FAMILIES",
            "STAGE2_SCORERS",
            "USE_VIEW_PMI",
            "generated_image_precomputed",
            "RERANK_PRIOR_IMAGE_MODEL_PATHS",
            "RERANK_PRIOR_IMAGE_MODEL_KIND",
            "RERANK_PRIOR_EXAMPLES",
            "RERANK_PRIOR_QUESTION_USE_DEMONSTRATIONS",
            "forced_single_query_args",
            '*" coco "*|*" flickr "*',
            "three_stage_retrieval_pipeline_multiview_generated_image_prior.py",
            "/root/gpufree-share/checkpoints/stable-diffusion-xl-base-1.0",
            "--no-rerank-prior-question-use-demonstrations",
            "--rerank-prior-image-model-kind",
        ):
            self.assertIn(required, script)

        for forbidden in (
            "torch_npu",
            "transfer_to_npu",
            "_enable_ascend_npu",
            "TORCH_COMPILE_DISABLE",
            "_TORCH",
            "NPUS",
            "ASCEND_RT_VISIBLE_DEVICES",
        ):
            self.assertNotIn(forbidden, python_entry)
            self.assertNotIn(forbidden, script)

        for required_default in (
            'RERANK_PRIOR_IMAGE_MODEL_KIND="${RERANK_PRIOR_IMAGE_MODEL_KIND:-auto}"',
            'RERANK_PRIOR_IMAGE_DTYPE="${RERANK_PRIOR_IMAGE_DTYPE:-auto}"',
            'RERANK_PRIOR_IMAGE_VARIANT="${RERANK_PRIOR_IMAGE_VARIANT-auto}"',
            'RERANK_PRIOR_IMAGE_STEPS="${RERANK_PRIOR_IMAGE_STEPS:-auto}"',
            'RERANK_PRIOR_IMAGE_GUIDANCE_SCALE="${RERANK_PRIOR_IMAGE_GUIDANCE_SCALE:-auto}"',
            "_DEFAULT_RERANK_PRIOR_IMAGE_PROMPT_TEMPLATE='RAW candid "
            "documentary photograph of the following scene: {caption}.",
            "_DEFAULT_RERANK_PRIOR_IMAGE_NEGATIVE_PROMPT='illustration, "
            "painting, drawing, cartoon, anime, comic, 3D render, CGI,",
        ):
            self.assertIn(required_default, script)

        self.assertNotIn(
            "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.py",
            script,
        )
        self.assertIn("_generated_image_prior_example_pool", python_entry)
        self.assertIn("generated_image_model_namespaces", python_entry)
        self.assertIn("multi_generators", python_entry)
        self.assertIn(
            "--rerank-prior-question-use-demonstrations", python_entry
        )
        self.assertIn("use_demonstrations=", python_entry)
        self.assertNotIn("--rerank-prior-source ", script)
        self.assertNotIn("--rerank-prior-source-limit", python_entry)

    def test_batch_jobs_force_all_ir_datasets_to_i2t_for_generated_prior(self):
        with tempfile.TemporaryDirectory() as temporary:
            image_model = Path(temporary) / "sdxl"
            image_model.mkdir()
            env = {
                "DATASETS": "coco llava",
                "MODEL_FAMILIES": "llava_mistral",
                "IR_QUERY_TYPES": "image text",
                "CHECKPOINT_ROOT": temporary,
            }
            jobs = gpu_multiview.batch_jobs(
                [
                    "search",
                    "--data-root",
                    temporary,
                    "--rerank-prior-mode",
                    "generated_image_precomputed",
                    "--rerank-prior-image-model-name-or-path",
                    str(image_model),
                ],
                env,
            )
        self.assertEqual(
            [(args.dataset_name, args.query_type) for _, args, _ in jobs],
            [("coco", "image"), ("llava", "image")],
        )

    def test_batch_jobs_keep_both_ir_directions_without_reranking(self):
        with tempfile.TemporaryDirectory() as temporary:
            image_model = Path(temporary) / "sdxl"
            image_model.mkdir()
            jobs = gpu_multiview.batch_jobs(
                [
                    "encode",
                    "--data-root",
                    temporary,
                    "--rerank-prior-mode",
                    "generated_image_precomputed",
                    "--rerank-prior-image-model-name-or-path",
                    str(image_model),
                ],
                {
                    "DATASETS": "coco",
                    "MODEL_FAMILIES": "llava_mistral",
                    "IR_QUERY_TYPES": "image text",
                    "CHECKPOINT_ROOT": temporary,
                },
            )
        self.assertEqual(
            [(args.dataset_name, args.query_type) for _, args, _ in jobs],
            [("coco", "image"), ("coco", "text")],
        )

    def test_batch_worker_uses_gpu_launchers(self):
        for launcher, launcher_option in (
            ("deepspeed", "--num_gpus=3"),
            ("torchrun", "--nproc-per-node=3"),
        ):
            with self.subTest(launcher=launcher):
                env = {
                    "GPUS": "3",
                    "NUM_NODES": "2",
                    "MASTER_PORT": "29600",
                    "LAUNCHER": launcher,
                    "DEEPSPEED_BIN": sys.executable,
                    "TORCHRUN_BIN": sys.executable,
                }
                command = gpu_multiview.batch_worker_command(env, ["all"])
                self.assertEqual(command[0], sys.executable)
                self.assertIn(launcher_option, command)
                self.assertIn(str(Path(gpu_multiview.__file__).resolve()), command)


if __name__ == "__main__":
    unittest.main()
