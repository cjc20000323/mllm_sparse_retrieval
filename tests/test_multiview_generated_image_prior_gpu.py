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
            "RERANK_PRIOR_EXAMPLES",
            "forced_single_query_args",
            '*" coco "*|*" flickr "*',
            "three_stage_retrieval_pipeline_multiview_generated_image_prior.py",
            "/root/gpufree-share/checkpoints/stable-diffusion-xl-base-1.0",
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

        self.assertNotIn(
            "three_stage_retrieval_pipeline_multiview_npu_generated_image_prior.py",
            script,
        )
        self.assertIn("_generated_image_prior_example_pool", python_entry)
        self.assertIn("generated_image_model_namespaces", python_entry)
        self.assertIn("multi_generators", python_entry)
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
