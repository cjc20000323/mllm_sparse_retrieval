from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

exporter = import_module("extract_multiview_top_tokens")


class FakeTokenizer:
    def convert_ids_to_tokens(self, token_id):
        return f"t{token_id}"


class TopTokenTests(unittest.TestCase):
    def test_sparse_weights_follow_log1p_relu_and_token_id_tie_break(self):
        logits = torch.tensor([2.0, 0.0, -1.0, 0.0, 3.0])
        actual = exporter.sparse_top_tokens(logits, FakeTokenizer(), 4)

        self.assertEqual(
            [row["token_id"] for row in actual],
            [4, 0, 1, 2],
        )
        expected = [float(torch.log1p(torch.tensor(3.0))), float(torch.log1p(torch.tensor(2.0)))]
        self.assertAlmostEqual(actual[0]["sparse_weight"], expected[0])
        self.assertAlmostEqual(actual[1]["sparse_weight"], expected[1])
        self.assertEqual(actual[0]["raw_logit"], 3.0)
        self.assertEqual(
            actual[0]["quantized_weight"],
            round(expected[0] * 100),
        )
        self.assertEqual(actual[2]["sparse_weight"], 0.0)
        self.assertEqual(actual[3]["sparse_weight"], 0.0)

    def test_sparse_weights_reject_nonfinite_or_multirow_logits(self):
        with self.assertRaises(ValueError):
            exporter.sparse_top_tokens(torch.tensor([float("nan")]), FakeTokenizer(), 1)
        with self.assertRaises(ValueError):
            exporter.sparse_top_tokens(torch.zeros((2, 3)), FakeTokenizer(), 1)


class RecordAndSamplingTests(unittest.TestCase):
    def test_modality_detection_covers_text_image_and_mixed(self):
        self.assertEqual(exporter.record_modality({"text": "caption"}), "text")
        self.assertEqual(exporter.record_modality({"image": "/a.jpg"}), "image")
        self.assertEqual(
            exporter.record_modality({"image": "/a.jpg", "text": "caption"}),
            "image_text",
        )

    def test_sampling_is_deterministic_without_replacement(self):
        records = [{"id": str(index), "text": f"text {index}"} for index in range(150)]
        first = exporter.sample_records(
            records, count=100, seed=17, stream="text",
        )
        reversed_input = exporter.sample_records(
            list(reversed(records)), count=100, seed=17, stream="text",
        )
        self.assertEqual([row["id"] for row in first], [row["id"] for row in reversed_input])
        self.assertEqual(len({row["id"] for row in first}), 100)

    def test_sampling_validates_count_range_and_available_records(self):
        records = [{"id": str(index)} for index in range(99)]
        with self.assertRaises(ValueError):
            exporter.sample_records(records, count=100, seed=1, stream="image")

    def test_streams_match_ir_tbpr_and_fused_task_roles(self):
        class FakeAPI:
            @staticmethod
            def _normalise_id(value):
                return str(value)

            @staticmethod
            def _plain_text(value):
                return str(value)

            @staticmethod
            def build_dataset(args):
                return args

        by_kind = {
            "image": [{"id": "i", "image": "/i.jpg", "text": ""}],
            "text": [{"id": "t", "text": "caption"}],
            "query": [{"id": "q", "text": "query", "image": "/q.jpg"}],
            "corpus": [{"id": "c", "text": "candidate"}],
        }

        def dataset_records(_dataset, _task, kind):
            return by_kind[kind]

        with patch.dict(
            sys.modules,
            {
                "three_stage_retrieval_pipeline_adaptive_views": FakeAPI,
                "qwen_vl_pipeline": SimpleNamespace(dataset_records=dataset_records),
            },
        ):
            for task, expected in (
                ("ir", {"image", "text"}),
                ("tbpr", {"image", "text"}),
                ("t2it", {"query", "corpus"}),
                ("it2t", {"query", "corpus"}),
            ):
                with self.subTest(task=task):
                    streams = exporter.load_streams(
                        SimpleNamespace(dataset_name="flickr", query_type="image"),
                        task,
                    )
                    self.assertEqual(set(streams), expected)

    def test_encode_records_uses_ordinary_eol_and_one_topk_per_view(self):
        selection = {
            "selected": [
                {"label": "A", "aspect": "first"},
                {"label": "B", "aspect": "second"},
            ],
        }
        ordinary = torch.tensor([[1.0, 5.0, 2.0, 0.0, -1.0]])
        packed = [torch.tensor([
            [9.0, 9.0, 9.0, 9.0, 9.0],
            [4.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 2.0, 0.0, 0.0],
        ])]
        actual = exporter.encode_top_token_records(
            records=[{"id": "r", "text": "candidate"}],
            stream="corpus",
            ordinary_logits=ordinary,
            packed_logits=packed,
            selection=selection,
            tokenizer=FakeTokenizer(),
            k1=2,
            k2=1,
        )
        self.assertEqual(actual[0]["ordinary_eol"]["top_tokens"][0]["token_id"], 1)
        self.assertEqual(
            [view["label"] for view in actual[0]["view_tokens"]],
            ["A", "B"],
        )
        self.assertEqual(
            [view["top_tokens"][0]["token_id"] for view in actual[0]["view_tokens"]],
            [0, 1],
        )
        self.assertEqual(actual[0]["modality"], "text")


class OutputTests(unittest.TestCase):
    def test_output_path_separates_models_and_datasets(self):
        selection = {"views_fingerprint": "a" * 64}
        common = dict(
            output_root=Path("out"),
            split="test",
            view_mode="all",
            selection=selection,
            k1=3,
            k2=5,
            sample_count=100,
            seed=7,
        )
        first = exporter.output_path(
            model_path=Path("/models/model-a"), dataset="coco", **common,
        )
        second = exporter.output_path(
            model_path=Path("/models/model-b"), dataset="coco", **common,
        )
        third = exporter.output_path(
            model_path=Path("/models/model-a"), dataset="flickr", **common,
        )
        self.assertTrue(any(part.startswith("model-a-") for part in first.parts))
        self.assertIn("coco", first.parts)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertIn("k1_3-k2_5-n100-seed7", first.name)

    def test_atomic_json_write_is_valid_and_replaces_existing_file(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "tokens.json"
            exporter.write_json_atomic(path, {"version": 1})
            exporter.write_json_atomic(path, {"version": 2})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"version": 2})
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_cli_enforces_diagnostic_sample_range_and_positive_k(self):
        base = [
            "--dataset-name", "coco",
            "--data-root", "data",
            "--model-name-or-path", "model",
        ]
        args = exporter.parse_args(base + ["--sample-count", "150"])
        self.assertEqual(args.sample_count, 150)
        self.assertEqual(args.retrieval_model_name_or_path, Path("model"))
        for extra in (["--sample-count", "99"], ["--sample-count", "201"], ["--k1", "0"]):
            with self.subTest(extra=extra), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    exporter.parse_args(base + extra)

    def test_run_writes_selected_view_export_without_loading_weights(self):
        import adaptive_view_encoding
        import adaptive_views
        import three_stage_retrieval_pipeline_multiview as multiview

        selection = {
            "selected": [
                {"label": "A", "aspect": "first"},
                {"label": "B", "aspect": "second"},
            ],
            "views_fingerprint": "b" * 64,
        }

        class FakeAspect:
            def __init__(self, *_args):
                self.selected = selection["selected"]

            def _forward_packed(self, batch):
                return [torch.zeros((3, 5)) for _ in batch], None

        streams = {
            "image": [
                {"id": f"i{index}", "image": f"/i{index}.jpg", "text": ""}
                for index in range(120)
            ],
            "text": [
                {"id": f"t{index}", "text": f"caption {index}"}
                for index in range(120)
            ],
        }
        with TemporaryDirectory() as temporary:
            args = exporter.parse_args([
                "--dataset-name", "coco",
                "--data-root", temporary,
                "--model-name-or-path", str(Path(temporary) / "model"),
                "--output-root", str(Path(temporary) / "out"),
                "--view-mode", "selected",
                "--sample-count", "100",
                "--k1", "2",
                "--k2", "3",
                "--device", "cpu",
            ])
            with (
                patch.object(multiview, "load_encoder", return_value=(
                    SimpleNamespace(config=SimpleNamespace()), SimpleNamespace(
                        tokenizer=FakeTokenizer(),
                    ), "llava_mistral",
                )),
                patch.object(adaptive_views, "model_identity", return_value={"family": "llava_mistral"}),
                patch.object(exporter, "resolve_selection", return_value=selection),
                patch.object(exporter, "load_streams", return_value=streams),
                patch.object(
                    exporter,
                    "ordinary_eol_logits",
                    side_effect=lambda _model, _processor, _family, batch, **_kwargs:
                        torch.zeros((len(batch), 5)),
                ),
                patch.object(adaptive_view_encoding, "AdaptiveEncoder", FakeAspect),
            ):
                path = exporter.run(args)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["view_mode"], "selected")
            self.assertEqual(len(payload["records"]), 200)
            self.assertEqual(payload["sampling"]["streams"]["image"]["count"], 100)
            self.assertEqual(payload["sampling"]["streams"]["text"]["count"], 100)
            self.assertEqual(len(payload["records"][0]["view_tokens"]), 2)
            self.assertEqual(
                len(payload["records"][0]["ordinary_eol"]["top_tokens"]),
                3,
            )


if __name__ == "__main__":
    unittest.main()
