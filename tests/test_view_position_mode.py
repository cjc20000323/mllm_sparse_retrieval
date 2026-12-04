from __future__ import annotations

import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from view_position_mode import (  # noqa: E402
    llava_family_from_path,
    normalize_view_position_mode,
    restart_span_positions,
)
from adaptive_sparse_index_batch import check_artifact, expected_artifact_leaf  # noqa: E402
from adaptive_views import digest  # noqa: E402


class ViewPositionModeTests(unittest.TestCase):
    def test_default_and_restart_values(self):
        self.assertEqual(normalize_view_position_mode(None), "default")
        self.assertEqual(normalize_view_position_mode("RESTART_PER_VIEW"), "restart_per_view")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_view_position_mode("invalid")

    def test_llava_paths_are_recognized(self):
        self.assertEqual(
            llava_family_from_path("checkpoints/llava-hf-llama3-llava-next-8b-hf"),
            "llava_llama",
        )
        self.assertEqual(
            llava_family_from_path("checkpoints/llava-hf-llava-v1.6-mistral-7b-hf"),
            "llava_mistral",
        )
        self.assertIsNone(llava_family_from_path("checkpoints/Qwen2.5-VL-7B-Instruct"))

    def test_each_view_restarts_at_the_first_span_origin(self):
        positions = torch.arange(8).reshape(1, 8)
        restart_span_positions(positions, [[(2, 5), (5, 8)]])
        self.assertEqual(positions.tolist(), [[0, 1, 2, 3, 4, 2, 3, 4]])

    def test_left_padding_stays_zero(self):
        positions = torch.tensor([[9, 9, 0, 1, 2, 3, 0, 1, 2]])
        restart_span_positions(positions, [[(2, 6), (6, 9)]])
        self.assertEqual(positions.tolist(), [[9, 9, 0, 1, 2, 3, 0, 1, 2]])

    def test_span_row_count_is_checked(self):
        with self.assertRaises(ValueError):
            restart_span_positions(torch.zeros(1, 4, dtype=torch.long), [])


class ExpectedArtifactLeafTests(unittest.TestCase):
    fingerprint = "a" * 64

    def configuration(self, **overrides):
        value = {
            "views_fingerprint": self.fingerprint,
            "model": {"family": "llava_mistral"},
        }
        value.update(overrides)
        return value

    def test_default_does_not_add_view_position_suffix(self):
        self.assertEqual(
            expected_artifact_leaf(self.configuration(view_position_mode="default")),
            self.fingerprint[:16],
        )

    def test_restart_adds_suffix_after_view_prompt_type(self):
        self.assertEqual(
            expected_artifact_leaf(self.configuration(
                view_position_mode="restart_per_view",
                view_prompt_type="tbpr_prompt_5",
            )),
            self.fingerprint[:16] + "_tbpr_prompt_5_viewpos_restart",
        )

    def test_restart_rejects_non_llava_family(self):
        with self.assertRaises(ValueError):
            expected_artifact_leaf(self.configuration(
                view_position_mode="restart_per_view",
                model={"family": "qwen2_5_vl"},
            ))

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            expected_artifact_leaf(self.configuration(view_position_mode="invalid"))

    def test_check_artifact_accepts_restart_directory(self):
        configuration = self.configuration(
            view_position_mode="restart_per_view",
            view_prompt_type="tbpr_prompt_5",
            model={"family": "llava_mistral"},
        )
        manifest = {
            "fingerprint": digest(configuration),
            "configuration": configuration,
        }
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / (
                self.fingerprint[:16] + "_tbpr_prompt_5_viewpos_restart"
            )
            root.mkdir()
            with (
                patch("adaptive_view_shuffle.validate"),
                patch("adaptive_view_shuffle.mark_path", side_effect=lambda path, *args, **kwargs: path),
                patch("dense_representation.validate_artifact"),
                patch("stc_sparse.validate_bundle"),
                patch("lens_sparse.validate_bundle"),
                patch("adaptive_sparse_index_batch.validate_index_selection"),
                patch("adaptive_sparse_index_batch.collection_plan"),
                patch("adaptive_sparse_index_batch.canonical_index", return_value=None),
            ):
                check_artifact(root, manifest, configuration)


if __name__ == "__main__":
    unittest.main()
