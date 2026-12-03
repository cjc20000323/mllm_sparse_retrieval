from __future__ import annotations

import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
