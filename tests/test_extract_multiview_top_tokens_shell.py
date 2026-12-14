from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExtractTopTokensShellTests(unittest.TestCase):
    def setUp(self):
        self.script = (
            ROOT / "scripts" / "extract_multiview_top_tokens.sh"
        ).read_text(encoding="utf-8")

    def test_defaults_match_server_layout_and_diagnostic_limits(self):
        for expected in (
            "set -euo pipefail",
            'PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/mllm_retrieval/bin/python}"',
            'DATA_ROOT="${DATA_ROOT:-/root/gpufree-share}"',
            'DATASETS="${DATASETS:-coco}"',
            'VIEW_MODE="${VIEW_MODE:-all}"',
            'SAMPLE_COUNT="${SAMPLE_COUNT:-200}"',
            'SAMPLE_SEED="${SAMPLE_SEED:-42}"',
            'K1="${K1:-30}"',
            'K2="${K2:-30}"',
            'MODEL_PATHS="${MODEL_PATHS:-/root/gpufree-share/checkpoints/llava-hf-llava-v1.6-mistral-7b-hf}"',
        ):
            self.assertIn(expected, self.script)

    def test_singular_selectors_take_precedence_and_lists_are_expanded(self):
        self.assertIn('DATASET="${DATASET-}"', self.script)
        self.assertIn('MODEL_PATH="${MODEL_PATH-}"', self.script)
        self.assertIn('if [[ -n "$DATASET" ]]; then', self.script)
        self.assertIn('dataset_values=("$DATASET")', self.script)
        self.assertIn('read -r -a dataset_values <<< "$DATASETS"', self.script)
        self.assertIn('if [[ -n "$MODEL_PATH" ]]; then', self.script)
        self.assertIn('model_values=("$MODEL_PATH")', self.script)
        self.assertIn('read -r -a model_values <<< "$MODEL_PATHS"', self.script)
        self.assertIn('for model in "${model_values[@]}"', self.script)
        self.assertIn('for dataset in "${dataset_values[@]}"', self.script)

    def test_selected_mode_builds_selection_arguments_only_when_requested(self):
        self.assertIn('if [[ "$VIEW_MODE" == selected ]]; then', self.script)
        self.assertIn('selection_args+=(--selection-file "$SELECTION_FILE")', self.script)
        self.assertIn('--view-selection-sampling-policy "$VIEW_SELECTION_SAMPLING_POLICY"', self.script)
        self.assertIn('selection_args+=(--view-selection-pmi)', self.script)
        self.assertIn('selection_args+=(--no-view-selection-pmi)', self.script)
        self.assertIn('selection_args+=(--use-hierarchical-views)', self.script)
        self.assertIn('selection_args+=(--no-use-hierarchical-views)', self.script)

    def test_python_invocation_uses_argument_arrays_and_forwards_overrides(self):
        for expected in (
            '"$PYTHON_BIN" -B src/extract_multiview_top_tokens.py',
            '--dataset-name "$dataset"',
            '--model-name-or-path "$model"',
            '"${common_args[@]}"',
            '"${selection_args[@]}"',
            '"$@"',
        ):
            self.assertIn(expected, self.script)

    def test_invalid_counts_modes_and_bool_values_are_rejected_before_python(self):
        for expected in (
            "SAMPLE_COUNT must be between 100 and 200",
            "VIEW_MODE must be all or selected",
            "must be true or false",
            "VIEW_MODE=all requires USE_HIERARCHICAL_VIEWS=true",
            "Unsupported dataset:",
            "Model directory does not exist:",
        ):
            self.assertIn(expected, self.script)


if __name__ == "__main__":
    unittest.main()
