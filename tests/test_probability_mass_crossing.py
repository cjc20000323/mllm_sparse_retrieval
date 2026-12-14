from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

probability_mass = import_module("adaptive_view_probability_mass")
multiview = import_module("three_stage_retrieval_pipeline_multiview")


POOL = [
    {"label": "A", "aspect": "first"},
    {"label": "B", "aspect": "second"},
    {"label": "C", "aspect": "third"},
    {"label": "D", "aspect": "fourth"},
]
SCORES = [0.45, 0.25, 0.20, 0.10]


class CrossingViewSelectionTests(unittest.TestCase):
    def test_default_rule_remains_stop_before_crossing_view(self):
        chosen, ranking, cumulative = probability_mass.select(
            POOL, SCORES, threshold=0.8,
        )
        self.assertEqual([row["label"] for row in chosen], ["A", "B"])
        self.assertAlmostEqual(cumulative, 0.7)
        self.assertFalse(ranking[2]["selected"])
        self.assertAlmostEqual(ranking[2]["cumulative_probability"], 0.9)

    def test_include_crossing_retains_exactly_the_crossing_view(self):
        chosen, ranking, cumulative = probability_mass.select(
            POOL,
            SCORES,
            threshold=0.8,
            include_crossing=True,
        )
        self.assertEqual([row["label"] for row in chosen], ["A", "B", "C"])
        self.assertAlmostEqual(cumulative, 0.9)
        self.assertTrue(ranking[2]["selected"])
        self.assertFalse(ranking[3]["selected"])

    def test_enabled_and_disabled_configurations_have_distinct_fingerprints(self):
        disabled = probability_mass.configuration(0.9, False)
        enabled = probability_mass.configuration(0.9, True)
        self.assertEqual(
            disabled,
            {
                "strategy": "cumulative_probability",
                "version": 2,
                "threshold": 0.9,
                "comparison": "le",
                "tolerance": probability_mass.TOLERANCE,
                "minimum_selected_count": 1,
            },
        )
        self.assertEqual(enabled["version"], 3)
        self.assertTrue(enabled["include_crossing"])
        self.assertNotEqual(disabled, enabled)

    def test_pipeline_cli_exposes_crossing_switch(self):
        base = [
            "encode",
            "--dataset-name", "flickr",
            "--query-type", "image",
            "--data-root", "data",
            "--retrieval-model-name-or-path", "model",
        ]
        disabled = multiview.arguments(base)
        enabled = multiview.arguments([
            *base,
            "--view-probability-mass-include-crossing",
        ])
        self.assertFalse(disabled.view_probability_mass_include_crossing)
        self.assertTrue(enabled.view_probability_mass_include_crossing)
        self.assertNotEqual(
            multiview.multi_scorer_configuration(disabled),
            multiview.multi_scorer_configuration(enabled),
        )

    def test_shell_propagates_crossing_switch(self):
        script = (
            ROOT / "scripts" / "three_stage_retrieval_pipeline_multiview.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'VIEW_PROBABILITY_MASS_INCLUDE_CROSSING='
            '"${VIEW_PROBABILITY_MASS_INCLUDE_CROSSING:-false}"',
            script,
        )
        self.assertIn(
            "probability_mass_rule_args+=(--view-probability-mass-include-crossing)",
            script,
        )


if __name__ == "__main__":
    unittest.main()
