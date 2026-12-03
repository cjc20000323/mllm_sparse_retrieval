from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
redraw = importlib.import_module("redraw_prior_bias_from_stats")


class StatsCsvTests(unittest.TestCase):
    def write_case(self, directory: Path, *, duplicate: bool = False, bad_log_likelihood: bool = False):
        csv_path = directory / "model_deadbeefdeadbeef.csv"
        rows = [
            ("candidate-a", 1.25, -1.25 if not bad_log_likelihood else -1.0),
            ("candidate-a" if duplicate else "candidate-b", 2.5, -2.5),
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("candidate_key", "mean_nll", "mean_log_likelihood"))
            writer.writerows(rows)
        summary_path = csv_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps({
            "model": "/checkpoints/model",
            "dataset": "flickr",
            "split": "test",
            "fingerprint": "deadbeefdeadbeef",
            "candidate_count": len(rows),
        }), encoding="utf-8")
        return csv_path

    def test_loads_every_original_row(self):
        with TemporaryDirectory() as temporary:
            path = self.write_case(Path(temporary))
            values, digest, summary = redraw.load_stats_csv(path, 2)
        self.assertEqual(values.tolist(), [-1.25, -2.5])
        self.assertEqual(len(digest), 64)
        self.assertEqual(summary["dataset"], "flickr")

    def test_rejects_duplicate_candidate_keys(self):
        with TemporaryDirectory() as temporary:
            path = self.write_case(Path(temporary), duplicate=True)
            with self.assertRaisesRegex(ValueError, "duplicate candidate_key"):
                redraw.load_stats_csv(path, 2)

    def test_rejects_inconsistent_log_likelihood(self):
        with TemporaryDirectory() as temporary:
            path = self.write_case(Path(temporary), bad_log_likelihood=True)
            with self.assertRaisesRegex(ValueError, "differs from -mean_nll"):
                redraw.load_stats_csv(path, 2)

    def test_dispersion_metrics_use_the_full_sample(self):
        metrics = redraw.dispersion_metrics([-1.0, -2.0, -3.0, -4.0])
        self.assertAlmostEqual(metrics["range"], 3.0)
        self.assertAlmostEqual(metrics["std"], 1.118033988749895)
        self.assertAlmostEqual(metrics["iqr"], 1.5)
        self.assertAlmostEqual(metrics["p05"], -3.85)
        self.assertAlmostEqual(metrics["p95"], -1.15)
        self.assertAlmostEqual(metrics["p5_p95_width"], 2.7)
        self.assertIn("Range=3.000", redraw.format_dispersion(metrics))

    def test_location_metrics_distinguish_mean_and_median(self):
        location = redraw.location_metrics([-1.0, -2.0, -3.0, -10.0])
        self.assertAlmostEqual(location["mean"], -4.0)
        self.assertAlmostEqual(location["median"], -2.5)
        summary = redraw.format_summary(
            redraw.dispersion_metrics([-1.0, -2.0, -3.0, -4.0]),
            redraw.location_metrics([-1.0, -2.0, -3.0, -4.0]),
        )
        self.assertIn("Mean=-2.500 | Median=-2.500", summary)


if __name__ == "__main__":
    unittest.main()
