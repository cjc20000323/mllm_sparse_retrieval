from __future__ import annotations

import csv
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_remuq_multiview_candidate_frequency.py"
SPEC = importlib.util.spec_from_file_location(
    "analyze_remuq_multiview_candidate_frequency",
    SCRIPT,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
analysis = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analysis
SPEC.loader.exec_module(analysis)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_result_dir(root: Path) -> Path:
    result = root / "remuq" / "test" / "run"
    write_json(
        result / "pipeline_metadata.json",
        {
            "dataset": "remuq",
            "split": "test",
            "retrieval_order": "mean_first",
            "stage1_depth": 2,
            "stage2_depth": 2,
        },
    )
    write_json(
        result / "stage1_run.json",
        {
            "q1": {"a": 2.0, "b": 1.0},
            "q2": {"a": 2.0, "c": 1.0},
        },
    )
    write_json(
        result / "stage2_run.json",
        {
            "run": {
                "q1": {"a": 3.0},
                "q2": {"a": 3.0, "b": 2.0},
            }
        },
    )
    return result


class CandidateFrequencyAnalysisTests(unittest.TestCase):
    def test_both_stages_outputs_and_averages(self):
        with TemporaryDirectory() as directory:
            result = make_result_dir(Path(directory))
            output = result / "analysis"
            manifest = analysis.write_outputs(
                result,
                output,
                ["stage1", "stage2"],
                json.loads(
                    (result / "pipeline_metadata.json").read_text(
                        encoding="utf-8"
                    )
                ),
                overwrite=False,
            )

            stage1 = manifest["stage_summaries"]["stage1"]
            stage2 = manifest["stage_summaries"]["stage2"]
            self.assertEqual(stage1["query_count"], 2)
            self.assertEqual(stage1["total_candidate_occurrences"], 4)
            self.assertEqual(stage1["distinct_candidate_count"], 3)
            self.assertAlmostEqual(
                stage1["average_occurrences_per_observed_candidate"],
                4 / 3,
            )
            self.assertEqual(stage2["total_candidate_occurrences"], 3)
            self.assertEqual(stage2["distinct_candidate_count"], 2)
            self.assertAlmostEqual(
                stage2["average_occurrences_per_observed_candidate"],
                1.5,
            )

            with (output / "stage1_candidate_counts.csv").open(
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                [
                    (row["candidate_id"], int(row["occurrence_count"]))
                    for row in rows
                ],
                [("a", 2), ("b", 1), ("c", 1)],
            )

            comparison = json.loads(
                (output / "stage_comparison.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(comparison["intersection_count"], 2)
            self.assertEqual(comparison["union_count"], 3)
            self.assertAlmostEqual(comparison["jaccard_similarity"], 2 / 3)
            self.assertTrue(
                (output / "combined_candidate_counts.csv").is_file()
            )
            self.assertTrue((output / "analysis_manifest.json").is_file())

    def test_single_stage_skips_stage_comparison(self):
        with TemporaryDirectory() as directory:
            result = make_result_dir(Path(directory))
            output = result / "stage1_only"
            manifest = analysis.write_outputs(
                result,
                output,
                ["stage1"],
                {},
                overwrite=False,
            )
            self.assertEqual(list(manifest["stage_summaries"]), ["stage1"])
            self.assertIsNone(manifest["stage_comparison"])
            self.assertFalse((output / "stage_comparison.json").exists())

    def test_duplicate_candidate_in_query_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_json(
                path,
                [
                    {"qid": "q1", "docid": "a"},
                    {"qid": "q1", "docid": "a"},
                ],
            )
            with self.assertRaisesRegex(
                analysis.AnalysisError,
                "duplicate candidates",
            ):
                analysis.read_run(path)

    def test_missing_stage_and_wrong_dataset_fail(self):
        with TemporaryDirectory() as directory:
            result = make_result_dir(Path(directory))
            (result / "stage2_run.json").unlink()
            with self.assertRaisesRegex(
                analysis.AnalysisError,
                "Missing stage2",
            ):
                analysis.write_outputs(
                    result,
                    result / "analysis",
                    ["stage1", "stage2"],
                    {},
                    overwrite=False,
                )
            write_json(
                result / "pipeline_metadata.json",
                {"dataset": "flickr"},
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = analysis.main([
                    "--result-dir",
                    str(result),
                    "--stages",
                    "stage1",
                ])
            self.assertEqual(code, 2)
            self.assertIn("Expected a remuq result", stdout.getvalue())

    def test_overwrite_requires_previous_analysis_directory(self):
        with TemporaryDirectory() as directory:
            result = make_result_dir(Path(directory))
            unrelated = result / "unrelated"
            unrelated.mkdir()
            with self.assertRaisesRegex(
                analysis.AnalysisError,
                "Refusing to overwrite",
            ):
                analysis.write_outputs(
                    result,
                    unrelated,
                    ["stage1"],
                    {},
                    overwrite=True,
                )

    def test_default_output_is_inside_result_directory(self):
        with TemporaryDirectory() as directory:
            result = Path(directory) / "result"
            args = analysis.parse_args(["--result-dir", str(result)])
            self.assertEqual(
                args.output_dir,
                result / "candidate_frequency_analysis",
            )
            self.assertEqual(args.stages, ["stage1", "stage2"])


if __name__ == "__main__":
    unittest.main()
