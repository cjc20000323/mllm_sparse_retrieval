from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rerank_prior_cache import (
    DetailedPriorScore,
    aggregate_prior_log_probabilities,
    load_or_build_prior_cache,
    save_detailed_prior_snapshot,
)


class LocalCollectives:
    rank = 0
    world_size = 1

    def gather(self, value):
        return [value]

    def broadcast(self, value):
        return value


def metadata(example_count=3):
    return {
        "version": 2,
        "scoring": "dataset_image_mean_token_probability_nll_v1",
        "model": {"path": "fixture-model"},
        "dataset": "fixture",
        "split": "test",
        "task_type": "ir",
        "query_type": "image",
        "example_count": example_count,
    }


def details():
    return [
        DetailedPriorScore(
            mean_nll=aggregate_prior_log_probabilities(
                np.asarray([[-0.2, -1.0], [-0.8, -0.4], [-1.5, -0.7]], dtype=np.float32)
            )[0],
            example_mean_nll=(0.6, 0.6, 1.1),
            token_log_probabilities=np.asarray(
                [[-0.2, -1.0], [-0.8, -0.4], [-1.5, -0.7]], dtype=np.float32
            ),
        ),
        DetailedPriorScore(
            mean_nll=aggregate_prior_log_probabilities(
                np.asarray([[-2.0], [-1.0], [-0.5]], dtype=np.float32)
            )[0],
            example_mean_nll=(2.0, 1.0, 0.5),
            token_log_probabilities=np.asarray(
                [[-2.0], [-1.0], [-0.5]], dtype=np.float32
            ),
        ),
    ]


class PerExamplePriorTests(unittest.TestCase):
    def test_probability_space_aggregation_is_not_arithmetic_mean(self):
        values = np.asarray(
            [[-0.1, -3.0], [-4.0, -0.2]], dtype=np.float32
        )
        full, per_example = aggregate_prior_log_probabilities(values, 2)
        single, _ = aggregate_prior_log_probabilities(values, 1)
        expected = -(
            np.log((np.exp(-0.1) + np.exp(-4.0)) / 2)
            + np.log((np.exp(-3.0) + np.exp(-0.2)) / 2)
        ) / 2
        self.assertAlmostEqual(float(per_example.mean()), 1.825, places=6)
        self.assertAlmostEqual(full, float(expected), places=6)
        self.assertNotAlmostEqual(full, float(per_example.mean()), places=2)
        self.assertAlmostEqual(single, 1.55, places=6)

    def test_detailed_cache_roundtrip_and_prefix_reuse(self):
        candidates = [("k1", "first caption"), ("k2", "second caption")]
        values = details()
        calls = []

        def score_batch(batch):
            calls.append([key for key, _ in batch])
            return values[:len(batch)]

        with tempfile.TemporaryDirectory() as temporary:
            full_scores, report = load_or_build_prior_cache(
                metadata(),
                candidates,
                score_batch,
                2,
                cache_dir=temporary,
                collectives=LocalCollectives(),
                detailed_prior=True,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(set(full_scores), {"k1", "k2"})
            cached = json.loads(Path(report["cache_path"]).read_text())
            self.assertEqual(len(cached["entries"]), 2)
            self.assertEqual(len(cached["entries"][0]["example_mean_nll"]), 3)
            self.assertEqual(
                cached["metadata"]["per_example_prior"]["example_count"], 3
            )
            sidecar = Path(report["detail_file"])
            self.assertTrue(sidecar.is_file())
            with np.load(sidecar, allow_pickle=False) as payload:
                self.assertEqual(payload["example_mean_nll"].shape, (2, 3))
                self.assertEqual(payload["candidate_offsets"][-1], payload["flat_token_log_probabilities"].size)

            prefix_scores, prefix_report = load_or_build_prior_cache(
                metadata(),
                candidates,
                lambda _: self.fail("prefix cache should not call the model"),
                2,
                cache_dir=temporary,
                collectives=LocalCollectives(),
                detailed_prior=True,
                average_examples=2,
            )
            self.assertTrue(prefix_report["cache_hit"])
            self.assertEqual(len(calls), 1)
            expected = aggregate_prior_log_probabilities(
                values[0].token_log_probabilities, 2
            )[0]
            self.assertAlmostEqual(prefix_scores["k1"], expected, places=6)
            self.assertEqual(prefix_report["average_example_count"], 2)

    def test_online_snapshot_contains_per_example_scalars(self):
        with tempfile.TemporaryDirectory() as temporary:
            entries = [
                {
                    "key": "k1",
                    "candidate_id": "doc-1",
                    "text_sha256": "0" * 64,
                    "mean_nll": float(details()[0].mean_nll),
                    "example_mean_nll": list(details()[0].example_mean_nll),
                }
            ]
            report = save_detailed_prior_snapshot(
                temporary,
                entries,
                details()[:1],
                {"execution": "online"},
            )
            self.assertEqual(report["candidate_count"], 1)
            manifest = json.loads(Path(report["manifest"]).read_text())
            self.assertEqual(len(manifest["entries"][0]["example_mean_nll"]), 3)
            self.assertEqual(manifest["detail_file"], "per_example.npz")


if __name__ == "__main__":
    unittest.main()
