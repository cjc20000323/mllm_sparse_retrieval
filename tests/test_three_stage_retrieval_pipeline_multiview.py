from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pipeline = importlib.import_module("three_stage_retrieval_pipeline_multiview")


class _DistributedContext:
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.local_rank = rank
        self.world_size = world_size

    @property
    def is_distributed(self):
        return self.world_size > 1

    @property
    def is_main(self):
        return self.rank == 0


def _gloo_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    context = _DistributedContext(rank, world_size)
    try:
        shared = pipeline._main_process_result(context, lambda: {"ready": True})
        assert shared == {"ready": True}
        assert pipeline._collective_local_result(context, lambda: rank) == rank
        assert pipeline._max_stage_seconds(rank + 1, context) == world_size
        try:
            pipeline._collective_local_result(
                context,
                lambda: (_ for _ in ()).throw(ValueError("expected failure")),
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("Distributed local failure was not propagated")
    finally:
        dist.destroy_process_group()


class ViewSelectionModeTests(unittest.TestCase):
    def arguments(self, *extra: str):
        return pipeline.arguments([
            "--dataset-name", "CUHK-PEDES",
            "--data-root", str(ROOT),
            "--retrieval-model-name-or-path", str(ROOT / "checkpoint"),
            "--stop-after-stage2",
            *extra,
        ])

    def test_probability_mass_is_the_default_mode(self):
        self.assertEqual(self.arguments().view_selection_mode, "probability_mass")

    def test_all_mode_can_be_selected(self):
        self.assertEqual(
            self.arguments("--view-selection-mode", "all").view_selection_mode,
            "all",
        )

    def test_all_mode_requires_hierarchical_views(self):
        with self.assertRaises(SystemExit):
            self.arguments("--view-selection-mode", "all", "--no-use-hierarchical-views")

    def test_all_view_selection_contains_a_to_j(self):
        selection = pipeline.all_hierarchical_views_selection()

        self.assertEqual(selection["selection_strategy"], pipeline.ALL_VIEWS_STRATEGY)
        self.assertEqual(selection["selection_modality"], "both")
        self.assertEqual(selection["view_pool_mode"], "hierarchical_v1")
        self.assertEqual(selection["selected_count"], 10)
        self.assertEqual([row["label"] for row in selection["selected"]], list("ABCDEFGHIJ"))
        self.assertEqual(len(selection["views_fingerprint"]), 64)

    def test_all_mode_selection_bypasses_probability_model(self):
        selection = pipeline.select_views(
            SimpleNamespace(view_selection_mode="all"),
            None,
            None,
            None,
            prepare=False,
        )
        self.assertEqual(selection["selected_count"], 10)

    def test_deepspeed_local_rank_aliases_are_accepted(self):
        self.assertEqual(self.arguments("--local_rank", "1").local_rank, 1)
        self.assertEqual(self.arguments("--local-rank=2").local_rank, 2)

    def test_query_shards_are_disjoint_and_deterministic(self):
        queries = [{"id": str(index)} for index in range(7)]
        contexts = [
            SimpleNamespace(rank=rank, world_size=3)
            for rank in range(3)
        ]
        shards = [pipeline._query_shard(queries, context) for context in contexts]

        self.assertEqual([[row["id"] for row in shard] for shard in shards],
                         [["0", "3", "6"], ["1", "4"], ["2", "5"]])
        self.assertEqual(
            {row["id"] for shard in shards for row in shard},
            {row["id"] for row in queries},
        )

    def test_single_rank_helpers_preserve_direct_execution(self):
        context = SimpleNamespace(is_distributed=False)
        self.assertEqual(pipeline._main_process_result(context, lambda: 7), 7)
        self.assertEqual(pipeline._collective_local_result(context, lambda: 8), 8)

    @unittest.skipIf(os.name == "nt", "Gloo hostname device backend is unavailable on Windows")
    def test_two_rank_collectives_synchronize_results_and_failures(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as temporary:
            mp.spawn(
                _gloo_worker,
                args=(2, str(Path(temporary) / "gloo-init")),
                nprocs=2,
                join=True,
            )


class BatchSchedulingTests(unittest.TestCase):
    def environment(self, **overrides):
        values = {
            "GPUS": "4",
            "NUM_NODES": "1",
            "MASTER_PORT": "29501",
            "DEEPSPEED_BIN": sys.executable,
        }
        values.update(overrides)
        return values

    def test_single_gpu_batch_worker_uses_python_directly(self):
        command = pipeline.batch_worker_command(
            self.environment(GPUS="1"),
            ["search", "--dataset-name", "flickr"],
        )
        self.assertEqual(command[:2], [sys.executable, "-B"])
        self.assertEqual(command[-2:], ["--dataset-name", "flickr"])

    def test_multi_gpu_batch_worker_uses_all_gpus_with_deepspeed(self):
        command = pipeline.batch_worker_command(
            self.environment(),
            ["search", "--dataset-name", "flickr"],
        )
        self.assertEqual(command[0], sys.executable)
        self.assertIn("--num_gpus=4", command)
        self.assertIn("--num_nodes=1", command)
        self.assertIn("--master_port=29501", command)

    def test_invalid_batch_gpu_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            pipeline.batch_worker_command(self.environment(GPUS="0"), ["search"])
        with self.assertRaisesRegex(ValueError, "MASTER_PORT"):
            pipeline.batch_worker_command(
                self.environment(MASTER_PORT="70000"),
                ["search"],
            )


class CorpusShardTests(unittest.TestCase):
    def test_contiguous_record_shards_cover_the_full_corpus_in_order(self):
        records = [{"id": str(index)} for index in range(8)]
        shards = [
            pipeline.record_shard(records, rank, 3)[0]
            for rank in range(3)
        ]
        self.assertEqual(
            [record["id"] for shard in shards for record in shard],
            [str(index) for index in range(8)],
        )
        self.assertEqual([len(shard) for shard in shards], [2, 3, 3])

    def test_stage2_shards_are_merged_in_corpus_order(self):
        records = [{"id": str(index)} for index in range(5)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "views_rank0000.npy", np.asarray([[[0]], [[1]]], dtype=np.float16))
            np.save(root / "views_rank0001.npy", np.asarray([[[2]], [[3]], [[4]]], dtype=np.float16))
            pipeline.finalize_stage2(
                root, records, dimension=1, pooled=False, view_count=1, world=2,
            )
            merged = np.load(root / "views.npy", allow_pickle=False)
            ids = json.loads((root / "ids.json").read_text(encoding="utf-8"))
            self.assertEqual(merged.tolist(), [[[0]], [[1]], [[2]], [[3]], [[4]]])
            self.assertEqual(ids, [record["id"] for record in records])

    def test_stage1_raw_shards_are_merged_in_corpus_order(self):
        records = [{"id": str(index)} for index in range(5)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "whole_raw_rank0000.npy", np.asarray([[0], [1]], dtype=np.float32))
            np.save(root / "whole_raw_rank0001.npy", np.asarray([[2], [3], [4]], dtype=np.float32))
            pipeline.finalize_stage1(
                root, records, dimension=1, keep_raw=True, sparse=False, world=2,
            )
            merged = np.load(root / "whole_raw.npy", allow_pickle=False)
            self.assertEqual(merged.tolist(), [[0], [1], [2], [3], [4]])
            self.assertEqual(
                json.loads((root / "ids.json").read_text(encoding="utf-8")),
                [record["id"] for record in records],
            )

    def test_sparse_stage1_shards_share_one_collection_directory(self):
        records = [{"id": str(index)} for index in range(5)]
        encoder = SimpleNamespace(
            sparse=True,
            args=SimpleNamespace(retrieval_batch_size=2),
            encode=lambda batch: [[float(record["id"])] for record in batch],
        )
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for rank in range(2):
                shard, _, _ = pipeline.record_shard(records, rank, 2)
                pipeline.build_stage1(root, encoder, shard, 1, rank=rank, world=2)
            pipeline.finalize_stage1(root, records, 1, sparse=True, world=2)
            merged = root / "collection" / "corpus_0.jsonl"
            rows = [json.loads(line) for line in merged.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["id"] for row in rows], [record["id"] for record in records])
            self.assertEqual(list((root / "collection").glob("corpus_*.jsonl")), [merged])


if __name__ == "__main__":
    unittest.main()
