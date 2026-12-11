from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_infoseek_mbeir_subset.py"
SPEC = importlib.util.spec_from_file_location(
    "download_infoseek_mbeir_subset",
    SCRIPT,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
downloader = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = downloader
SPEC.loader.exec_module(downloader)


_PNG_BUFFER = io.BytesIO()
Image.new("RGB", (2, 2), (255, 0, 0)).save(_PNG_BUFFER, format="PNG")
PNG_BYTES = _PNG_BUFFER.getvalue()


def query(
    qid: str,
    image_id: int,
    pos: list[str],
    neg: list[str],
) -> dict:
    return {
        "qid": qid,
        "query_txt": "Which country does this place belong to?",
        "query_img_path": (
            f"mbeir_images/oven_images/05/oven_{image_id:08d}.png"
        ),
        "query_modality": "image,text",
        "query_src_content": "{}",
        "pos_cand_list": pos,
        "neg_cand_list": neg,
        "task_id": 6,
    }


def candidate(did: str) -> dict:
    prefix = did.split(":", 1)[0]
    return {
        "did": did,
        "txt": f"candidate text {did}",
        "img_path": None,
        "modality": "text",
        "source_pool": "infoseek" if prefix == "6" else "oven",
    }


def make_line_source() -> downloader.LineSource:
    query_lines = [
        json.dumps(query("6:1", 1, ["6:10", "5:5"], ["6:11"])),
        json.dumps(query("6:2", 2, ["6:12"], ["5:5"])),
    ]
    qrels_lines = [
        "6:1 0 6:10 1 6",
        "6:1 0 5:5 1 6",
        "6:2 0 6:12 1 6",
    ]
    instructions = [
        (
            "query_modality\tcand_modality\tdataset_name\tdataset_id\t"
            "prompt_1\tprompt_2\tprompt_3\tprompt_4"
        ),
        "image,text\ttext\tInfoSeek\t6\tOne\tTwo\tThree\tFour",
        "text\timage\tOther\t0\tA\tB\tC\tD",
    ]

    def source(
        url: str,
        statistics: dict,
        _timeout: float,
        _retries: int,
    ):
        if url == downloader.QUERY_URL:
            lines = query_lines
        elif url == downloader.QRELS_URL:
            lines = qrels_lines
        elif url == downloader.INSTRUCTIONS_URL:
            lines = instructions
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        statistics.setdefault("bytes_by_url", {})[url] = sum(
            len(line.encode("utf-8")) + 1 for line in lines
        )
        return iter(lines)

    return source


def image_loader(*, limit, queries, statistics, timeout, retries):
    del timeout, retries
    result = {}
    for query_record in queries[:limit]:
        qid = query_record["qid"]
        original_path = query_record["query_img_path"]
        result[qid] = downloader.QueryImage(
            qid=qid,
            original_path=original_path,
            mirror_path=Path(original_path).name,
            local_relative_path=str(
                downloader.local_image_relative_path(original_path)
            ),
            data=PNG_BYTES,
        )
    statistics["image_loader_calls"] = 1
    return result


def candidate_loader(
    *,
    needed,
    statistics,
    timeout,
    retries,
    omit=None,
):
    del timeout, retries
    result = {
        did: candidate(did)
        for did in needed
        if did != omit
    }
    statistics["candidate_loader_calls"] = 1
    return result


def namespace(
    output: Path,
    *,
    num_queries: int = 2,
    split: str = "test",
) -> SimpleNamespace:
    return SimpleNamespace(
        num_queries=num_queries,
        split=split,
        output_dir=output,
        timeout=30.0,
        retries=1,
    )


class InfoSeekSubsetTests(unittest.TestCase):
    def test_end_to_end_subset_with_images_and_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "subset"
            result = downloader.run_subset(
                namespace(output),
                query_line_source=make_line_source(),
                image_loader=image_loader,
                candidate_loader=candidate_loader,
            )
            self.assertEqual(result["query_count"], 2)
            self.assertEqual(result["candidate_count"], 4)
            self.assertEqual(result["query_image_count"], 2)
            self.assertEqual(result["unique_query_image_file_count"], 2)
            self.assertEqual(result["qrels_count"], 3)
            queries = downloader.read_jsonl(output / "queries.jsonl")
            candidates = downloader.read_jsonl(output / "candidates.jsonl")
            self.assertEqual(len(queries), 2)
            self.assertEqual(len(candidates), 4)
            self.assertEqual(
                queries[0]["positive_candidates"][0]["did"],
                "6:10",
            )
            image_path = output / Path(
                *downloader.PurePosixPath(
                    queries[0]["query_image_file"]
                ).parts
            )
            self.assertEqual(image_path.read_bytes(), PNG_BYTES)
            self.assertTrue((output / "checksums.sha256").is_file())
            downloader.verify_checksums(output)
            self.assertEqual(
                downloader.verify_output(output, expected_queries=2)[
                    "image_count"
                ],
                2,
            )
            self.assertFalse(list(Path(directory).glob("subset.staging-*")))

    def test_missing_candidate_fails_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "subset"

            def missing_candidate_loader(**kwargs):
                return candidate_loader(omit="6:11", **kwargs)

            with self.assertRaisesRegex(downloader.SubsetError, "missing"):
                downloader.run_subset(
                    namespace(output),
                    query_line_source=make_line_source(),
                    image_loader=image_loader,
                    candidate_loader=missing_candidate_loader,
                )
            self.assertFalse(output.exists())
            self.assertFalse(list(Path(directory).glob("subset.staging-*")))

    def test_missing_image_fails_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "subset"

            def missing_image_loader(**kwargs):
                result = image_loader(**kwargs)
                result.pop("6:2")
                return result

            with self.assertRaisesRegex(
                downloader.SubsetError,
                "every selected query",
            ):
                downloader.run_subset(
                    namespace(output),
                    query_line_source=make_line_source(),
                    image_loader=missing_image_loader,
                    candidate_loader=candidate_loader,
                )
            self.assertFalse(output.exists())

    def test_select_queries_rejects_duplicate_qid(self):
        lines = iter([
            json.dumps(query("6:1", 1, ["6:2"], [])),
            json.dumps(query("6:1", 2, ["6:3"], [])),
        ])
        with self.assertRaisesRegex(downloader.SubsetError, "Duplicate"):
            downloader.select_queries(lines, limit=2)

    def test_existing_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "subset"
            output.mkdir()
            with self.assertRaisesRegex(
                downloader.SubsetError,
                "already exists",
            ):
                downloader.run_subset(
                    namespace(output),
                    query_line_source=make_line_source(),
                    image_loader=image_loader,
                    candidate_loader=candidate_loader,
                )

    def test_candidate_row_group_selection(self):
        def group(low: int, high: int):
            stats = SimpleNamespace(
                min=f"6:{low}",
                max=f"6:{high}",
            )
            return SimpleNamespace(
                column=lambda _index: SimpleNamespace(statistics=stats)
            )

        groups = [
            group(1, 999),
            group(1500, 2500),
            group(5000, 6000),
            group(10000, 9999),
        ]
        metadata = SimpleNamespace(
            num_row_groups=len(groups),
            row_group=lambda index: groups[index],
        )
        selected = downloader.selected_candidate_row_groups(
            metadata,
            prefix="6",
            wanted_ids={"6:500", "6:2000", "6:5500"},
        )
        self.assertEqual(selected, [0, 1, 2, 3])
        selected = downloader.selected_candidate_row_groups(
            metadata,
            prefix="6",
            wanted_ids={"6:1200", "6:3000"},
        )
        self.assertEqual(selected, [0, 3])

    def test_unsafe_image_path_is_rejected(self):
        with self.assertRaisesRegex(downloader.SubsetError, "Unsafe"):
            downloader.local_image_relative_path(
                "mbeir_images/../secret.png"
            )

    def test_range_response_must_be_206(self):
        class Response:
            status_code = 200
            headers = {"Content-Length": "100"}
            content = b"x" * 10

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def raise_for_status(self):
                return None

        class Session:
            def head(self, *_args, **_kwargs):
                return Response()

            def get(self, *_args, **_kwargs):
                return Response()

            def close(self):
                return None

        with mock.patch.object(
            downloader,
            "simple_session",
            return_value=Session(),
        ):
            remote = downloader.RemoteParquetFile(
                "https://example.invalid/file.parquet",
                {"bytes_by_url": {}},
                1.0,
                0,
            )
            with self.assertRaisesRegex(
                downloader.SubsetError,
                "Range is not supported",
            ):
                remote.readinto(bytearray(10))

    def test_cli_defaults_to_test_split(self):
        args = downloader.parse_args(["--output-dir", "output"])
        self.assertEqual(args.split, "test")
        self.assertEqual(args.num_queries, 1000)


if __name__ == "__main__":
    unittest.main()
