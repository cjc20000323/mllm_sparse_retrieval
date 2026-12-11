from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_datacomp_12m_subset.py"
SPEC = importlib.util.spec_from_file_location(
    "download_datacomp_12m_subset",
    SCRIPT,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
downloader = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = downloader
SPEC.loader.exec_module(downloader)


def add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


class MetadataParsingTests(unittest.TestCase):
    def test_iter_webdataset_records_groups_fields(self):
        stream = io.BytesIO()
        metadata = {
            "uid": "abc123",
            "sha256": "a" * 64,
            "original_width": 10,
            "original_height": 20,
        }
        with tarfile.open(fileobj=stream, mode="w") as archive:
            add_member(
                archive,
                "00000000.url.txt",
                b"https://example.com/image.jpg",
            )
            add_member(archive, "00000000.txt", b"A test caption")
            add_member(
                archive,
                "00000000.json",
                json.dumps(metadata).encode(),
            )
        stream.seek(0)
        records = list(downloader.iter_webdataset_records(stream))
        self.assertEqual(len(records), 1)
        key, fields = records[0]
        self.assertEqual(key, "00000000")
        self.assertEqual(fields["txt"], b"A test caption")

    def test_decode_rejects_non_http_url(self):
        fields = {
            "url.txt": b"file:///tmp/image.jpg",
            "txt": b"caption",
            "json": json.dumps({"uid": "id"}).encode(),
        }
        with self.assertRaisesRegex(downloader.CandidateError, "HTTP"):
            downloader._decode_metadata_record(
                "key",
                fields,
                shard_index=0,
                shard_record_index=0,
            )

    def test_decode_accepts_complete_record(self):
        fields = {
            "url.txt": b"https://example.com/image.jpg",
            "txt": b"caption",
            "json": json.dumps({"uid": "id", "sha256": "b" * 64}).encode(),
        }
        candidate = downloader._decode_metadata_record(
            "key",
            fields,
            shard_index=0,
            shard_record_index=7,
        )
        self.assertEqual(candidate.uid, "id")
        self.assertEqual(candidate.caption, "caption")
        self.assertEqual(candidate.shard_record_index, 7)


class ManifestTests(unittest.TestCase):
    def test_jsonl_round_trip(self):
        records = [
            {"uid": "one", "caption": "first"},
            {"uid": "two", "caption": "中文"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            downloader.atomic_write_jsonl(path, records)
            self.assertEqual(downloader.read_jsonl(path), records)

    def test_safe_uid(self):
        self.assertEqual(downloader.safe_uid("a/b c"), "a_b_c")
        self.assertTrue(downloader.safe_uid("..."))


if __name__ == "__main__":
    unittest.main()
