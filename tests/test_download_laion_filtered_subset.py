from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_laion_filtered_subset.py"
SPEC = importlib.util.spec_from_file_location(
    "download_laion_filtered_subset",
    SCRIPT,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
downloader = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = downloader
SPEC.loader.exec_module(downloader)


class StreamingJsonTests(unittest.TestCase):
    def test_parses_objects_across_one_byte_chunks(self):
        payload = json.dumps(
            [
                {"caption": "first", "url": "https://example.com/1.jpg"},
                {"caption": "中文 caption", "url": "https://example.com/2.jpg"},
            ],
            ensure_ascii=False,
        ).encode("utf-8")
        chunks = [payload[index:index + 1] for index in range(len(payload))]
        values = list(downloader.iter_json_array_objects(chunks))
        self.assertEqual([value["caption"] for value in values], [
            "first",
            "中文 caption",
        ])

    def test_rejects_unterminated_array(self):
        with self.assertRaisesRegex(ValueError, "terminated"):
            list(downloader.iter_json_array_objects([
                b'[{"caption":"first","url":"https://example.com/1.jpg"}',
            ]))


class CandidateTests(unittest.TestCase):
    def test_decodes_html_entities_and_builds_stable_uid(self):
        value = {
            "caption": "A &amp; B",
            "url": "https://example.com/image.jpg?w=1&amp;amp;h=2",
        }
        first = downloader.normalize_candidate(value, source_index=7)
        second = downloader.normalize_candidate(value, source_index=7)
        self.assertEqual(first.caption, "A & B")
        self.assertEqual(first.url, "https://example.com/image.jpg?w=1&h=2")
        self.assertEqual(first.uid, second.uid)
        self.assertEqual(len(first.uid), 64)

    def test_rejects_non_http_url(self):
        with self.assertRaisesRegex(downloader.CandidateError, "HTTP"):
            downloader.normalize_candidate(
                {"caption": "caption", "url": "file:///tmp/image.jpg"},
                source_index=0,
            )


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


if __name__ == "__main__":
    unittest.main()
