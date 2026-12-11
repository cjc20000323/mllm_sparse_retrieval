from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "unify_image_text_datasets.py"
SPEC = importlib.util.spec_from_file_location(
    "unify_image_text_datasets",
    SCRIPT,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load {SCRIPT}")
unifier = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = unifier
SPEC.loader.exec_module(unifier)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_source(
    root: Path,
    *,
    prefix: str,
    source_url: str,
    include_image_url: bool,
) -> None:
    images = root / "images"
    images.mkdir(parents=True)
    image_path = images / f"{prefix}.png"
    Image.new("RGB", (12, 9), color=(20, 40, 60)).save(image_path)
    record: dict[str, Any] = {
        "uid": f"{prefix}-uid",
        "caption": f"{prefix} caption",
        "image_path": str(image_path.resolve()),
        "sha256": sha256(image_path),
        "bytes": image_path.stat().st_size,
        "width": 12,
        "height": 9,
        "format": "png",
        "source_url": source_url,
    }
    if include_image_url:
        record["image_url"] = source_url
        record["source_caption"] = record["caption"]
        record["source_index"] = 0
    else:
        record["shard"] = 0
        record["shard_record"] = 0
        record["metadata"] = {"uid": record["uid"]}
    (root / "pairs.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps({"complete": True}) + "\n",
        encoding="utf-8",
    )


class UnificationTests(unittest.TestCase):
    def make_sources(self, parent: Path) -> tuple[Path, Path]:
        datacomp = parent / "datacomp"
        laion = parent / "laion"
        create_source(
            datacomp,
            prefix="datacomp",
            source_url="https://example.com/datacomp.png",
            include_image_url=False,
        )
        create_source(
            laion,
            prefix="laion",
            source_url="https://example.com/laion.png?a=1&amp;b=2",
            include_image_url=True,
        )
        return datacomp, laion

    def test_end_to_end_unification_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            datacomp, laion = self.make_sources(parent)
            before = {
                datacomp: unifier.directory_fingerprint(datacomp),
                laion: unifier.directory_fingerprint(laion),
            }
            output = parent / "unified"
            result = unifier.run_unification(SimpleNamespace(
                datacomp_root=datacomp,
                laion_root=laion,
                output_dir=output,
            ))
            self.assertEqual(result["record_count"], 2)
            records = unifier.read_jsonl(output / "data.jsonl")
            self.assertEqual(records[0]["id"], "datacomp:datacomp-uid")
            self.assertEqual(records[1]["image_url"], (
                "https://example.com/laion.png?a=1&b=2"
            ))
            self.assertEqual(records[0]["image"], "images/datacomp_datacomp-uid.png")
            self.assertTrue((output / records[0]["image"]).is_file())
            self.assertTrue((output / records[1]["image"]).is_file())
            self.assertTrue((output / "metadata.json").is_file())
            self.assertTrue((output / "checksums.sha256").is_file())
            for source in (datacomp, laion):
                self.assertEqual(
                    before[source],
                    unifier.directory_fingerprint(source),
                )

    def test_rejects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            datacomp, laion = self.make_sources(parent)
            output = parent / "unified"
            output.mkdir()
            with self.assertRaisesRegex(unifier.UnificationError, "already exists"):
                unifier.run_unification(SimpleNamespace(
                    datacomp_root=datacomp,
                    laion_root=laion,
                    output_dir=output,
                ))

    def test_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            datacomp, laion = self.make_sources(parent)
            pairs = datacomp / "pairs.jsonl"
            record = json.loads(pairs.read_text(encoding="utf-8"))
            record["sha256"] = "0" * 64
            pairs.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(unifier.UnificationError, "hash mismatch"):
                unifier.run_unification(SimpleNamespace(
                    datacomp_root=datacomp,
                    laion_root=laion,
                    output_dir=parent / "unified",
                ))
            self.assertFalse((parent / "unified").exists())

    def test_rejects_image_outside_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            outside = Path(directory) / "outside.png"
            Image.new("RGB", (5, 5)).save(outside)
            with self.assertRaisesRegex(unifier.UnificationError, "escapes"):
                unifier.resolve_source_image(root, str(outside))


if __name__ == "__main__":
    unittest.main()
