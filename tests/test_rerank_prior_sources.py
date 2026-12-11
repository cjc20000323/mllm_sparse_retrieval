from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rerank_prior_sources import (  # noqa: E402
    PRIOR_SOURCE_DATACOMP,
    PRIOR_SOURCE_EVALUATION,
    PRIOR_SOURCE_INFOSEEK,
    PRIOR_SOURCE_LAION,
    PRIOR_SOURCE_UNIFIED,
    allowed_open_domain_sources,
    default_prior_source_root,
    load_open_domain_prior_source,
    resolve_prior_source,
    source_path_label,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_image(path: Path, marker: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(marker)


class PriorSourceMappingTests(unittest.TestCase):
    def test_strict_mapping_and_auto_resolution(self):
        self.assertEqual(
            allowed_open_domain_sources("ir", "image"),
            (
                PRIOR_SOURCE_LAION,
                PRIOR_SOURCE_DATACOMP,
                PRIOR_SOURCE_UNIFIED,
            ),
        )
        self.assertEqual(
            allowed_open_domain_sources("it2t", "image"),
            (PRIOR_SOURCE_INFOSEEK,),
        )
        self.assertEqual(
            resolve_prior_source(
                "auto", task_type="ir", query_type="image"
            ),
            PRIOR_SOURCE_UNIFIED,
        )
        self.assertEqual(
            resolve_prior_source(
                "auto", task_type="it2t", query_type="image"
            ),
            PRIOR_SOURCE_INFOSEEK,
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            resolve_prior_source(
                "infoseek", task_type="ir", query_type="image"
            )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            resolve_prior_source(
                "laion", task_type="it2t", query_type="image"
            )

    def test_default_roots_and_readable_label(self):
        root = default_prior_source_root(
            PRIOR_SOURCE_LAION,
            "/root/gpufree-share",
        )
        self.assertTrue(
            root.as_posix().endswith(
                "gpufree-share/data/LAION-115M"
            )
        )
        label = source_path_label(PRIOR_SOURCE_LAION, root, 1000)
        self.assertTrue(label.startswith("prior-laion-n1000-"))
        self.assertEqual(
            label,
            source_path_label(PRIOR_SOURCE_LAION, root, 1000),
        )


class PriorSourceLoadingTests(unittest.TestCase):
    def test_laion_sampling_is_exact_deterministic_and_rebases_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(5):
                write_image(
                    root / "images" / f"{index}.jpg",
                    f"image-{index}".encode(),
                )
            write_jsonl(
                root / "1000_filtered" / "pairs.jsonl",
                [
                    {
                        "uid": f"u{index}",
                        "image_path": (
                            f"D:\\LAION-115M\\images\\{index}.jpg"
                        ),
                        "caption": f"caption {index}",
                    }
                    for index in range(5)
                ],
            )
            first, report = load_open_domain_prior_source(
                source="laion",
                root=root,
                limit=3,
                seed=7,
                task_type="ir",
                query_type="image",
            )
            second, _ = load_open_domain_prior_source(
                source="laion",
                root=root,
                limit=3,
                seed=7,
                task_type="ir",
                query_type="image",
            )
            self.assertEqual(first, second)
            self.assertEqual(len(first), 3)
            self.assertTrue(all(Path(row["image"]).is_file() for row in first))
            self.assertTrue(all(row["text"] is None for row in first))
            self.assertEqual(report["available_count"], 5)
            self.assertEqual(report["selected_count"], 3)
            self.assertEqual(
                report["sampling"]["method"],
                "sha256_seed_rank_without_replacement_v1",
            )
            self.assertEqual(len(report["records"]), 3)

    def test_unified_and_infoseek_layouts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_image(root / "images" / "unified.jpg", b"unified")
            write_jsonl(
                root / "data.jsonl",
                [
                    {
                        "id": "datacomp:1",
                        "image": "images/unified.jpg",
                        "caption": "a unified caption",
                    }
                ],
            )
            pool, report = load_open_domain_prior_source(
                source="unified",
                root=root,
                limit=1,
                seed=42,
                task_type="ir",
                query_type="image",
            )
            self.assertIsNone(pool[0]["text"])
            self.assertEqual(report["source"], PRIOR_SOURCE_UNIFIED)

            write_image(
                root / "images" / "mbeir_images" / "oven.jpg",
                b"infoseek",
            )
            write_jsonl(
                root / "queries.jsonl",
                [
                    {
                        "qid": "6:1",
                        "query_image_file": (
                            "images/mbeir_images/oven.jpg"
                        ),
                        "query_txt": "Which object is shown?",
                    }
                ],
            )
            pool, report = load_open_domain_prior_source(
                source="infoseek",
                root=root,
                limit=1,
                seed=42,
                task_type="it2t",
                query_type="image",
            )
            self.assertEqual(pool[0]["text"], "Which object is shown?")
            self.assertEqual(pool[0]["id"], "infoseek:6:1")
            self.assertEqual(report["source"], PRIOR_SOURCE_INFOSEEK)

    def test_insufficient_or_missing_images_fail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(
                root / "queries.jsonl",
                [
                    {
                        "qid": "one",
                        "query_image_file": "images/missing.jpg",
                        "query_txt": "question",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "only 1 valid"):
                load_open_domain_prior_source(
                    source="infoseek",
                    root=root,
                    limit=2,
                    seed=1,
                    task_type="it2t",
                    query_type="image",
                )
            with self.assertRaisesRegex(ValueError, "does not exist"):
                load_open_domain_prior_source(
                    source="infoseek",
                    root=root,
                    limit=1,
                    seed=1,
                    task_type="it2t",
                    query_type="image",
                )

    def test_evaluation_source_is_not_loaded_as_open_domain(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "existing dataset"):
                load_open_domain_prior_source(
                    source=PRIOR_SOURCE_EVALUATION,
                    root=directory,
                    limit=1,
                    seed=1,
                    task_type="ir",
                    query_type="image",
                )


if __name__ == "__main__":
    unittest.main()
