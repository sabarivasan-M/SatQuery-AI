import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from app.services.adaptation_manifest import prepare_manifest


class AdaptationManifestTests(unittest.TestCase):
    def test_preserves_splits_and_rejects_duplicate_images_across_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            index, manifest = root / "index.jsonl", root / "manifest.jsonl"
            rows = []
            for split, color in [("train", "red"), ("validation", "green"), ("test", "blue")]:
                name = f"{split}.png"
                Image.new("RGB", (4, 4), color).save(root / name)
                rows.append({
                    "split": split, "image": name, "caption": color, "scene_id": split,
                    "source": "synthetic test fixture", "license": "test fixture",
                })
            index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            counts = prepare_manifest(index, root, manifest)
            self.assertEqual(counts, {"train": 1, "validation": 1, "test": 1})
            exported = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["split"] for row in exported], ["train", "validation", "test"])
            self.assertEqual(len(exported[0]["sha256"]), 64)

            (root / "test.png").write_bytes((root / "train.png").read_bytes())
            invalid = root / "invalid.jsonl"
            with self.assertRaisesRegex(ValueError, "repeats image bytes"):
                prepare_manifest(index, root, invalid)
            self.assertFalse(invalid.exists())
