"""Validate a locally exported, scene-grouped optical image-text dataset."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

SPLITS = {"train", "validation", "test"}
REQUIRED_FIELDS = {"image", "caption", "scene_id", "split", "source", "license"}


def prepare_manifest(index: Path, image_root: Path, output: Path) -> dict[str, int]:
    root = image_root.resolve(strict=True)
    counts = dict.fromkeys(sorted(SPLITS), 0)
    scene_splits: dict[str, str] = {}
    content_splits: dict[str, str] = {}
    known_images: dict[Path, str] = {}
    rows = []

    with index.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) or not row[key].strip() for key in REQUIRED_FIELDS
            ):
                raise ValueError(f"Row {line_number} requires image, caption, scene_id, split, source and license.")
            split = row["split"]
            if split not in SPLITS:
                raise ValueError(f"Row {line_number} has an unsupported split.")
            relative = Path(row["image"])
            path = (root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Row {line_number} must refer to an image within the dataset root.")
            if scene_splits.setdefault(row["scene_id"], split) != split:
                raise ValueError(f"Row {line_number} repeats a scene in a different split.")
            if path not in known_images:
                with Image.open(path) as image:
                    if image.mode != "RGB" or image.format not in {"PNG", "JPEG"}:
                        raise ValueError(f"Row {line_number} must refer to a prepared RGB PNG or JPEG.")
                    image.verify()
                digest = sha256()
                with path.open("rb") as image_bytes:
                    for chunk in iter(lambda: image_bytes.read(1024 * 1024), b""):
                        digest.update(chunk)
                known_images[path] = digest.hexdigest()
            checksum = known_images[path]
            if content_splits.setdefault(checksum, split) != split:
                raise ValueError(f"Row {line_number} repeats image bytes in a different split.")
            counts[split] += 1
            rows.append({
                **{key: row[key] for key in sorted(REQUIRED_FIELDS)},
                "image": path.relative_to(root).as_posix(),
                "sha256": checksum,
            })

    if not all(counts.values()):
        raise ValueError("Include at least one example in each of train, validation and test.")
    with output.open("x", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        counts = prepare_manifest(args.index, args.image_root, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Manifest preparation failed: {exc}\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
