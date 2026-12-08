"""Inspect reference images from a locally provisioned benchmark manifest."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

BENCHMARKS = {"vrsbench", "rsvqa", "cdvqa"}
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000


def inspect_benchmark_image(root: Path, benchmark: str, sample_id: str) -> dict:
    if benchmark not in BENCHMARKS:
        raise ValueError("Unsupported benchmark.")
    directory = (root / benchmark).resolve(strict=True)
    with (directory / "images.json").open(encoding="utf-8-sig") as stream:
        entries = json.load(stream)
    if not isinstance(entries, dict) or not isinstance(entries.get(sample_id), dict):
        raise ValueError("Sample is missing from the configured benchmark manifest.")
    entry = entries[sample_id]
    image_path = entry.get("image")
    if not isinstance(image_path, str):
        raise ValueError("Benchmark sample is missing its image path.")
    relative = Path(image_path)
    path = (directory / relative).resolve(strict=True)
    formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
    if relative.is_absolute() or not path.is_relative_to(directory) or path.suffix.lower() not in formats:
        raise ValueError("Benchmark images must be local PNG or JPEG files inside their dataset directory.")
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_IMAGE_BYTES:
        raise ValueError("Benchmark image is outside the file size limit.")
    with path.open("rb") as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES or sha256(data).hexdigest() != entry.get("sha256"):
        raise ValueError("Benchmark image differs from its manifest checksum.")
    with Image.open(BytesIO(data)) as image:
        if image.format != formats[path.suffix.lower()] or image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Benchmark image format or decoded size is invalid.")
        width, height, channels = image.width, image.height, image.getbands()
        image.verify()
    return {
        "benchmark": benchmark,
        "sample_id": sample_id,
        "width": width,
        "height": height,
        "channels": channels,
        "coordinate_space": "pixel",
        "pixel_extent": [0, 0, width, height],
        "crs": None,
        "affine": None,
        "pixel_size_in_crs_units": None,
        "acquired_at": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("sample_id")
    args = parser.parse_args()
    try:
        result = inspect_benchmark_image(args.root, args.benchmark, args.sample_id)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.exit(1, f"Benchmark inspection failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
