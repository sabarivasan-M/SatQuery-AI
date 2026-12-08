"""Run the building gain/loss baseline on an indexed SECOND benchmark pair."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.directional_change import GAIN, LOSS, predict_building_transition, summarize_directions
from app.services.eurosat_adaptation import checksum


def demo(directory: Path, checkpoint: Path, pair_name: str, output: Path) -> dict:
    manifest = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    matching = [row for row in manifest["pairs"] if row["name"] == pair_name and row["split"] == "test"]
    if len(matching) != 1:
        raise ValueError("Select one test pair from the pinned SECOND selection.")
    images = []
    root = directory.resolve()
    for kind in ("im1", "im2"):
        entry = matching[0]["members"][kind]
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or checksum(path) != entry["sha256"]:
            raise ValueError("Benchmark source does not match the manifest.")
        with Image.open(path) as source:
            images.append(np.asarray(source.convert("RGB")).copy())
    prediction, valid = predict_building_transition(*images, checkpoint)
    summary = summarize_directions(prediction, valid)
    summary.update({
        "pair": pair_name, "coordinate_space": "pixel", "checkpoint_sha256": checksum(checkpoint),
        "answer": f"The model predicted {summary['gain_pixels']:,} building-gain pixels, "
                  f"{summary['loss_pixels']:,} building-loss pixels, and a net change of "
                  f"{summary['net_building_pixels']:+,} building pixels.",
    })
    output.mkdir(parents=True, exist_ok=False)
    pixels = np.zeros((*prediction.shape, 4), dtype=np.uint8)
    pixels[prediction == GAIN] = [0, 212, 130, 200]
    pixels[prediction == LOSS] = [230, 68, 76, 200]
    Image.fromarray(pixels).save(output / "building-transition-mask.png")
    (output / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pair")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(demo(args.dataset, args.checkpoint, args.pair, args.output), indent=2))
