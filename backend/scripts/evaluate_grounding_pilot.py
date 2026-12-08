"""Compare box detectors against fixed VRSBench reference corner envelopes."""
import argparse
import json
from pathlib import Path
from statistics import mean

from PIL import Image

from app.services.dino_grounding import detect_region
from app.services.eurosat_adaptation import checksum
from app.services.optical_grounding import retrieve_region


def intersection_over_union(first: list[float], second: list[float]) -> float:
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    intersection = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    union = (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - intersection
    return intersection / union if union > 0 else 0.0


def evaluate(selection: Path, remoteclip: Path, dino: Path, report_path: Path) -> dict:
    examples = json.loads(selection.read_text(encoding="utf-8"))
    results = []
    for record in examples:
        image = selection.parent / Path(record["image_id"]).name
        with Image.open(image) as source:
            size = source.size
        corners = record["obj_corner"]
        reference = [min(corners[::2]), min(corners[1::2]), max(corners[::2]), max(corners[1::2])]
        predictions = {
            "remoteclip_windows": retrieve_region(image, remoteclip, record["question"], size),
            "grounding_dino": detect_region(image, dino, record["question"], size),
        }
        scores = {
            key: intersection_over_union(value["region"]["fractional_box"], reference)
            if value["region"] is not None else 0.0
            for key, value in predictions.items()
        }
        results.append({
            "image": image.name, "image_sha256": checksum(image), "question_id": record["question_id"],
            "question": record["question"], "reference_envelope": reference, "predictions": predictions, "iou": scores,
        })
        print(image.name, scores, flush=True)
    summary = {
        key: {
            "mean_iou": mean(row["iou"][key] for row in results),
            "iou_at_least_0_5": sum(row["iou"][key] >= 0.5 for row in results),
            "box_returned": sum(row["predictions"][key]["region"] is not None for row in results),
        }
        for key in ("remoteclip_windows", "grounding_dino")
    }
    output = {"selection_sha256": checksum(selection), "sample_count": len(results), "summary": summary, "examples": results}
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("remoteclip", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("report", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(evaluate(arguments.selection, arguments.remoteclip, arguments.dino, arguments.report), indent=2))
