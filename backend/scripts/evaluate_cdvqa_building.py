"""Evaluate a directional checkpoint on a fixed CDVQA building-question pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.directional_change import predict_building_transition, summarize_directions
from app.services.eurosat_adaptation import checksum

DIRECTIONS = {"increase_or_not": 1, "decrease_or_not": -1}


def answer_building_question(question_type: str, net_pixels: int) -> str:
    if question_type not in DIRECTIONS:
        raise ValueError("Expected a building increase/decrease question.")
    return "yes" if DIRECTIONS[question_type] * net_pixels > 0 else "no"


def _active(root: Path, split: str, kind: str) -> dict:
    data = json.loads((root / f"{split}_{kind}.json").read_bytes())[kind]
    return {row["id"]: row for row in data if row["active"]}


def evaluate(selection: Path, checkpoint: Path, report: Path) -> dict:
    root = selection.resolve().parent
    source = json.loads(selection.read_bytes())
    training_selection = json.loads((checkpoint.parent / "selection.json").read_bytes())
    model_rows = [row for row in training_selection["pairs"] if row["split"] != "test"]
    excluded_names = {row["name"] for row in model_rows}
    excluded_hashes = {row["members"][key]["sha256"] for row in model_rows for key in ("im1", "im2")}
    results = []
    for split in ("Test", "Test2"):
        questions = _active(root, split, "questions")
        answers = _active(root, split, "answers")
        images = _active(root, split, "images")
        for row in (row for row in source["examples"] if row["split"] == split):
            question = questions[row["question_id"]]
            reference = {answers[key]["answer"] for key in question["answers_ids"]
                         if answers[key]["question_id"] == question["id"]}
            if (
                question["type"] != row["type"] or question["question"] != row["question"]
                or "buildings" not in row["question"].casefold()
                or images[question["img_id"]]["file_name"] != row["name"] or reference != {row["reference"]}
                or row["reference"] not in {"yes", "no"} or row["name"] in excluded_names
            ):
                raise ValueError("Selected case does not match the official split and experiment constraints.")
            paired = []
            for kind in ("im1", "im2"):
                member = row["members"][kind]
                path = (root / member["path"]).resolve()
                if (
                    not path.is_relative_to(root) or checksum(path) != member["sha256"]
                    or member["sha256"] in excluded_hashes
                ):
                    raise ValueError("Image is missing, modified, or used to fit/select the checkpoint.")
                with Image.open(path) as image:
                    paired.append(np.asarray(image.convert("RGB")).copy())
            prediction, valid = predict_building_transition(*paired, checkpoint)
            counts = summarize_directions(prediction, valid)
            answer = answer_building_question(row["type"], counts["net_building_pixels"])
            results.append({**row, **counts, "prediction": answer, "correct": answer == row["reference"]})
            print(split, row["name"], row["type"], answer, row["reference"], flush=True)
    summary = {
        split: {
            "correct": sum(row["correct"] for row in results if row["split"] == split),
            "always_no_correct": sum(row["reference"] == "no" for row in results if row["split"] == split),
            "total": sum(row["split"] == split for row in results),
        }
        for split in ("Test", "Test2")
    }
    with report.open("x", encoding="utf-8") as output:
        json.dump({
            "annotation_revision": source["annotation_revision"],
            "selection_sha256": checksum(selection), "checkpoint_sha256": checksum(checkpoint),
            "summary": summary, "examples": results,
        }, output, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.selection, args.checkpoint, args.report), indent=2))
