"""Run an exact-match pilot on the pinned RSVQA-LR-2k validation subset."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random

from PIL import Image
import pyarrow.parquet as pq

from app.services.eurosat_adaptation import checksum
from app.services.tinyrs import REVISION, WEIGHTS_SHA256, predict_image

DATASET_REVISION = "35de41f26170edda2ccc4f88c0f62f641bb9e1f1"
DATASET_SHA256 = "9db6b0304d56223414f3d0558063d853ae432a9426bddb35437533b48e597c8c"
CATEGORIES = ("rural_urban", "count", "presence", "comparison")


def category(question: str) -> str | None:
    text = question.casefold().strip()
    if "rural or an urban" in text:
        return "rural_urban"
    if text.startswith(("how many ", "what is the number ", "what is the amount ")):
        return "count"
    if text.startswith(("are there more ", "are there less ", "is the number ")):
        return "comparison"
    if text.startswith("is there ") or text.rstrip(" ?").endswith(" present"):
        return "presence"
    return None


def normalize(answer: str) -> str:
    return " ".join(answer.casefold().strip().strip(".!?").split())


def select_rows(parquet: Path, per_category: int, seed: int) -> list[dict]:
    if checksum(parquet) != DATASET_SHA256:
        raise ValueError("The Parquet file does not match the pinned RSVQA-LR-2k validation revision.")
    table = pq.read_table(parquet, columns=["image", "question", "answer"])
    questions = table["question"].to_pylist()
    pool = {name: [] for name in CATEGORIES}
    for index, question in enumerate(questions):
        group = category(question)
        if group is not None:
            pool[group].append(index)
    rng = Random(seed)
    used_images = set()
    selected = []
    for group, indexes in pool.items():
        rng.shuffle(indexes)
        count_before = len(selected)
        for index in indexes:
            content = table["image"][index].as_py()["bytes"]
            digest = sha256(content).hexdigest()
            if digest in used_images:
                continue
            used_images.add(digest)
            selected.append({
                "row": index, "category": group, "image_sha256": digest, "image_bytes": content,
                "question": questions[index], "reference": table["answer"][index].as_py(),
            })
            if len(selected) - count_before == per_category:
                break
        if len(selected) - count_before != per_category:
            raise ValueError(f"Too few distinct examples for category {group}.")
    return selected


def evaluate(parquet: Path, checkpoint: Path, output: Path, per_category: int, seed: int) -> dict:
    rows = select_rows(parquet, per_category, seed)
    report = {
        "dataset": "dmarsili/RSVQA-LR-2k", "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256, "split": "validation", "seed": seed,
        "per_category": per_category, "model": "TinyRS Qwen2-VL-2B",
        "checkpoint_revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256,
        "metric": "normalized_exact_match",
        "decode_batch_size": 1,
        "examples": [],
    }
    for row in rows:
        with Image.open(BytesIO(row["image_bytes"])) as image:
            response = predict_image(checkpoint, "vqa", image.convert("RGB"), row["question"])
        answer = response["answer"]
        correct = normalize(answer) == normalize(row["reference"])
        report["examples"].append({
            **{key: value for key, value in row.items() if key != "image_bytes"},
            "prediction": answer, "correct": correct, "token_limit_reached": response["token_limit_reached"],
        })
        print(f"Evaluated {len(report['examples'])}/{len(rows)} examples.", flush=True)
    report["correct"] = sum(row["correct"] for row in report["examples"])
    report["total"] = len(rows)
    report["accuracy"] = report["correct"] / len(rows)
    report["by_category"] = {
        group: {"correct": sum(row["correct"] for row in report["examples"] if row["category"] == group),
                "total": per_category}
        for group in CATEGORIES
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_category < 1:
        parser.error("--per-category must be positive")
    result = evaluate(args.parquet, args.checkpoint, args.output, args.per_category, args.seed)
    print(json.dumps({key: value for key, value in result.items() if key != "examples"}, indent=2))
