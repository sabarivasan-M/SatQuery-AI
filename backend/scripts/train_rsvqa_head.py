"""Train and compare image-conditioned and question-only RSVQA answer heads."""
from __future__ import annotations

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from PIL import Image

from app.services.eurosat_adaptation import checksum
from app.services.remoteclip import CHECKPOINT_SHA256, load_remoteclip

GROUPS = {"rural_urban": ("rural", "urban"), "presence": ("no", "yes"), "comp": ("no", "yes")}
TILE_COUNTS = {"train": 24, "val": 10, "test": 10}
SEED = 42


def active(root: Path, split: str, kind: str) -> list[dict]:
    path = root / f"LR_split_{split}_{kind}.json"
    return [row for row in json.loads(path.read_bytes())[kind] if row["active"]]


def select_examples(root: Path) -> dict:
    rng = Random(SEED)
    tiles_by_split = {split: {row["id"] for row in active(root, split, "images")} for split in TILE_COUNTS}
    if sum(map(len, tiles_by_split.values())) != len(set.union(*tiles_by_split.values())):
        raise ValueError("Published split image identifiers overlap.")
    result = {}
    for split, count in TILE_COUNTS.items():
        selected_tiles = set(rng.sample(sorted(tiles_by_split[split]), count))
        answers = {row["id"]: row for row in active(root, split, "answers")}
        groups = defaultdict(list)
        for row in active(root, split, "questions"):
            group = row["type"]
            if row["img_id"] not in selected_tiles or group not in GROUPS:
                continue
            reference = {answers[index]["answer"] for index in row["answers_ids"]}
            if len(reference) != 1 or not reference <= set(GROUPS[group]):
                continue
            groups[row["img_id"], group].append({
                "question_id": row["id"], "image_id": row["img_id"], "question": row["question"],
                "category": group, "answer": next(iter(reference)),
            })
        result[split] = [
            example for rows in groups.values() for example in rng.sample(rows, min(8, len(rows)))
        ]
    return result


def encode(root: Path, checkpoint: Path, examples: dict):
    import torch

    model, preprocess, tokenize = load_remoteclip(checkpoint, "cpu")
    images, texts = {}, {}
    tiles = sorted({row["image_id"] for rows in examples.values() for row in rows})
    questions = sorted({row["question"] for rows in examples.values() for row in rows})
    with ZipFile(root / "Images_LR.zip") as archive, torch.inference_mode():
        for start in range(0, len(tiles), 8):
            batch = tiles[start:start + 8]
            pixels = []
            for tile in batch:
                with Image.open(BytesIO(archive.read(f"Images_LR/{tile}.tif"))) as image:
                    pixels.append(preprocess(image.convert("RGB")))
            features = model.encode_image(torch.stack(pixels), normalize=True)
            images.update(zip(batch, features, strict=True))
        for start in range(0, len(questions), 48):
            batch = questions[start:start + 48]
            features = model.encode_text(tokenize(batch), normalize=True)
            texts.update(zip(batch, features, strict=True))
    encoded = {}
    for split, rows in examples.items():
        visual = torch.stack([images[row["image_id"]] for row in rows])
        language = torch.stack([texts[row["question"]] for row in rows])
        encoded[split] = (
            visual, language,
            torch.tensor([tuple(GROUPS).index(row["category"]) for row in rows]),
            torch.tensor([GROUPS[row["category"]].index(row["answer"]) for row in rows]),
        )
    return encoded


def _fit(splits: dict, epochs: int, use_image: bool):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(SEED)
    dimensions = splits["train"][0].shape[1]
    model = nn.Sequential(nn.Linear(dimensions * 3, 128), nn.GELU(), nn.Linear(128, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)

    def logits(split, indexes):
        image, text, category, _ = splits[split]
        visual = image[indexes] if use_image else torch.zeros_like(image[indexes])
        scores = model(torch.cat((visual, text[indexes], visual * text[indexes]), dim=1)).reshape(-1, len(GROUPS), 2)
        return scores[torch.arange(len(indexes)), category[indexes]]

    def score(split: str):
        _, _, groups, targets = splits[split]
        with torch.no_grad():
            predictions = logits(split, torch.arange(len(targets))).argmax(dim=1)
        return {
            "correct": int((predictions == targets).sum()), "total": len(targets),
            "by_category": {
                name: {"correct": int(((predictions == targets) & (groups == group)).sum()),
                       "total": int((groups == group).sum())}
                for group, name in enumerate(GROUPS)
            },
        }, predictions.tolist()

    history = []
    best = -1
    targets = splits["train"][-1]
    for epoch in range(1, epochs + 1):
        losses = []
        for indexes in torch.randperm(len(targets)).split(64):
            optimizer.zero_grad()
            loss = F.cross_entropy(logits("train", indexes), targets[indexes])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        validation, _ = score("val")
        history.append({"epoch": epoch, "training_loss": sum(losses) / len(losses), "validation": validation})
        if validation["correct"] > best:
            best = validation["correct"]
            best_epoch = epoch
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    result, predictions = score("test")
    return state, {"best_epoch": best_epoch, "test": result, "training": history}, predictions


def train(root: Path, checkpoint: Path, output: Path, epochs: int) -> dict:
    import torch

    examples = select_examples(root)
    encoded = encode(root, checkpoint, examples)
    weights, model, prediction = _fit(encoded, epochs, True)
    _, baseline, baseline_prediction = _fit(encoded, epochs, False)
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": weights, "groups": GROUPS, "backbone_sha256": CHECKPOINT_SHA256}, output / "head.pt")
    result = {
        "dataset": "RSVQA-LR Zenodo 6344334", "seed": SEED, "backbone_sha256": CHECKPOINT_SHA256,
        "dataset_files_sha256": {path.name: checksum(path) for path in sorted(root.glob("LR_split_*.json"))},
        "image_archive_sha256": checksum(root / "Images_LR.zip"),
        "selected_questions": {key: len(rows) for key, rows in examples.items()},
        "selected_tiles": {key: len({row["image_id"] for row in rows}) for key, rows in examples.items()},
        "vision_and_question": model, "question_only": baseline,
    }
    for row, predicted, text_only in zip(examples["test"], prediction, baseline_prediction, strict=True):
        row["prediction"] = GROUPS[row["category"]][predicted]
        row["question_only_prediction"] = GROUPS[row["category"]][text_only]
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error("--epochs must be positive.")
    report = train(arguments.dataset, arguments.backbone, arguments.output, arguments.epochs)
    for name in ("vision_and_question", "question_only"):
        print(name, json.dumps(report[name]["test"]), flush=True)
