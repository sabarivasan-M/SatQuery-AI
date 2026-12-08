"""Fit a directional building-change model on a fixed subset of SECOND."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.directional_change import GAIN, IGNORED, LOSS, building_targets, model, ordered_features, pretrained_model
from app.services.eurosat_adaptation import checksum

SEED = 42
CROP = 96
LABELS = {GAIN: "building_gain", LOSS: "building_loss"}


def records(directory: Path, selection: dict) -> dict:
    splits = {"train": [], "validation": [], "test": []}
    seen = {}
    root = directory.resolve()
    for row in selection["pairs"]:
        values = []
        for kind in ("im1", "im2", "label1", "label2"):
            member = row["members"][kind]
            path = (root / member["path"]).resolve()
            if not path.is_relative_to(root) or checksum(path) != member["sha256"]:
                raise ValueError("A SECOND archive member does not match its manifest.")
            raw = path.read_bytes()
            if kind in {"im1", "im2"} and seen.setdefault(member["sha256"], row["split"]) != row["split"]:
                raise ValueError("Identical image bytes occur across model splits.")
            with Image.open(BytesIO(raw)) as image:
                values.append(np.asarray(image.convert("RGB") if kind in {"im1", "im2"} else image).copy())
        first, second, before, after = values
        target = building_targets(before, after)
        valid = np.any(first != 0, axis=2) & np.any(second != 0, axis=2)
        features = ordered_features(first.transpose(2, 0, 1), second.transpose(2, 0, 1), valid)
        target[~valid] = IGNORED
        splits[row["split"]].append((features, target, row["name"]))
    return splits


def training_crops(records, rng):
    crops = []
    for image, label, _ in records:
        height, width = label.shape
        for category in (0, GAIN, LOSS):
            rows, cols = np.nonzero(label == category)
            if not len(rows):
                continue
            for index in rng.choice(len(rows), min(8, len(rows)), replace=False):
                y = int(np.clip(rows[index] - CROP // 2, 0, height - CROP))
                x = int(np.clip(cols[index] - CROP // 2, 0, width - CROP))
                region = np.s_[y:y + CROP, x:x + CROP]
                features = image[:, region[0], region[1]].copy()
                target = label[region].copy()
                crops.append((features, target))
                features = features.copy()
                features[:3] *= -1
                crops.append((features, np.where(target == GAIN, LOSS, np.where(target == LOSS, GAIN, target))))
    return tuple(np.stack(items) for items in zip(*crops))


def score(predictions, threshold):
    counts = {index: [0, 0, 0] for index in LABELS}
    for probabilities, target in predictions:
        valid = target != IGNORED
        pred = probabilities.argmax(axis=0)
        pred[probabilities.max(axis=0) < threshold] = 0
        for category, values in counts.items():
            observed = (target == category) & valid
            estimated = (pred == category) & valid
            values[0] += int((observed & estimated).sum())
            values[1] += int((estimated & ~observed).sum())
            values[2] += int((observed & ~estimated).sum())
    report = {}
    for category, (tp, fp, fn) in counts.items():
        report[LABELS[category]] = {
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "reference_pixels": tp + fn, "predicted_pixels": tp + fp,
        }
    report["macro_direction_iou"] = sum(row["iou"] for row in report.values()) / len(LABELS)
    return report


def train(directory: Path, output: Path, epochs: int, imagenet_checkpoint: Path | None = None) -> dict:
    import torch
    from torch.nn import functional as F

    manifest = directory / "selection.json"
    selection = json.loads(manifest.read_text(encoding="utf-8"))
    splits = records(directory, selection)
    torch.manual_seed(SEED)
    features, targets = training_crops(splits["train"], np.random.default_rng(SEED))
    counts = np.bincount(targets[targets != IGNORED], minlength=3)
    if not np.all(counts > 0):
        raise ValueError("Training requires reference building gains and losses.")
    weight = torch.from_numpy(np.sqrt(counts[0] / counts).clip(1, 15).astype(np.float32))
    x, y = torch.from_numpy(features), torch.from_numpy(targets.astype(np.int64))
    use_encoder = imagenet_checkpoint is not None
    architecture = "imagenet_resnet18" if use_encoder else "pixel_cnn"
    network = pretrained_model(imagenet_checkpoint) if use_encoder else model()
    optimizer = torch.optim.Adam((parameter for parameter in network.parameters() if parameter.requires_grad), lr=0.002)
    if use_encoder:
        x = torch.cat([network.encode(batch) for batch in x.split(8)])
        print("Cached frozen training features.", flush=True)

    def prepared_pairs(items):
        return [(network.encode(torch.from_numpy(image)[None]) if use_encoder else torch.from_numpy(image)[None],
                 target)
                for image, target, _ in items]

    validation = prepared_pairs(splits["validation"])

    def predict_pairs(items):
        with torch.inference_mode():
            return [((network.decode(features, target.shape) if use_encoder else network(features))
                     .softmax(1)[0].numpy(), target)
                    for features, target in items]

    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        network.train()
        losses = []
        for indices in torch.randperm(len(x)).split(8):
            optimizer.zero_grad()
            logits = network.decode(x[indices], y.shape[-2:]) if use_encoder else network(x[indices])
            loss = F.cross_entropy(logits, y[indices], weight=weight, ignore_index=IGNORED)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        network.eval()
        scores = predict_pairs(validation)
        threshold, metrics = max(((cutoff, score(scores, cutoff)) for cutoff in (0.4, 0.5, 0.65, 0.75)),
                                 key=lambda item: item[1]["macro_direction_iou"])
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "threshold": threshold, **metrics})
        if metrics["macro_direction_iou"] > best:
            best = metrics["macro_direction_iou"]
            selected_epoch, cutoff = epoch, threshold
            weights = {key: value.detach().clone() for key, value in network.state_dict().items()}
    network.load_state_dict(weights)
    network.eval()
    test = predict_pairs(prepared_pairs(splits["test"]))
    report = {
        "dataset": "SECOND, PerASCD processed archive", "manifest_sha256": checksum(manifest), "seed": SEED,
        "pair_counts": {key: len(items) for key, items in splits.items()}, "best_epoch": selected_epoch,
        "threshold": cutoff, "test": score(test, cutoff), "training": history,
        "architecture": architecture,
        "encoder_sha256": checksum(imagenet_checkpoint) if use_encoder else None,
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": weights, "threshold": cutoff, "class_names": LABELS,
                "architecture": architecture}, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "selection.json").write_bytes(manifest.read_bytes())
    probabilities, target = test[0]
    pred = probabilities.argmax(axis=0)
    pred[(probabilities.max(axis=0) < cutoff) | (target == IGNORED)] = 0
    palette = np.array([[0, 0, 0, 0], [0, 212, 130, 200], [230, 68, 76, 200]], dtype=np.uint8)
    Image.fromarray(palette[pred]).save(output / "test-first-pair-overlay.png")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imagenet-checkpoint", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    report = train(args.dataset, args.output, args.epochs, args.imagenet_checkpoint)
    print(json.dumps({key: value for key, value in report.items() if key != "training"}, indent=2))
