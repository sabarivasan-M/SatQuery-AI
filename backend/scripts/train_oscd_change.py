"""Train and evaluate a binary change model on the pinned OSCD RGB splits."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from app.services.eurosat_adaptation import checksum
from app.services.optical_change import MODEL_NAME, MODEL_VERSION, model, pair_features

SOURCE_REVISION = "ac2502d7cc5ca016bb1a30a6a6c2ff6d628e7c58"
HASHES = {
    "train": "60efd69874d38517baf8d4131ca765eb62ddacfd7bfb90e4c7f556285df01eab",
    "test": "22844e3529f150724007c959788ff2f1dc99e97c8622ba374aecfafd9c9404ff",
}
SEED = 42
CROP = 96


def load_records(directory: Path, split: str) -> list:
    path = directory / f"{split}.parquet"
    if checksum(path) != HASHES[split]:
        raise ValueError("OSCD file does not match the pinned release.")
    records = []
    for index, row in enumerate(pq.read_table(path).to_pylist()):
        arrays = []
        digests = []
        for key in ("image1", "image2", "mask"):
            raw = row[key]["bytes"]
            digests.append(sha256(raw).hexdigest())
            with Image.open(BytesIO(raw)) as image:
                arrays.append(np.asarray(image).copy())
        first, second, label = arrays
        if first.shape != second.shape or first.shape != (*label.shape, 3) or not np.isin(label, (0, 1)).all():
            raise ValueError("OSCD pair has incompatible images or a nonbinary mask.")
        valid = np.any(first != 0, axis=2) & np.any(second != 0, axis=2)
        records.append((pair_features(first.transpose(2, 0, 1), second.transpose(2, 0, 1), valid),
                        label.astype(bool), valid, {"source_split": split, "row": index, "sha256": digests}))
    return records


def crops(records, rng):
    windows = []
    for features, label, valid, _ in records:
        rows, cols = np.nonzero(label & valid)
        height, width = label.shape
        for index in range(24):
            if index < 12 and len(rows):
                center = rng.integers(0, len(rows))
                y = np.clip(rows[center] - CROP // 2, 0, height - CROP)
                x = np.clip(cols[center] - CROP // 2, 0, width - CROP)
            else:
                y = rng.integers(0, height - CROP + 1)
                x = rng.integers(0, width - CROP + 1)
            region = np.s_[y:y + CROP, x:x + CROP]
            if valid[region].any():
                windows.append((features[:, region[0], region[1]], label[region], valid[region]))
    return tuple(np.stack(values) for values in zip(*windows))


def score(scored, threshold):
    tp = fp = fn = 0
    for probability, label, valid in scored:
        prediction = probability >= threshold
        tp += np.count_nonzero(prediction & label & valid)
        fp += np.count_nonzero(prediction & ~label & valid)
        fn += np.count_nonzero(~prediction & label & valid)
    return {
        "change_iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "change_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn),
    }


def train(dataset: Path, output: Path, epochs: int) -> dict:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train_all = load_records(dataset, "train")
    test = load_records(dataset, "test")
    if set(hash for row in train_all for hash in row[3]["sha256"][:2]) & set(
        hash for row in test for hash in row[3]["sha256"][:2]
    ):
        raise ValueError("Identical image bytes appear in train and test.")
    held_out = set(rng.choice(len(train_all), 3, replace=False).tolist())
    training = [row for index, row in enumerate(train_all) if index not in held_out]
    validation = [row for index, row in enumerate(train_all) if index in held_out]
    x, y, valid = (torch.from_numpy(value) for value in crops(training, rng))
    learned = model()
    optimizer = torch.optim.Adam(learned.parameters(), lr=0.003)
    pos_weight = ((valid & ~y).sum() / (valid & y).sum()).clamp(1, 20)
    if not int((valid & y).sum()):
        raise ValueError("Training crops contain no reference change pixels.")

    def predict_records(records):
        with torch.inference_mode():
            return [(learned(torch.from_numpy(feature)[None]).sigmoid()[0, 0].numpy(), label, mask)
                    for feature, label, mask, _ in records]

    candidates = (0.25, 0.35, 0.5, 0.65, 0.75)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        learned.train()
        losses = []
        for indexes in torch.randperm(len(x)).split(8):
            optimizer.zero_grad()
            values = learned(x[indexes]).squeeze(1)
            batch_valid = valid[indexes]
            loss = F.binary_cross_entropy_with_logits(
                values[batch_valid], y[indexes][batch_valid].float(), pos_weight=pos_weight,
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        learned.eval()
        estimates = predict_records(validation)
        threshold, metrics = max(((cutoff, score(estimates, cutoff)) for cutoff in candidates),
                                 key=lambda pair: pair[1]["change_iou"])
        history.append({"epoch": epoch, "train_loss": mean_loss(losses), "threshold": threshold, "validation": metrics})
        if metrics["change_iou"] > best:
            best = metrics["change_iou"]
            best_epoch, best_threshold = epoch, threshold
            state = {key: value.detach().clone() for key, value in learned.state_dict().items()}
    learned.load_state_dict(state)
    learned.eval()

    def absolute_difference(records):
        return [(feature[:3].mean(axis=0), label, valid) for feature, label, valid, _ in records]

    validation_difference = absolute_difference(validation)
    baseline_cutoff = max((0.025, 0.05, 0.1, 0.2, 0.3),
                          key=lambda cutoff: score(validation_difference, cutoff)["change_iou"])
    achieved = {
        "model": MODEL_NAME, "version": MODEL_VERSION, "dataset_revision": SOURCE_REVISION, "seed": SEED,
        "scene_counts": {"train": len(training), "validation": len(validation), "test": len(test)},
        "best_epoch": best_epoch, "threshold": best_threshold, "training": history,
        "trained_test": score(predict_records(test), best_threshold),
        "absolute_difference_test": score(absolute_difference(test), baseline_cutoff),
        "absolute_difference_threshold": baseline_cutoff,
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": state, "threshold": best_threshold, "version": MODEL_VERSION}, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(achieved, indent=2), encoding="utf-8")
    manifest = {key: [row[3] for row in records]
                for key, records in (("train", training), ("validation", validation), ("test", test))}
    (output / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return achieved


def mean_loss(losses: list[float]) -> float:
    return sum(losses) / len(losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    report = train(args.dataset, args.output, args.epochs)
    print(json.dumps({key: value for key, value in report.items() if key != "training"}, indent=2))
