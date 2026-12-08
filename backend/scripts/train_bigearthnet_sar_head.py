"""Train a binary presence-answer head on matched BigEarthNet SAR GeoTIFFs."""
from __future__ import annotations

import argparse
from hashlib import blake2b
import json
from pathlib import Path
import re

import numpy as np
import rasterio

from app.services.eurosat_adaptation import checksum

SPLITS = ("train", "validation", "test")
TEXT_DIMENSIONS = 128
SEED = 42
MOCO_REVISION = "e79862c667853c10a709bdd77ea8ffbad0e0f1cf"
MOCO_SHA256 = "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"
MOCO_MEAN = (-12.59, -20.26)
MOCO_STD = (5.26, 5.91)


def text_features(question: str) -> np.ndarray:
    features = np.zeros(TEXT_DIMENSIONS, dtype=np.float32)
    words = re.findall(r"[a-z0-9]+", question.casefold())
    for word in [*words, *(f"{first} {second}" for first, second in zip(words, words[1:]))]:
        digest = int.from_bytes(blake2b(word.encode(), digest_size=4).digest(), "little")
        features[digest % TEXT_DIMENSIONS] += 1 if digest & 0x80000000 else -1
    return features / max(float(np.linalg.norm(features)), 1.0)


def radar_bands(row: dict, directory: Path) -> tuple[np.ndarray, np.ndarray]:
    bands = []
    masks = []
    for name in ("VV", "VH"):
        record = row["polarizations"][name]
        path = (directory / record["file"]).resolve()
        if not path.is_relative_to(directory.resolve()) or checksum(path) != record["sha256"]:
            raise ValueError("Radar source does not match its manifest.")
        with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(path, driver="GTiff") as source:
                band = source.read(1, masked=True)
                bands.append(band.data.astype(np.float32))
                masks.append(~np.ma.getmaskarray(band) & np.isfinite(band.data))
    vv, vh = bands
    valid = masks[0] & masks[1]
    if not valid.any():
        raise ValueError("The patch contains no shared valid radar pixels.")
    return np.stack((vv, vh)), valid


def radar_features(row: dict, directory: Path) -> np.ndarray:
    (vv, vh), valid = radar_bands(row, directory)
    output = []
    for band in (vv, vh, vv - vh):
        observed = band[valid]
        output.extend(np.percentile(observed, [5, 25, 50, 75, 95]))
        height, width = band.shape
        for y in range(4):
            for x in range(4):
                window = np.s_[height * y // 4:height * (y + 1) // 4, width * x // 4:width * (x + 1) // 4]
                window_valid = valid[window]
                output.append(band[window][window_valid].mean() if window_valid.any() else observed.mean())
    return np.asarray(output, dtype=np.float32)


def moco_features(rows: dict, images: Path, checkpoint: Path) -> dict:
    import torch
    from torch import nn
    from torchvision.models import resnet50
    from torchvision.transforms import functional as transform

    if checksum(checkpoint) != MOCO_SHA256:
        raise ValueError("The checkpoint does not match the published Sentinel-1 MoCo weights.")
    model = resnet50(weights=None)
    model.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Identity()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved)
    model.load_state_dict({name: weight for name, weight in state.items() if not name.startswith("fc.")}, strict=True)
    model.eval()
    items = sorted(rows.items())
    encoded = {}
    with torch.inference_mode():
        for start in range(0, len(items), 8):
            batch = items[start:start + 8]
            pixels = []
            for _, row in batch:
                bands, valid = radar_bands(row, images)
                if not np.any(bands[:, valid] < 0):
                    raise ValueError("The Sentinel-1 MoCo encoder expects backscatter in decibels.")
                filled = np.where(valid[None], bands, np.asarray(MOCO_MEAN, dtype=np.float32)[:, None, None])
                resized = transform.resize(torch.from_numpy(filled), [256, 256], antialias=True)
                pixels.append(transform.normalize(transform.center_crop(resized, [224, 224]), MOCO_MEAN, MOCO_STD))
            values = model(torch.stack(pixels)).numpy()
            encoded.update((patch, embedding) for (patch, _), embedding in zip(batch, values, strict=True))
    return encoded


def train(manifest: Path, images: Path, output: Path, moco_checkpoint: Path | None = None) -> dict:
    import torch
    from torch import nn

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    patch_rows = {}
    splits = {split: [] for split in SPLITS}
    patch_splits = {}
    for row in rows:
        patch, split = row["s1_name"], row["split"]
        if split not in splits:
            continue
        if patch_splits.setdefault(patch, split) != split:
            raise ValueError("The same radar patch occurs across training and evaluation splits.")
        patch_rows.setdefault(patch, row)
        splits[split].append(row)
    if any(len({row["s1_name"] for row in example}) < 8 for example in splits.values()):
        raise ValueError("The pilot requires at least eight distinct radar patches per split.")

    features = (
        moco_features(patch_rows, images, moco_checkpoint) if moco_checkpoint is not None
        else {patch: radar_features(row, images) for patch, row in patch_rows.items()}
    )
    basis = None
    center = None
    training_images = np.stack([features[patch] for patch, split in patch_splits.items() if split == "train"])
    if moco_checkpoint is not None:
        center = training_images.mean(axis=0)
        _, _, right = np.linalg.svd(training_images - center, full_matrices=False)
        basis = right[:32].T
        features = {patch: (vector - center) @ basis for patch, vector in features.items()}
        training_images = (training_images - center) @ basis
    mean = training_images.mean(axis=0)
    std = np.maximum(training_images.std(axis=0), 1e-6)
    encoded = {}
    for split, examples in splits.items():
        visual = np.stack([(features[row["s1_name"]] - mean) / std for row in examples])
        language = np.stack([text_features(row["question"]) for row in examples])
        labels = torch.tensor([int(row["reference_answer"] == "yes") for row in examples])
        encoded[split] = torch.from_numpy(visual), torch.from_numpy(language), labels
    metrics, checkpoints = {}, {}
    for name in ("sar_and_question", "question_only"):
        torch.manual_seed(SEED)
        model = nn.Sequential(nn.Linear(len(mean) + TEXT_DIMENSIONS, 32), nn.ReLU(), nn.Linear(32, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

        def logits(split: str):
            visual, question, _ = encoded[split]
            if name == "question_only":
                visual = torch.zeros_like(visual)
            return model(torch.cat((visual, question), dim=1))

        best = -1
        history = []
        for epoch in range(1, 21):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(logits("train"), encoded["train"][-1])
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                correct = int((logits("validation").argmax(1) == encoded["validation"][-1]).sum())
            history.append({"epoch": epoch, "loss": loss.item(), "validation_correct": correct})
            if correct > best:
                best = correct
                best_epoch = epoch
                weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(weights)
        with torch.no_grad():
            predicted = logits("test").argmax(1)
        metrics[name] = {
            "test_correct": int((predicted == encoded["test"][-1]).sum()), "test_total": len(predicted),
            "best_epoch": best_epoch, "history": history,
        }
        for row, prediction in zip(splits["test"], predicted.tolist(), strict=True):
            row[name] = "yes" if prediction else "no"
        checkpoints[name] = weights
    output.mkdir(parents=True, exist_ok=False)
    artifact = {
        "state_dict": checkpoints["sar_and_question"], "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std), "text_dimensions": TEXT_DIMENSIONS,
    }
    report = {
        "manifest_sha256": checksum(manifest),
        "radar_features": "moco_resnet50_pca32" if moco_checkpoint is not None else "spatial_statistics",
        "counts": {split: len(examples) for split, examples in splits.items()},
        "patch_counts": {split: len({row["s1_name"] for row in examples}) for split, examples in splits.items()},
        "metrics": metrics,
        "test_predictions": splits["test"],
    }
    if moco_checkpoint is not None:
        report["encoder_revision"] = MOCO_REVISION
        report["encoder_sha256"] = checksum(moco_checkpoint)
        artifact.update({
            "encoder_sha256": report["encoder_sha256"],
            "pca_center": torch.from_numpy(center),
            "pca_basis": torch.from_numpy(basis),
        })
    torch.save(artifact, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--moco-checkpoint", type=Path)
    args = parser.parse_args()
    result = train(args.manifest, args.images, args.output, args.moco_checkpoint)
    print(json.dumps({key: {name: value for name, value in metrics.items() if name != "history"}
                      for key, metrics in result["metrics"].items()}, indent=2))
