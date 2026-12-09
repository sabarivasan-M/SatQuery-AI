"""Single-sensor flood segmentation for STURM-preprocessed Sentinel tiles."""
from __future__ import annotations

import argparse
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from app.services.eurosat_adaptation import checksum

PIPELINE_STEPS = "clip_bands,crop,lee_filter,normalise,remove_angle,remove_nana"
MODEL_NAME = "SatQuery STURM-SAR flood CNN"
MULTISPECTRAL_MODEL_NAME = "SatQuery STURM multispectral flood CNN"
MODEL_VERSION = "1"
PRODUCTS = {
    "sar": (2, "float32", "s1_preprocessing", PIPELINE_STEPS, "Sentinel-1 VV/VH"),
    "multispectral": (9, "float64", "s2_preprocessing", "remove_nana", "nine-band Sentinel-2"),
}
MODEL_NAMES = {"sar": MODEL_NAME, "multispectral": MULTISPECTRAL_MODEL_NAME}
FLOOD_QUESTION = re.compile(r"\bflood(?:s|ed|ing|water)?\b")


def flood_question_intent(query: str) -> tuple[bool, bool, bool]:
    question = query.casefold().strip()
    location = bool(re.search(r"\b(where|locate|location|show)\b", question))
    coverage = bool(re.search(
        r"\b(how much|coverage|extent|fraction|proportion|percent(?:age)?|how many (?:flooded )?pixels)\b",
        question,
    ))
    presence = bool(re.match(r"(is|are|does|do|was|were|can)\b", question))
    if not FLOOD_QUESTION.search(question) or not (location or coverage or presence):
        raise ValueError("Ask about predicted flood presence, pixel coverage, or location in this image.")
    if re.search(
        r"\b(hectares?|acres?|square|coordinates?|latitude|longitude|increased|decreased|changed|"
        r"before|after|forecast|tomorrow|risk|more than|less than|no flooding|not flooded|without flooding)\b|\d|²",
        question,
    ):
        raise ValueError("This single-image model answers questions about flood pixels and image-relative locations.")
    return location, coverage, presence


def summarize_flood_question(query: str, prediction: np.ndarray, valid: np.ndarray) -> dict:
    location, coverage, presence = flood_question_intent(query)
    predicted_count = int(np.count_nonzero(prediction))
    valid_count = int(np.count_nonzero(valid))
    fraction = predicted_count / valid_count
    sectors = []
    if predicted_count and location:
        vertical = ("upper", "middle", "lower")
        horizontal = ("left", "center", "right")
        rows = np.array_split(prediction, 3, axis=0)
        by_sector = [(int(tile.sum()), f"{vertical[y]} {horizontal[x]}")
                     for y, row in enumerate(rows) for x, tile in enumerate(np.array_split(row, 3, axis=1))]
        peak = max(count for count, _ in by_sector)
        sectors = [sector for count, sector in by_sector if count == peak]
    sentences = []
    if not predicted_count:
        sentences.append("The model did not label any valid pixels as possible flooding.")
    else:
        if presence:
            sentences.append("The model detected pixels consistent with possible flooding.")
        if location:
            sentences.append(f"The largest predicted concentrations are in the {', '.join(sectors)} image sectors.")
    if coverage:
        sentences.append(f"The model marked {predicted_count:,} of {valid_count:,} valid pixels ({fraction:.1%}).")
    return {
        "answer": " ".join(sentences),
        "flood_pixel_count": predicted_count, "valid_pixel_count": valid_count,
        "peak_image_sectors": sectors,
    }


def read_sar(path: Path) -> tuple:
    return read_sturm_tile(path, "sar")


def read_sturm_tile(path: Path, modality: str) -> tuple:
    channels, dtype, pipeline, steps, description = PRODUCTS[modality]
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as source:
            tags = source.tags()
            if (
                (source.width, source.height, source.count) != (128, 128, channels)
                or source.dtypes != (dtype,) * channels
                or tags.get("pipeline") != pipeline
                or tags.get("steps") != steps
                or source.crs is None
            ):
                raise ValueError(f"Flood mapping requires a STURM-preprocessed 128 × 128 {dtype} {description} tile.")
            values = source.read(masked=True)
            valid = (~np.ma.getmaskarray(values) & np.isfinite(values.data)).all(axis=0)
            if not valid.any():
                raise ValueError("The tile contains no valid pixels.")
            return np.where(valid, values.data, 0).astype(np.float32, copy=False), valid, (source.crs, source.transform)


def _model(channels: int):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=4, dilation=4), nn.ReLU(),
        nn.Conv2d(16, 1, 1),
    )


def _load_examples(root: Path, manifest_path: Path, modality: str) -> dict:
    import torch

    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["rows"]
    splits = {split: [] for split in ("train", "validation", "test")}
    events = {}
    for row in rows:
        split, event = row["split"], row["ems_code"]
        if events.setdefault(event, split) != split:
            raise ValueError("The same flood event appears in more than one split.")
        image, valid, grid = read_sturm_tile(root / Path(row[modality]).name, modality)
        with rasterio.open(root / Path(row["mask"]).name, driver="GTiff") as label:
            if (label.height, label.width, label.count) != (128, 128, 1) or label.crs != grid[0]:
                raise ValueError("Flood label has an incompatible size or CRS.")
            with WarpedVRT(
                label, crs=grid[0], transform=grid[1], width=128, height=128,
                nodata=99, resampling=Resampling.nearest,
            ) as aligned:
                target = aligned.read(1, masked=True)
        if np.count_nonzero(valid & ~np.ma.getmaskarray(target)) < 0.85 * valid.sum():
            raise ValueError("Flood label has insufficient overlap with valid input pixels.")
        valid &= ~np.ma.getmaskarray(target)
        # Measure background vs. flooding. Other reference classes are excluded.
        valid &= np.isin(target.data, (0, 1))
        splits[split].append((image, target.filled(0) == 1, valid))
    if not all(splits.values()):
        raise ValueError("All three splits require at least one tile.")
    return {
        key: tuple(torch.from_numpy(np.stack(items)) for items in zip(*records))
        for key, records in splits.items()
    }


def train(root: Path, output: Path, epochs: int, modality: str = "sar") -> dict:
    import torch
    from torch.nn import functional as F

    if epochs < 1:
        raise ValueError("At least one training epoch is required.")
    torch.manual_seed(42)
    manifest = root / ("manifest.json" if modality == "sar" else "multispectral-manifest.json")
    splits = _load_examples(root, manifest, modality)
    model = _model(PRODUCTS[modality][0])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    x, y, valid = splits["train"]
    positives = (y & valid).sum()
    negatives = (~y & valid).sum()
    if not (positives and negatives):
        raise ValueError("Training requires valid flood and non-flood pixels.")
    weight = (negatives / positives).clamp(1, 10)

    def iou(split: str, threshold: float) -> float:
        imagery, reference, mask = splits[split]
        with torch.inference_mode():
            prediction = model(imagery).squeeze(1).sigmoid() >= threshold
        intersection = ((prediction & reference) & mask).sum().item()
        union = ((prediction | reference) & mask).sum().item()
        return intersection / union if union else 0.0

    history = []
    best_iou = -1.0
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for batch in torch.randperm(len(x)).split(4):
            if not valid[batch].any():
                continue
            optimizer.zero_grad()
            logits = model(x[batch]).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits[valid[batch]], y[batch][valid[batch]].float(), pos_weight=weight)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        threshold, validation_iou = max(
            ((threshold, iou("validation", threshold)) for threshold in (0.35, 0.5, 0.65)),
            key=lambda pair: pair[1],
        )
        history.append({"epoch": epoch, "sum_training_loss": running_loss, "validation_iou": validation_iou})
        if validation_iou > best_iou:
            best_iou = validation_iou
            best_epoch = epoch
            best_threshold = threshold
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    manifest_digest = checksum(manifest)
    metrics = {
        "model": MODEL_NAMES[modality], "modality": modality, "version": MODEL_VERSION,
        "seed": 42, "best_epoch": best_epoch,
        "threshold": best_threshold, "validation_iou": best_iou, "test_iou": iou("test", best_threshold),
        "tile_counts": {split: len(images) for split, (images, _, _) in splits.items()},
        "manifest_sha256": manifest_digest, "training": history,
        "reference_labels": {"background": 0, "flood": 1, "other_labels": "ignored"},
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save({
        "state_dict": best, "threshold": best_threshold, "version": MODEL_VERSION, "manifest_sha256": manifest_digest,
        "modality": modality,
    }, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "manifest.json").write_bytes(manifest.read_bytes())
    return metrics


@lru_cache(maxsize=4)
def _load_flood_model(checkpoint: Path, modality: str):
    import torch

    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("modality", "sar") != modality or saved["version"] != MODEL_VERSION or not 0 < saved["threshold"] < 1:
        raise ValueError("The flood checkpoint is incompatible with the requested modality or version.")
    model = _model(PRODUCTS[modality][0]).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, saved["threshold"], saved["manifest_sha256"]


def predict(path: Path, checkpoint: Path, modality: str = "sar", question: str | None = None) -> dict:
    if question is not None:
        flood_question_intent(question)
    import torch
    values, valid, _ = read_sturm_tile(path, modality)
    model, threshold, manifest_sha256 = _load_flood_model(checkpoint.resolve(), modality)
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(values)[None])[0, 0].sigmoid().numpy()
    prediction = (probabilities >= threshold) & valid
    fraction = float(prediction.sum() / valid.sum())
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[prediction] = [0, 200, 255, 150]
    output = BytesIO()
    Image.fromarray(rgba).save(output, format="PNG")
    result = {
        "model": MODEL_NAMES[modality], "checkpoint_revision": MODEL_VERSION, "checkpoint_sha256": checksum(checkpoint),
        "answer": f"The model labeled {fraction:.1%} of valid pixels as possible flooding.",
        "parameters": {"device": "cpu", "modality": modality, "input_bands": values.shape[0],
                       "threshold": threshold, "manifest_sha256": manifest_sha256},
        "flood_fraction": fraction, "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "confidence": None,
    }
    if question is not None:
        result.update(summarize_flood_question(question, prediction, valid))
        result["parameters"]["answer_source"] = "trained_mask_pixel_statistics"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--modality", choices=sorted(PRODUCTS), default="sar")
    args = parser.parse_args()
    outcome = train(args.dataset, args.output, args.epochs, args.modality)
    print(json.dumps({key: value for key, value in outcome.items() if key != "training"}, indent=2))
