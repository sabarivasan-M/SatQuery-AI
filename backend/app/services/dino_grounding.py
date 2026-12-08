"""Predict optical object boxes using the pinned Grounding DINO checkpoint."""
from functools import lru_cache
from math import ceil, floor, isfinite
from pathlib import Path

from PIL import Image

from app.services.eurosat_adaptation import checksum

REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
WEIGHTS_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25


@lru_cache(maxsize=1)
def _load(checkpoint: Path):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    if checksum(checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Grounding DINO checkpoint does not match the pinned upstream weights.")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).eval()
    return model, processor


def normalize_box(box: list[float], width: int, height: int) -> list[float] | None:
    if width < 1 or height < 1 or len(box) != 4 or not all(isfinite(value) for value in box):
        return None
    fractional = [min(1.0, max(0.0, value / size))
                  for value, size in zip(box, (width, height, width, height))]
    left, top, right, bottom = fractional
    return fractional if left < right and top < bottom else None


def detect_region(image_path: Path, checkpoint: Path, query: str, native_size: tuple[int, int]) -> dict:
    import torch

    phrase = query.casefold().strip().rstrip(".?!").strip()
    if not phrase or len(phrase) > 250:
        raise ValueError("Enter a referring phrase of at most 250 characters.")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    model, processor = _load(checkpoint.resolve())
    inputs = processor(images=image, text=f"{phrase}.", return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    detections = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
        target_sizes=[(height, width)],
    )[0]
    regions = []
    for score, box in zip(detections["scores"].tolist(), detections["boxes"].tolist(), strict=True):
        fractional = normalize_box(box, width, height)
        if fractional is not None and isfinite(score):
            regions.append((score, fractional))
    region = None
    if regions:
        score, fractional = max(regions, key=lambda item: item[0])
        native_width, native_height = native_size
        region = {
            "coordinate_space": "source_pixel", "fractional_box": fractional, "score": score,
            "pixel_box": [to_pixel(value * dimension) for value, dimension, to_pixel in zip(
                fractional, (native_width, native_height, native_width, native_height), (floor, floor, ceil, ceil),
            )],
        }
    return {
        "model": "Grounding DINO Tiny", "checkpoint_revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256,
        "answer": "The box marks the detector's highest-scoring candidate." if region
                  else "The detector did not return a box at the configured score threshold.",
        "parameters": {"device": "cpu", "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD},
        "region": region, "confidence": None,
    }
