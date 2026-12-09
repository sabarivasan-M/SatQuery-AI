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


@lru_cache(maxsize=2)
def _load(checkpoint: Path, device: str = "cpu"):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    if checksum(checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Grounding DINO checkpoint does not match the pinned upstream weights.")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).eval().to(device)
    return model, processor


def normalize_box(box: list[float], width: int, height: int) -> list[float] | None:
    if width < 1 or height < 1 or len(box) != 4 or not all(isfinite(value) for value in box):
        return None
    fractional = [min(1.0, max(0.0, value / size))
                  for value, size in zip(box, (width, height, width, height))]
    left, top, right, bottom = fractional
    return fractional if left < right and top < bottom else None


def _box_iou(a: list[float], b: list[float]) -> float:
    inter_x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_x * inter_y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(candidates: list[tuple[float, list[float]]], iou_threshold: float = 0.5, max_boxes: int = 10) -> list[tuple[float, list[float]]]:
    """Deduplicate overlapping candidate boxes by descending confidence score."""
    kept: list[tuple[float, list[float]]] = []
    for score, box in sorted(candidates, key=lambda item: item[0], reverse=True):
        if all(_box_iou(box, existing_box) < iou_threshold for _, existing_box in kept):
            kept.append((score, box))
            if len(kept) >= max_boxes:
                break
    return kept


def _to_pixel_region(score: float, fractional: list[float], native_size: tuple[int, int]) -> dict:
    native_width, native_height = native_size
    return {
        "coordinate_space": "source_pixel",
        "fractional_box": fractional,
        "score": score,
        "pixel_box": [to_pixel(value * dimension) for value, dimension, to_pixel in zip(
            fractional, (native_width, native_height, native_width, native_height), (floor, floor, ceil, ceil),
        )],
    }


def detect_region(
    image_path: Path, checkpoint: Path, query: str, native_size: tuple[int, int],
    *, device: str = "cpu", tiled: bool = False, max_boxes: int = 10, nms_iou: float = 0.5,
) -> dict:
    import torch

    phrase = query.casefold().strip().rstrip(".?!").strip()
    if not phrase or len(phrase) > 250:
        raise ValueError("Enter a referring phrase of at most 250 characters.")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    model, processor = _load(checkpoint.resolve(), device)

    crops: list[tuple[Image.Image, tuple[float, float, float, float]]] = [(image, (0.0, 0.0, 1.0, 1.0))]
    if tiled and min(width, height) >= 64:
        # 2x2 overlapping tiles (60% extent per tile) improve small-object recall in large scenes.
        for ty in (0.0, 0.4):
            for tx in (0.0, 0.4):
                x0, y0 = round(tx * width), round(ty * height)
                x1, y1 = round(min(1.0, tx + 0.6) * width), round(min(1.0, ty + 0.6) * height)
                crops.append((image.crop((x0, y0, x1, y1)), (x0 / width, y0 / height, x1 / width, y1 / height)))

    raw_candidates: list[tuple[float, list[float]]] = []
    for crop_img, (cx0, cy0, cx1, cy1) in crops:
        cw, ch = crop_img.size
        inputs = processor(images=crop_img, text=f"{phrase}.", return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        detections = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[(ch, cw)],
        )[0]
        for score, box in zip(detections["scores"].tolist(), detections["boxes"].tolist(), strict=True):
            fractional = normalize_box(box, cw, ch)
            if fractional is not None and isfinite(score):
                mapped = [
                    cx0 + fractional[0] * (cx1 - cx0),
                    cy0 + fractional[1] * (cy1 - cy0),
                    cx0 + fractional[2] * (cx1 - cx0),
                    cy0 + fractional[3] * (cy1 - cy0),
                ]
                raw_candidates.append((score, mapped))

    kept = nms_boxes(raw_candidates, iou_threshold=nms_iou, max_boxes=max_boxes)
    regions = [_to_pixel_region(score, frac, native_size) for score, frac in kept]
    region = regions[0] if regions else None
    return {
        "model": "Grounding DINO Tiny", "checkpoint_revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA256,
        "answer": f"The detector returned {len(regions)} candidate box(es)." if len(regions) > 1
                  else ("The box marks the detector's highest-scoring candidate." if region
                        else "The detector did not return a box at the configured score threshold."),
        "parameters": {"device": device, "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD, "tiled": tiled},
        "region": region, "regions": regions, "confidence": None,
    }
