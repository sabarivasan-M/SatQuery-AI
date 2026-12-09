"""Trained binary change segmentation for paired optical RGB observations."""
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window

from app.services.eurosat_adaptation import checksum
from app.services.raster_pairs import RasterInput, read_aligned_window, validate_rasters

MODEL_NAME = "SatQuery OSCD optical change CNN"
MODEL_VERSION = "1"
CHANGE_QUESTION_FORMS = {
    "presence": re.compile(r"(?:is there (?:any |a )?(?:potential |possible )?change|did anything change|has anything changed)"),
    "location": re.compile(r"(?:where (?:is|are) (?:the )?(?:possible |potential |predicted )?changes?|where did (?:the )?change occur)"),
    "coverage": re.compile(r"(?:how much(?: of the image)? changed|how many pixels changed|what (?:percentage|fraction) (?:of (?:the image|valid pixels) )?changed)"),
}


def change_question_intent(question: str) -> str:
    normalized = " ".join(question.casefold().strip().rstrip("?.").split())
    normalized = re.sub(r" (?:in (?:the|these) images|between (?:the |these )?two dates)$", "", normalized)
    for intent, pattern in CHANGE_QUESTION_FORMS.items():
        if pattern.fullmatch(normalized):
            return intent
    raise ValueError("Ask whether any pixels changed, where change occurred, or what percentage of the image changed.")


def answer_change_question(intent: str, mask: np.ndarray, valid: np.ndarray) -> str:
    changed = int(np.count_nonzero(mask & valid))
    if intent == "coverage":
        total = int(np.count_nonzero(valid))
        return f"The model marked {changed:,} of {total:,} shared valid pixels ({changed / total:.1%}) as potentially changed."
    if not changed:
        return "The model did not flag any of the shared valid pixels as potentially changed."
    if intent == "presence":
        return "The model flagged pixels as potentially changed."
    names_y = ("upper", "middle", "lower")
    names_x = ("left", "center", "right")
    sectors = [(int(part.sum()), f"{names_y[y]} {names_x[x]}")
               for y, row in enumerate(np.array_split(mask & valid, 3, axis=0))
               for x, part in enumerate(np.array_split(row, 3, axis=1))]
    peak = max(count for count, _ in sectors)
    names = [name for count, name in sectors if count == peak]
    return f"The highest counts of flagged pixels are in these image sectors: {', '.join(names)}."


def model():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 24, 3, padding=2, dilation=2), nn.ReLU(),
        nn.Conv2d(24, 16, 3, padding=4, dilation=4), nn.ReLU(),
        nn.Conv2d(16, 1, 1),
    )


def pair_features(before: np.ndarray, after: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if before.shape != after.shape or before.shape != (3, *valid.shape) or not valid.any():
        raise ValueError("Change detection requires two matching RGB grids with shared valid pixels.")
    first = np.zeros(before.shape, dtype=np.float32)
    second = np.zeros_like(first)
    for channel, (earlier, later) in enumerate(zip(before, after, strict=True)):
        # One stretch per band for both dates preserves brightness differences.
        low, high = np.percentile(np.concatenate([earlier[valid], later[valid]]), [2, 98])
        if high > low:
            first[channel, valid] = np.clip((earlier[valid] - low) / (high - low), 0, 1)
            second[channel, valid] = np.clip((later[valid] - low) / (high - low), 0, 1)
    return np.concatenate([np.abs(second - first), (first + second) * 0.5])


def rgb_indices(path: Path) -> list[int]:
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as source:
            colors = source.colorinterp
            required = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            if not all(color in colors for color in required):
                raise ValueError("Both source rasters require explicit RGB band interpretations.")
            return [colors.index(color) for color in required]


def _pixel_area_m2(path: Path) -> float | None:
    """Compute approximate ground area per pixel in square meters from native CRS and resolution."""
    import math

    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as source:
            if source.crs is None:
                return None
            rx, ry = source.res
            if source.crs.is_projected:
                raw_factor = getattr(source.crs, "linear_units_factor", None)
                if isinstance(raw_factor, tuple) and len(raw_factor) >= 2:
                    factor = float(raw_factor[1])
                elif isinstance(raw_factor, (int, float)):
                    factor = float(raw_factor)
                else:
                    factor = 1.0
                return float(abs(rx * ry) * (factor ** 2))
            if source.crs.is_geographic:
                bounds = source.bounds
                mid_lat = 0.5 * (bounds.bottom + bounds.top)
                m_per_deg_lat = 110_574.0
                m_per_deg_lon = 111_320.0 * max(0.01, math.cos(math.radians(mid_lat)))
                return float(abs(rx) * m_per_deg_lon * abs(ry) * m_per_deg_lat)
    return None


@lru_cache(maxsize=2)
def _load_change_model(checkpoint: Path):
    import torch

    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("version") != MODEL_VERSION or not 0 < saved["threshold"] < 1:
        raise ValueError("Incompatible optical change checkpoint.")
    trained = model().eval()
    trained.load_state_dict(saved["state_dict"], strict=True)
    return trained, saved["threshold"]


def predict(before: RasterInput, after: RasterInput, checkpoint: Path, question: str | None = None) -> dict:
    import torch

    intent = change_question_intent(question) if question is not None else None
    validation = validate_rasters("bi_temporal", before, after)
    primary = validation["assets"][0]
    if before.modality not in {"optical", "multispectral"}:
        raise ValueError("This change model requires optical RGB inputs.")
    width, height = primary["width"], primary["height"]
    before_rgb_idx = rgb_indices(before.path)
    after_rgb_idx = rgb_indices(after.path)

    trained, threshold = _load_change_model(checkpoint.resolve())

    mask = np.zeros((height, width), dtype=bool)
    valid = np.zeros((height, width), dtype=bool)
    tile_size = 1024
    for row_off in range(0, height, tile_size):
        tile_h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            tile_w = min(tile_size, width - col_off)
            first_all, second_all = read_aligned_window(
                "bi_temporal", before, after, Window(col_off, row_off, tile_w, tile_h),
            )
            first, second = first_all[before_rgb_idx], second_all[after_rgb_idx]
            tile_valid = (
                ~np.ma.getmaskarray(first).any(axis=0) & ~np.ma.getmaskarray(second).any(axis=0)
                & np.isfinite(first.data).all(axis=0) & np.isfinite(second.data).all(axis=0)
            )
            if not tile_valid.any():
                continue
            features = pair_features(first.data, second.data, tile_valid)
            with torch.inference_mode():
                scores = trained(torch.from_numpy(features)[None]).sigmoid()[0, 0].numpy()
            mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = (scores >= threshold) & tile_valid
            valid[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_valid

    pixels = int(mask.sum())
    count = int(valid.sum())
    y, x = np.nonzero(mask)
    bounds = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if pixels else None

    px_area_m2 = _pixel_area_m2(before.path)
    changed_area_ha = round(pixels * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None
    changed_area_km2 = round(pixels * px_area_m2 / 1_000_000.0, 6) if px_area_m2 is not None else None
    valid_area_ha = round(count * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None

    visual = np.zeros((height, width, 4), dtype=np.uint8)
    visual[mask] = [255, 131, 26, 170]
    preview_img = Image.fromarray(visual)
    if max(width, height) > 1024:
        scale = 1024 / max(width, height)
        preview_img = preview_img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST)
    output = BytesIO()
    preview_img.save(output, format="PNG")
    answer = answer_change_question(intent or "coverage", mask, valid)
    if changed_area_ha is not None and intent is None:
        answer += f" Estimated changed area: {changed_area_ha:.2f} ha ({changed_area_km2:.4f} km²)."
    result = {
        "model": MODEL_NAME, "checkpoint_revision": MODEL_VERSION, "checkpoint_sha256": checksum(checkpoint),
        "answer": answer, "changed_pixel_count": pixels, "valid_pixel_count": count,
        "changed_area_ha": changed_area_ha, "changed_area_km2": changed_area_km2, "valid_area_ha": valid_area_ha,
        "extent_pixel_box": bounds, "coordinate_space": "primary_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"threshold": threshold, "device": "cpu", "alignment": validation["alignment"],
                       "pixel_area_m2": round(px_area_m2, 3) if px_area_m2 is not None else None},
        "confidence": None,
    }
    if intent is not None:
        result["parameters"]["question_intent"] = intent
        result["parameters"]["answer_source"] = "trained_change_mask"
    return result
