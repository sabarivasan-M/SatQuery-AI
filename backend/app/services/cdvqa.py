"""General Change Detection Visual Question Answering (CDVQA) over bi-temporal masks and land-cover transitions."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from rasterio.windows import Window

from app.services.directional_change import GAIN, LOSS, predict_native_pair
from app.services.geo_utils import class_percentages, classify_landcover
from app.services.optical_change import _pixel_area_m2, rgb_indices
from app.services.raster_pairs import RasterInput, read_aligned_window, validate_rasters

FORECAST_PATTERN = re.compile(r"\b(will|tomorrow|next year|forecast|predict future)\b")


def _stretch_uint8(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros(band.shape, dtype=np.uint8)
    if not valid.any():
        return out
    low, high = np.percentile(band[valid], [2, 98])
    if high > low:
        out[valid] = np.clip((band[valid] - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    else:
        out[valid] = 127
    return out


def _landcover_transition(before: RasterInput, after: RasterInput) -> dict:
    validation = validate_rasters("bi_temporal", before, after)
    primary = validation["assets"][0]
    w, h = min(1024, primary["width"]), min(1024, primary["height"])
    b_idx = rgb_indices(before.path)
    a_idx = rgb_indices(after.path)
    first_all, second_all = read_aligned_window("bi_temporal", before, after, Window(0, 0, w, h))
    first_rgb = np.stack([_stretch_uint8(first_all[i].data, ~np.ma.getmaskarray(first_all[i])) for i in b_idx], axis=-1)
    second_rgb = np.stack([_stretch_uint8(second_all[i].data, ~np.ma.getmaskarray(second_all[i])) for i in a_idx], axis=-1)
    c1 = classify_landcover(first_rgb)
    c2 = classify_landcover(second_rgb)
    p1 = class_percentages(c1)
    p2 = class_percentages(c2)
    return {
        "t1": p1,
        "t2": p2,
        "deltas": {k: round(p2[k] - p1[k], 2) for k in p1},
    }


def answer_general_cdvqa(
    before: RasterInput,
    after: RasterInput,
    question: str,
    *,
    directional_checkpoint: Path | None = None,
    binary_checkpoint: Path | None = None,
) -> dict:
    """Answer general CDVQA queries (presence, direction, semantic class transition, area, location)."""
    q = (question or "").casefold().strip()
    if not q:
        raise ValueError("Enter a question for bi-temporal CDVQA.")
    if FORECAST_PATTERN.search(q):
        raise ValueError("CDVQA answers questions about observed changes between the two dates, not future forecasts.")

    px_area_m2 = _pixel_area_m2(before.path)
    directional_out = None
    if directional_checkpoint is not None and directional_checkpoint.is_file():
        directional_out = predict_native_pair(before, after, directional_checkpoint, question=question)

    transitions = _landcover_transition(before, after)
    deltas = transitions["deltas"]

    wants_increase = bool(re.search(r"\b(increas|grow|grew|expand|gain|more)\b", q))
    wants_decrease = bool(re.search(r"\b(decreas|shrink|lost|loss|less|declin)\b", q))
    wants_building = bool(re.search(r"\b(build|building|urban|settlement|construct)\b", q))
    wants_area = bool(re.search(r"\b(hectare|ha|sq|km|area|how much|percent|fraction)\b", q))
    wants_loc = bool(re.search(r"\b(where|location|sector)\b", q))

    if wants_building and directional_out is not None:
        gain_px = directional_out["gain_pixels"]
        loss_px = directional_out["loss_pixels"]
        net_px = directional_out["net_building_pixels"]
        if wants_increase and not wants_decrease:
            yn = "Yes" if net_px > 0 else "No"
            ans = f"{yn} — net building change is {net_px:+,} pixels (+{gain_px:,} gain, -{loss_px:,} loss)."
        elif wants_decrease and not wants_increase:
            yn = "Yes" if net_px < 0 else "No"
            ans = f"{yn} — net building change is {net_px:+,} pixels (+{gain_px:,} gain, -{loss_px:,} loss)."
        else:
            ans = directional_out["answer"]
        if wants_loc and "_prediction" in directional_out:
            pred = directional_out["_prediction"]
            val = directional_out["_valid"]
            active = (pred == GAIN) | (pred == LOSS)
            if (active & val).any():
                y_n, x_n = ("upper", "middle", "lower"), ("left", "center", "right")
                counts = [
                    (int(t.sum()), f"{y_n[y]} {x_n[x]}")
                    for y, r in enumerate(np.array_split(active & val, 3, axis=0))
                    for x, t in enumerate(np.array_split(r, 3, axis=1))
                ]
                peak = max(c for c, _ in counts)
                ans += f" Peak building change in: {', '.join(n for c, n in counts if c == peak)}."
    elif any(tok in q for tok in ("vegetat", "crop", "forest", "water", "built", "land cover", "what changed")):
        summary_parts = [f"{k.replace('_', ' ')}: {deltas[k]:+.1f}%" for k in ("builtup", "vegetation", "water", "fallow_or_bare")]
        ans = f"Observed land-cover shifts between dates: {'; '.join(summary_parts)}."
        if wants_area and px_area_m2 is not None:
            ans += f" Pixel resolution area is {px_area_m2:.2f} m²/px."
    else:
        # Fall back to binary optical change or directional summary
        if binary_checkpoint is not None and binary_checkpoint.is_file():
            from app.services.optical_change import predict as predict_binary

            bin_out = predict_binary(before, after, binary_checkpoint)
            return {**bin_out, "task": "cdvqa", "transitions": transitions}
        ans = (
            directional_out["answer"]
            if directional_out is not None
            else f"Land-cover shifts: built-up {deltas['builtup']:+.1f}%, vegetation {deltas['vegetation']:+.1f}%, water {deltas['water']:+.1f}%."
        )

    base = {k: v for k, v in (directional_out or {}).items() if not k.startswith("_")}
    return {
        "model": base.get("model", "SatQuery General CDVQA"),
        "checkpoint_revision": base.get("checkpoint_revision", "1"),
        "checkpoint_sha256": base.get("checkpoint_sha256"),
        "task": "cdvqa",
        "answer": ans,
        "transitions": transitions,
        "mask_png_base64": base.get("mask_png_base64"),
        "parameters": {**base.get("parameters", {}), "device": "cpu", "answer_source": "cdvqa_multiclass_and_directional"},
        "confidence": None,
    }
