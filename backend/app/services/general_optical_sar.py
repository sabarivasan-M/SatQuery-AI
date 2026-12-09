"""General-purpose Optical-SAR fusion for Sentinel, Cartosat-2S, and RISAT GeoTIFF pairs."""
from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window

from app.services.optical_change import _pixel_area_m2
from app.services.optical_sar_fusion import (
    answer_cross_modal_question,
    extract_conflict_hotspots,
    sensor_comparison,
)
from app.services.raster_pairs import RasterInput, read_aligned_window, validate_rasters
from app.services.sar_preprocessing import lee_filter

MODEL_NAME = "SatQuery General Optical–SAR Fusion"
MODEL_VERSION = "1"

SENSOR_PROFILES = {
    "sentinel": {"optical_bands": "B02/B03/B04/B08", "sar_band": "C-band VV/VH", "sar_water_pct": 20, "sar_builtup_pct": 85},
    "cartosat_risat": {"optical_bands": "Cartosat-2S MX/PAN", "sar_band": "RISAT C/L-band HH/HV/VV", "sar_water_pct": 18, "sar_builtup_pct": 82},
}


def _detect_profile(optical_meta: dict, sar_meta: dict, requested: str) -> str:
    if requested in SENSOR_PROFILES:
        return requested
    tags = " ".join(str(v) for v in (optical_meta.get("metadata_tags") or {}).values()).casefold()
    sar_tags = " ".join(str(v) for v in (sar_meta.get("metadata_tags") or {}).values()).casefold()
    if "cartosat" in tags or "risat" in sar_tags or "isro" in (tags + sar_tags):
        return "cartosat_risat"
    return "sentinel"


def _find_band(descriptions: list[str], tokens: tuple[str, ...], fallback: int, count: int) -> int:
    for idx, desc in enumerate(descriptions):
        low = desc.casefold()
        if any(tok in low for tok in tokens):
            return idx
    return min(fallback, count - 1)


def _sar_db(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    data = np.abs(arr) if np.iscomplexobj(arr) else arr.astype(np.float64, copy=False)
    if not valid.any():
        return np.zeros(data.shape, dtype=np.float32)
    if float(data[valid].min()) >= 0.0 and float(np.percentile(data[valid], 95)) > 0.0:
        db = np.where(valid, 10.0 * np.log10(np.maximum(data, 1e-6)), 0.0)
    else:
        db = np.where(valid, data, 0.0)
    return lee_filter(db, valid, window_size=5)


def predict_general_optical_sar(
    optical: RasterInput,
    sar: RasterInput,
    *,
    task: Literal["flood_mapping", "builtup_mapping"] = "flood_mapping",
    sensor_profile: Literal["auto", "sentinel", "cartosat_risat"] = "auto",
    question: str | None = None,
) -> dict:
    """Run non-STURM optical-SAR flood or built-up mapping on aligned native GeoTIFFs."""
    validation = validate_rasters("optical_sar", optical, sar)
    opt_meta, sar_meta = validation["assets"]
    profile_key = _detect_profile(opt_meta, sar_meta, sensor_profile)
    profile = SENSOR_PROFILES[profile_key]

    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(optical.path, driver="GTiff") as src:
            opt_desc = [str(d or f"B{i+1}") for i, d in enumerate(src.descriptions)]
            opt_count = src.count

    width, height = opt_meta["width"], opt_meta["height"]
    b_idx = _find_band(opt_desc, ("blue", "b02", "b2"), 0, opt_count)
    g_idx = _find_band(opt_desc, ("green", "b03", "b3"), min(1, opt_count - 1), opt_count)
    r_idx = _find_band(opt_desc, ("red", "b04", "b4"), min(2, opt_count - 1), opt_count)
    nir_idx = _find_band(opt_desc, ("nir", "b08", "b4_nir"), min(3, opt_count - 1), opt_count)
    has_nir = opt_count >= 4

    opt_mask = np.zeros((height, width), dtype=bool)
    sar_mask = np.zeros((height, width), dtype=bool)
    fused_mask = np.zeros((height, width), dtype=bool)
    valid = np.zeros((height, width), dtype=bool)

    tile_size = 1024
    for row_off in range(0, height, tile_size):
        tile_h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            tile_w = min(tile_size, width - col_off)
            opt_all, sar_all = read_aligned_window(
                "optical_sar", optical, sar, Window(col_off, row_off, tile_w, tile_h),
            )
            tile_valid = (
                ~np.ma.getmaskarray(opt_all).any(axis=0)
                & ~np.ma.getmaskarray(sar_all[0])
                & np.isfinite(opt_all.data).all(axis=0)
                & np.isfinite(sar_all[0].data)
            )
            if not tile_valid.any():
                continue

            opt_f = opt_all.data.astype(np.float32)
            sar_db = _sar_db(sar_all[0].data, tile_valid)

            if task == "flood_mapping":
                if has_nir:
                    ndwi = (opt_f[g_idx] - opt_f[nir_idx]) / np.maximum(np.abs(opt_f[g_idx] + opt_f[nir_idx]), 1e-6)
                    t_opt = (ndwi > 0.08) & tile_valid
                else:
                    t_opt = (opt_f[b_idx] > opt_f[r_idx]) & (opt_f[b_idx] > opt_f[g_idx]) & tile_valid
                sar_cut = float(np.percentile(sar_db[tile_valid], profile["sar_water_pct"]))
                t_sar = (sar_db <= sar_cut) & tile_valid
                t_fused = (t_opt & t_sar) | (t_sar & (sar_db <= float(np.percentile(sar_db[tile_valid], 10))))
            else:  # builtup_mapping
                rgb = np.stack([opt_f[r_idx], opt_f[g_idx], opt_f[b_idx]], axis=-1)
                mx = rgb.max(axis=-1)
                mn = rgb.min(axis=-1)
                sat = (mx - mn) / np.maximum(mx, 1e-6)
                bright = rgb.mean(axis=-1)
                bright_cut = float(np.percentile(bright[tile_valid], 50))
                if has_nir:
                    ndvi = (opt_f[nir_idx] - opt_f[r_idx]) / np.maximum(np.abs(opt_f[nir_idx] + opt_f[r_idx]), 1e-6)
                    t_opt = (sat < 0.28) & (bright >= bright_cut) & (ndvi < 0.25) & tile_valid
                else:
                    t_opt = (sat < 0.28) & (bright >= bright_cut) & tile_valid
                sar_cut = float(np.percentile(sar_db[tile_valid], profile["sar_builtup_pct"]))
                t_sar = (sar_db >= sar_cut) & tile_valid
                t_fused = (t_opt & t_sar) | (t_sar & (sar_db >= float(np.percentile(sar_db[tile_valid], 92))))

            opt_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = t_opt
            sar_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = t_sar
            fused_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = t_fused & tile_valid
            valid[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_valid

    comparison = sensor_comparison(opt_mask, sar_mask, valid)
    hotspots = extract_conflict_hotspots(opt_mask, sar_mask, valid)
    fused_px = int(fused_mask.sum())
    valid_px = int(valid.sum())
    px_area_m2 = _pixel_area_m2(optical.path)
    area_ha = round(fused_px * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None
    area_km2 = round(fused_px * px_area_m2 / 1_000_000.0, 6) if px_area_m2 is not None else None

    visual = np.zeros((height, width, 4), dtype=np.uint8)
    visual[fused_mask] = [255, 131, 26, 170] if task == "builtup_mapping" else [0, 200, 255, 150]
    preview_img = Image.fromarray(visual)
    if max(width, height) > 1024:
        scale = 1024 / max(width, height)
        preview_img = preview_img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST)
    output = BytesIO()
    preview_img.save(output, format="PNG")

    if question is not None:
        answer = answer_cross_modal_question(question, fused_mask, opt_mask, sar_mask, valid)
    else:
        label = "built-up structures" if task == "builtup_mapping" else "possible flooding"
        answer = f"Fused {profile_key} optical–SAR mapping flagged {fused_px:,} of {valid_px:,} valid pixels ({fused_px / max(valid_px, 1):.1%}) as {label}."
        if area_ha is not None:
            answer += f" Estimated area: {area_ha:.2f} ha ({area_km2:.4f} km²)."

    return {
        "model": MODEL_NAME,
        "checkpoint_revision": MODEL_VERSION,
        "checkpoint_sha256": None,
        "task": task,
        "sensor_profile": profile_key,
        "answer": answer,
        "flood_pixel_count" if task == "flood_mapping" else "builtup_pixel_count": fused_px,
        "valid_pixel_count": valid_px,
        "area_ha": area_ha,
        "area_km2": area_km2,
        "sensor_comparison": comparison,
        "conflict_hotspots": hotspots,
        "coordinate_space": "optical_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"device": "cpu", "sensor_profile": profile_key, "alignment": validation["alignment"]},
        "confidence": None,
    }
