"""Bi-temporal SAR log-ratio change detection and cross-sensor structural change detection."""
from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image
from rasterio.windows import Window

from app.services.optical_change import _pixel_area_m2
from app.services.raster_pairs import RasterInput, read_aligned_window, validate_rasters
from app.services.sar_preprocessing import lee_filter

SAR_CHANGE_MODEL = "SatQuery SAR Log-Ratio Change Detector"
CROSS_SENSOR_MODEL = "SatQuery Optical-to-SAR Structural Change"
MODEL_VERSION = "1"


def _to_db_filtered(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    data = np.abs(arr) if np.iscomplexobj(arr) else arr.astype(np.float64, copy=False)
    if not valid.any():
        return np.zeros(data.shape, dtype=np.float32)
    if float(data[valid].min()) >= 0.0 and float(np.percentile(data[valid], 95)) > 0.0:
        db = np.where(valid, 10.0 * np.log10(np.maximum(data, 1e-6)), 0.0)
    else:
        db = np.where(valid, data, 0.0)
    return lee_filter(db, valid, window_size=5)


def predict_sar_change(before: RasterInput, after: RasterInput, threshold_db: float = 3.0) -> dict:
    """Detect backscatter increase and decrease between two dated native SAR GeoTIFFs."""
    validation = validate_rasters("bi_temporal", before, after)
    if before.modality != "sar" or after.modality != "sar":
        raise ValueError("Bi-temporal SAR change requires two dated SAR rasters.")
    primary = validation["assets"][0]
    width, height = primary["width"], primary["height"]

    increase_mask = np.zeros((height, width), dtype=bool)
    decrease_mask = np.zeros((height, width), dtype=bool)
    valid = np.zeros((height, width), dtype=bool)
    tile_size = 1024

    for row_off in range(0, height, tile_size):
        tile_h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            tile_w = min(tile_size, width - col_off)
            first_all, second_all = read_aligned_window(
                "bi_temporal", before, after, Window(col_off, row_off, tile_w, tile_h),
            )
            tile_valid = (
                ~np.ma.getmaskarray(first_all[0]) & ~np.ma.getmaskarray(second_all[0])
                & np.isfinite(first_all[0].data) & np.isfinite(second_all[0].data)
            )
            if not tile_valid.any():
                continue
            db_before = _to_db_filtered(first_all[0].data, tile_valid)
            db_after = _to_db_filtered(second_all[0].data, tile_valid)
            delta = db_after - db_before
            increase_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = (delta >= threshold_db) & tile_valid
            decrease_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = (delta <= -threshold_db) & tile_valid
            valid[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_valid

    inc_px = int(increase_mask.sum())
    dec_px = int(decrease_mask.sum())
    changed_px = inc_px + dec_px
    valid_px = int(valid.sum())
    px_area_m2 = _pixel_area_m2(before.path)
    changed_ha = round(changed_px * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None
    changed_km2 = round(changed_px * px_area_m2 / 1_000_000.0, 6) if px_area_m2 is not None else None

    visual = np.zeros((height, width, 4), dtype=np.uint8)
    visual[increase_mask] = [255, 131, 26, 170]
    visual[decrease_mask] = [0, 200, 255, 170]
    preview_img = Image.fromarray(visual)
    if max(width, height) > 1024:
        scale = 1024 / max(width, height)
        preview_img = preview_img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST)
    output = BytesIO()
    preview_img.save(output, format="PNG")

    answer = (
        f"Detected {changed_px:,} of {valid_px:,} valid SAR pixels ({(changed_px / valid_px):.1%}) with "
        f"|Δσ⁰| ≥ {threshold_db:.1f} dB ({inc_px:,} backscatter increase, {dec_px:,} backscatter drop)."
    )
    if changed_ha is not None:
        answer += f" Estimated area: {changed_ha:.2f} ha ({changed_km2:.4f} km²)."

    return {
        "model": SAR_CHANGE_MODEL,
        "checkpoint_revision": MODEL_VERSION,
        "checkpoint_sha256": None,
        "task": "sar_change",
        "answer": answer,
        "changed_pixel_count": changed_px,
        "increase_pixel_count": inc_px,
        "decrease_pixel_count": dec_px,
        "valid_pixel_count": valid_px,
        "changed_area_ha": changed_ha,
        "changed_area_km2": changed_km2,
        "coordinate_space": "primary_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"threshold_db": threshold_db, "device": "cpu", "alignment": validation["alignment"]},
        "confidence": None,
    }


def predict_cross_sensor_change(optical_before: RasterInput, sar_after: RasterInput, z_threshold: float = 2.0) -> dict:
    """Detect structural gradient-magnitude divergence between an optical observation and a SAR observation."""
    validation = validate_rasters("optical_sar", optical_before, sar_after)
    primary = validation["assets"][0]
    width, height = primary["width"], primary["height"]

    changed_mask = np.zeros((height, width), dtype=bool)
    valid = np.zeros((height, width), dtype=bool)
    tile_size = 1024

    for row_off in range(0, height, tile_size):
        tile_h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            tile_w = min(tile_size, width - col_off)
            opt_all, sar_all = read_aligned_window(
                "optical_sar", optical_before, sar_after, Window(col_off, row_off, tile_w, tile_h),
            )
            tile_valid = (
                ~np.ma.getmaskarray(opt_all[0]) & ~np.ma.getmaskarray(sar_all[0])
                & np.isfinite(opt_all[0].data) & np.isfinite(sar_all[0].data)
            )
            if tile_valid.sum() < 16:
                continue
            opt_arr = np.where(tile_valid, opt_all[0].data.astype(np.float64), 0.0)
            sar_arr = _to_db_filtered(sar_all[0].data, tile_valid).astype(np.float64)
            oy, ox = np.gradient(opt_arr)
            sy, sx = np.gradient(sar_arr)
            og = np.hypot(ox, oy)
            sg = np.hypot(sx, sy)
            og_z = (og - og[tile_valid].mean()) / max(float(og[tile_valid].std()), 1e-6)
            sg_z = (sg - sg[tile_valid].mean()) / max(float(sg[tile_valid].std()), 1e-6)
            diff = np.abs(sg_z - og_z)
            changed_mask[row_off : row_off + tile_h, col_off : col_off + tile_w] = (diff >= z_threshold) & tile_valid
            valid[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_valid

    changed_px = int(changed_mask.sum())
    valid_px = int(valid.sum())
    px_area_m2 = _pixel_area_m2(optical_before.path)
    changed_ha = round(changed_px * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None

    visual = np.zeros((height, width, 4), dtype=np.uint8)
    visual[changed_mask] = [230, 68, 76, 170]
    preview_img = Image.fromarray(visual)
    if max(width, height) > 1024:
        scale = 1024 / max(width, height)
        preview_img = preview_img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST)
    output = BytesIO()
    preview_img.save(output, format="PNG")

    return {
        "model": CROSS_SENSOR_MODEL,
        "checkpoint_revision": MODEL_VERSION,
        "checkpoint_sha256": None,
        "task": "cross_sensor_change",
        "answer": f"Cross-sensor structural divergence flagged {changed_px:,} of {valid_px:,} shared valid pixels ({(changed_px / max(valid_px, 1)):.1%}).",
        "changed_pixel_count": changed_px,
        "valid_pixel_count": valid_px,
        "changed_area_ha": changed_ha,
        "coordinate_space": "optical_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"z_threshold": z_threshold, "device": "cpu", "alignment": validation["alignment"]},
        "confidence": None,
    }
