"""Generic SAR GRD preprocessing and physical co-registration verification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from app.services.raster_ingestion import inspect_geotiff


def _uniform_box_mean(array: np.ndarray, valid: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute local window mean over valid pixels using integral images."""
    padded_val = np.pad(np.where(valid, array, 0.0), radius, mode="edge")
    padded_cnt = np.pad(valid.astype(np.float64), radius, mode="edge")
    sum_img = np.pad(padded_val, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    cnt_img = np.pad(padded_cnt, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * radius + 1
    h, w = array.shape
    win_sum = sum_img[k : k + h, k : k + w] - sum_img[:h, k : k + w] - sum_img[k : k + h, :w] + sum_img[:h, :w]
    win_cnt = cnt_img[k : k + h, k : k + w] - cnt_img[:h, k : k + w] - cnt_img[k : k + h, :w] + cnt_img[:h, :w]
    safe_cnt = np.maximum(win_cnt, 1.0)
    return win_sum / safe_cnt, win_cnt


def lee_filter(band: np.ndarray, valid: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply an adaptive Lee speckle filter on valid 2D radar pixels."""
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("Lee filter window_size must be an odd integer >= 3.")
    radius = window_size // 2
    img = band.astype(np.float64, copy=False)
    local_mean, _ = _uniform_box_mean(img, valid, radius)
    sq_mean, _ = _uniform_box_mean(img * img, valid, radius)
    local_var = np.maximum(sq_mean - local_mean * local_mean, 0.0)
    noise_var = float(np.median(local_var[valid])) if valid.any() else 0.0
    denom = np.maximum(local_var + noise_var, 1e-12)
    weight = np.where(local_var > noise_var, (local_var - noise_var) / denom, 0.0)
    filtered = local_mean + weight * (img - local_mean)
    return np.where(valid, filtered, 0.0).astype(np.float32)


def preprocess_sar_grd(path: Path, destination: Path | None = None, window_size: int = 5) -> dict:
    """Convert a georeferenced SAR GRD GeoTIFF to speckle-filtered, normalized float32 dB."""
    metadata = inspect_geotiff(path)
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as src:
            raw = src.read(masked=True)
            crs = src.crs
            transform = src.transform
            descriptions = src.descriptions

    processed_bands = []
    valid_all = np.ones((metadata["height"], metadata["width"]), dtype=bool)
    band_stats = []
    for idx in range(raw.shape[0]):
        band = raw[idx]
        arr = np.abs(band.data) if np.iscomplexobj(band.data) else band.data.astype(np.float64, copy=False)
        valid = ~np.ma.getmaskarray(band) & np.isfinite(arr)
        valid_all &= valid
        if not valid.any():
            raise ValueError(f"SAR band {idx + 1} contains no valid pixels.")
        if float(np.nanmin(arr[valid])) >= 0.0 and float(np.nanpercentile(arr[valid], 95)) > 0.0:
            db = np.where(valid, 10.0 * np.log10(np.maximum(arr, 1e-6)), 0.0)
        else:
            db = np.where(valid, arr, 0.0)
        filtered = lee_filter(db, valid, window_size=window_size)
        mean_val = float(filtered[valid].mean())
        std_val = float(filtered[valid].std())
        norm = np.where(valid, (filtered - mean_val) / max(std_val, 1e-6), np.nan).astype(np.float32)
        processed_bands.append(norm)
        band_stats.append({
            "band": idx + 1,
            "description": descriptions[idx] if idx < len(descriptions) else None,
            "db_min": round(float(db[valid].min()), 3),
            "db_max": round(float(db[valid].max()), 3),
            "db_mean": round(float(db[valid].mean()), 3),
        })

    if destination is not None:
        if destination.resolve() == path.resolve():
            raise ValueError("Preprocessed SAR destination must be a separate file path.")
        stacked = np.stack(processed_bands, axis=0)
        with rasterio.open(
            destination, "w", driver="GTiff", height=metadata["height"], width=metadata["width"],
            count=len(processed_bands), dtype="float32", crs=crs, transform=transform, nodata=np.nan,
        ) as dst:
            dst.write(stacked)
            for idx, desc in enumerate(descriptions, start=1):
                if desc:
                    dst.set_band_description(idx, desc)
            dst.update_tags(pipeline="generic_sar_grd", steps="to_db,lee_filter,normalize")

    return {
        "pipeline": "generic_sar_grd",
        "steps": ["to_db", "lee_filter", "normalize"],
        "crs": metadata["crs"],
        "width": metadata["width"],
        "height": metadata["height"],
        "valid_pixels": int(valid_all.sum()),
        "bands": band_stats,
        "output_path": str(destination) if destination is not None else None,
    }


def verify_coregistration(
    primary_path: Path, secondary_path: Path, max_shift: int = 4, sample_edge: int = 256,
) -> dict:
    """Estimate physical spatial alignment between two overlapping georeferenced rasters."""
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(primary_path, driver="GTiff") as first, rasterio.open(secondary_path, driver="GTiff") as second:
            scale = min(1.0, sample_edge / max(first.width, first.height))
            width = max(16, round(first.width * scale))
            height = max(16, round(first.height * scale))
            p_arr = first.read(1, out_shape=(height, width), masked=True, resampling=Resampling.bilinear)
            with WarpedVRT(
                second, crs=first.crs, transform=first.transform, width=first.width, height=first.height,
                resampling=Resampling.bilinear, warp_mem_limit=64,
            ) as warped:
                s_arr = warped.read(1, out_shape=(height, width), masked=True)
            px_res = float(max(first.res)) / scale

    p_valid = ~np.ma.getmaskarray(p_arr) & np.isfinite(p_arr.data)
    s_valid = ~np.ma.getmaskarray(s_arr) & np.isfinite(s_arr.data)
    p_data = np.where(p_valid, np.abs(p_arr.data) if np.iscomplexobj(p_arr.data) else p_arr.data.astype(np.float64), 0.0)
    s_data = np.where(s_valid, np.abs(s_arr.data) if np.iscomplexobj(s_arr.data) else s_arr.data.astype(np.float64), 0.0)

    # Gradient magnitude provides a modality-invariant structural signal for optical-SAR and temporal pairs.
    py, px = np.gradient(p_data)
    sy, sx = np.gradient(s_data)
    p_grad = np.hypot(px, py)
    s_grad = np.hypot(sx, sy)

    margin = min(max_shift, min(height, width) // 4)
    p_roi = p_grad[margin : height - margin, margin : width - margin]
    v_roi = p_valid[margin : height - margin, margin : width - margin]
    if v_roi.sum() < 16 or float(p_roi[v_roi].std()) < 1e-8:
        return {
            "method": "gradient_cross_correlation",
            "status": "uniform_scene",
            "estimated_shift_px": [0, 0],
            "estimated_shift_m": 0.0,
            "zero_shift_correlation": None,
            "peak_correlation": None,
        }

    p_norm = (p_roi[v_roi] - p_roi[v_roi].mean()) / p_roi[v_roi].std()
    best_corr = -1.0
    best_shift = [0, 0]
    zero_corr = 0.0
    for dy in range(-margin, margin + 1):
        for dx in range(-margin, margin + 1):
            s_roi = s_grad[margin + dy : height - margin + dy, margin + dx : width - margin + dx]
            sv_roi = s_valid[margin + dy : height - margin + dy, margin + dx : width - margin + dx]
            both = v_roi & sv_roi
            if both.sum() < 16 or float(s_roi[both].std()) < 1e-8:
                continue
            p_sub = p_roi[both]
            s_sub = s_roi[both]
            if float(p_sub.std()) < 1e-8:
                continue
            p_n = (p_sub - p_sub.mean()) / p_sub.std()
            s_n = (s_sub - s_sub.mean()) / s_sub.std()
            corr = float(np.mean(p_n * s_n))
            if dx == 0 and dy == 0:
                zero_corr = corr
            if corr > best_corr:
                best_corr = corr
                best_shift = [dx, dy]

    shift_px = float(np.hypot(best_shift[0], best_shift[1]))
    shift_m = round(shift_px * px_res, 2)
    status = "aligned" if shift_px <= 1.5 else "misregistered_offset_detected"
    return {
        "method": "gradient_cross_correlation",
        "status": status,
        "estimated_shift_px": best_shift,
        "estimated_shift_m": shift_m,
        "zero_shift_correlation": round(zero_corr, 4),
        "peak_correlation": round(max(best_corr, 0.0), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, help="Optional destination path for preprocessed float32 dB GeoTIFF.")
    parser.add_argument("--window-size", type=int, default=5)
    args = parser.parse_args()
    try:
        result = preprocess_sar_grd(args.path, args.output, args.window_size)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        parser.exit(1, f"SAR preprocessing failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
