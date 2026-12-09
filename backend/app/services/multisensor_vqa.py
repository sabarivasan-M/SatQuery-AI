"""General-purpose SAR and multispectral Visual Question Answering over native GeoTIFF bands."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import rasterio

from app.services.sar_preprocessing import lee_filter

MODEL_NAME_SAR = "SatQuery SAR Backscatter VQA"
MODEL_NAME_MS = "SatQuery Multispectral Index VQA"
MODEL_VERSION = "1"


def _sector_concentrations(mask: np.ndarray, valid: np.ndarray) -> list[str]:
    if not (mask & valid).any():
        return []
    y_names = ("upper", "middle", "lower")
    x_names = ("left", "center", "right")
    counts = [
        (int(tile.sum()), f"{y_names[y]} {x_names[x]}")
        for y, row in enumerate(np.array_split(mask & valid, 3, axis=0))
        for x, tile in enumerate(np.array_split(row, 3, axis=1))
    ]
    peak = max(c for c, _ in counts)
    return [name for c, name in counts if c == peak and c > 0]


def _analyze_sar(path: Path) -> dict:
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as src:
            raw = src.read(masked=True)
            descriptions = [str(d or f"Band {i+1}") for i, d in enumerate(src.descriptions)]
            crs = src.crs.to_string() if src.crs else None
    arr = np.abs(raw[0].data) if np.iscomplexobj(raw[0].data) else raw[0].data.astype(np.float64)
    valid = ~np.ma.getmaskarray(raw[0]) & np.isfinite(arr)
    if not valid.any():
        raise ValueError("SAR raster contains no valid pixels.")
    if float(arr[valid].min()) >= 0.0 and float(np.percentile(arr[valid], 95)) > 0.0:
        db = np.where(valid, 10.0 * np.log10(np.maximum(arr, 1e-6)), 0.0)
    else:
        db = np.where(valid, arr, 0.0)
    filtered = lee_filter(db, valid, window_size=5)
    vals = filtered[valid]
    low_thresh = float(np.percentile(vals, 20))
    water_thresh = min(-15.0, low_thresh) if float(vals.min()) < -10.0 else float(np.percentile(vals, 15))
    urban_thresh = max(-5.0, float(np.percentile(vals, 85))) if float(vals.max()) > -5.0 else float(np.percentile(vals, 85))
    water_mask = (filtered <= water_thresh) & valid
    urban_mask = (filtered >= urban_thresh) & valid
    return {
        "crs": crs,
        "bands": descriptions,
        "valid_pixels": int(valid.sum()),
        "db_mean": round(float(vals.mean()), 2),
        "db_std": round(float(vals.std()), 2),
        "water_fraction": float(water_mask.sum() / valid.sum()),
        "urban_fraction": float(urban_mask.sum() / valid.sum()),
        "water_sectors": _sector_concentrations(water_mask, valid),
        "urban_sectors": _sector_concentrations(urban_mask, valid),
    }


def _find_band(descriptions: list[str], tokens: tuple[str, ...], fallback_idx: int, count: int) -> int:
    for idx, desc in enumerate(descriptions):
        low = desc.casefold()
        if any(tok in low for tok in tokens):
            return idx
    return min(fallback_idx, count - 1)


def _analyze_multispectral(path: Path) -> dict:
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as src:
            raw = src.read(masked=True)
            descriptions = [str(d or f"Band {i+1}") for i, d in enumerate(src.descriptions)]
            crs = src.crs.to_string() if src.crs else None
    if raw.shape[0] < 3:
        raise ValueError("Multispectral VQA requires at least 3 spectral bands.")
    valid = (~np.ma.getmaskarray(raw) & np.isfinite(raw.data)).all(axis=0)
    if not valid.any():
        raise ValueError("Multispectral raster contains no valid pixels.")

    data = raw.data.astype(np.float32)
    b_idx = _find_band(descriptions, ("blue", "b02", "b2"), 0, raw.shape[0])
    g_idx = _find_band(descriptions, ("green", "b03", "b3"), 1, raw.shape[0])
    r_idx = _find_band(descriptions, ("red", "b04", "b4"), 2, raw.shape[0])
    nir_idx = _find_band(descriptions, ("nir", "b08", "b8a", "b8"), min(3, raw.shape[0] - 1), raw.shape[0])

    green, red, nir, blue = data[g_idx], data[r_idx], data[nir_idx], data[b_idx]
    has_nir = raw.shape[0] >= 4
    if has_nir:
        ndvi = np.where(valid, (nir - red) / np.maximum(np.abs(nir + red), 1e-6), 0.0)
        ndwi = np.where(valid, (green - nir) / np.maximum(np.abs(green + nir), 1e-6), 0.0)
        veg_mask = (ndvi > 0.25) & valid
        water_mask = (ndwi > 0.1) & valid
    else:
        ndvi = np.where(valid, (green - red) / np.maximum(np.abs(green + red), 1e-6), 0.0)
        ndwi = np.where(valid, (blue - red) / np.maximum(np.abs(blue + red), 1e-6), 0.0)
        veg_mask = (green > red) & (green > blue) & valid
        water_mask = (blue > red) & (blue > green) & valid

    return {
        "crs": crs,
        "bands": descriptions,
        "has_nir": has_nir,
        "valid_pixels": int(valid.sum()),
        "ndvi_mean": round(float(ndvi[valid].mean()), 3),
        "ndwi_mean": round(float(ndwi[valid].mean()), 3),
        "veg_fraction": float(veg_mask.sum() / valid.sum()),
        "water_fraction": float(water_mask.sum() / valid.sum()),
        "veg_sectors": _sector_concentrations(veg_mask, valid),
        "water_sectors": _sector_concentrations(water_mask, valid),
    }


def answer_multisensor_vqa(path: Path, modality: str, question: str) -> dict:
    """Answer general VQA questions on native SAR or multispectral GeoTIFFs."""
    q = (question or "").casefold().strip()
    if not q:
        raise ValueError("Enter a question for VQA.")

    if modality == "sar":
        stats = _analyze_sar(path)
        wants_loc = bool(re.search(r"\b(where|location|sector)\b", q))
        if any(tok in q for tok in ("water", "flood", "river", "lake", "wetland")):
            ans = (
                f"Low-backscatter pixels consistent with open water/flooding cover "
                f"{stats['water_fraction']:.1%} of valid SAR pixels (mean backscatter {stats['db_mean']} dB)."
            )
            if wants_loc and stats["water_sectors"]:
                ans += f" Highest concentration in: {', '.join(stats['water_sectors'])}."
        elif any(tok in q for tok in ("urban", "built", "building", "settlement", "infrastructure")):
            ans = (
                f"High-backscatter double-bounce pixels consistent with built-up structures cover "
                f"{stats['urban_fraction']:.1%} of valid SAR pixels."
            )
            if wants_loc and stats["urban_sectors"]:
                ans += f" Highest concentration in: {', '.join(stats['urban_sectors'])}."
        else:
            ans = (
                f"SAR scene ({len(stats['bands'])} polarization/band(s): {', '.join(stats['bands'])}) has "
                f"mean backscatter {stats['db_mean']} dB (std {stats['db_std']} dB), with "
                f"{stats['water_fraction']:.1%} low-backscatter (water-like) and "
                f"{stats['urban_fraction']:.1%} high-backscatter (built-up-like) pixels."
            )
        return {
            "model": MODEL_NAME_SAR,
            "checkpoint_revision": MODEL_VERSION,
            "checkpoint_sha256": None,
            "task": "sar_vqa",
            "answer": ans,
            "parameters": {"device": "cpu", "bands": len(stats["bands"]), "crs": stats["crs"]},
            "statistics": stats,
            "confidence": None,
        }

    if modality == "multispectral":
        stats = _analyze_multispectral(path)
        wants_loc = bool(re.search(r"\b(where|location|sector)\b", q))
        if any(tok in q for tok in ("vegetat", "crop", "forest", "ndvi", "green", "agricult")):
            ans = (
                f"Vegetated pixels account for {stats['veg_fraction']:.1%} of valid pixels "
                f"(mean NDVI={stats['ndvi_mean']})."
            )
            if wants_loc and stats["veg_sectors"]:
                ans += f" Concentrated in: {', '.join(stats['veg_sectors'])}."
        elif any(tok in q for tok in ("water", "flood", "river", "lake", "ndwi")):
            ans = (
                f"Water-consistent pixels account for {stats['water_fraction']:.1%} of valid pixels "
                f"(mean NDWI={stats['ndwi_mean']})."
            )
            if wants_loc and stats["water_sectors"]:
                ans += f" Concentrated in: {', '.join(stats['water_sectors'])}."
        else:
            ans = (
                f"Multispectral scene ({len(stats['bands'])} bands) shows {stats['veg_fraction']:.1%} vegetation "
                f"(mean NDVI={stats['ndvi_mean']}) and {stats['water_fraction']:.1%} water-consistent pixels "
                f"(mean NDWI={stats['ndwi_mean']})."
            )
        return {
            "model": MODEL_NAME_MS,
            "checkpoint_revision": MODEL_VERSION,
            "checkpoint_sha256": None,
            "task": "multispectral_vqa",
            "answer": ans,
            "parameters": {"device": "cpu", "bands": len(stats["bands"]), "has_nir": stats["has_nir"]},
            "statistics": stats,
            "confidence": None,
        }

    raise ValueError(f"Unsupported modality '{modality}' for multisensor VQA.")
