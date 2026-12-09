"""Validate native raster pairs on a common affine grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window

from app.services.raster_ingestion import inspect_geotiff, parse_acquisition_datetime
from app.services.sar_preprocessing import verify_coregistration

Modality = Literal["optical", "multispectral", "sar"]
PAIR_MIN_COVERAGE = 0.85
MASK_EDGE = 1024


@dataclass(frozen=True)
class RasterInput:
    path: Path
    modality: Modality | None = None
    acquired_at: datetime | None = None


def _validity_grid(path: Path) -> tuple:
    with rasterio.open(path, driver="GTiff") as dataset:
        scale = min(1.0, MASK_EDGE / max(dataset.width, dataset.height))
        width = max(1, round(dataset.width * scale))
        height = max(1, round(dataset.height * scale))
        mask = dataset.dataset_mask(out_shape=(height, width), resampling=Resampling.nearest)
        transform = dataset.transform @ Affine.scale(dataset.width / width, dataset.height / height)
        return mask, transform, dataset.crs


def _coverage(reference: tuple, other: tuple) -> float:
    reference_mask, reference_affine, reference_crs = reference
    other_mask, other_affine, other_crs = other
    if not reference_mask.any():
        return 0.0
    projected = np.zeros_like(reference_mask)
    reproject(
        other_mask, projected, src_transform=other_affine, src_crs=other_crs,
        dst_transform=reference_affine, dst_crs=reference_crs,
        src_nodata=0, dst_nodata=0, resampling=Resampling.nearest,
    )
    return float(np.count_nonzero((reference_mask > 0) & (projected > 0)) / np.count_nonzero(reference_mask))


def validate_rasters(mode: str, primary: RasterInput, secondary: RasterInput | None) -> dict:
    if mode not in {"single_image", "bi_temporal", "optical_sar"}:
        raise ValueError("Unsupported analysis mode.")
    if (mode == "single_image") != (secondary is None):
        raise ValueError("Single-image analysis needs one raster and pair analysis needs two.")

    rasters = [primary] if secondary is None else [primary, secondary]
    for item in rasters:
        if item.modality is not None and item.modality not in {"optical", "multispectral", "sar"}:
            raise ValueError("Unsupported sensor modality.")
        if item.acquired_at is not None and item.acquired_at.utcoffset() is None:
            raise ValueError("Acquisition timestamps must include a time zone.")

    if secondary is not None and mode == "optical_sar":
        if primary.modality is not None and primary.modality not in {"optical", "multispectral"}:
            raise ValueError("Optical–SAR mode requires optical or multispectral first and SAR second.")
        if secondary.modality is not None and secondary.modality != "sar":
            raise ValueError("Optical–SAR mode requires optical or multispectral first and SAR second.")
    if secondary is not None and mode == "bi_temporal":
        if primary.modality is not None and secondary.modality is not None and primary.modality != secondary.modality:
            raise ValueError("Temporal rasters must have matching modality.")
        if primary.acquired_at is not None and secondary.acquired_at is not None and primary.acquired_at >= secondary.acquired_at:
            raise ValueError("Temporal analysis requires explicit, strictly increasing acquisition times.")

    assets = []
    resolved_modalities: list[str] = []
    resolved_times: list[datetime | None] = []
    for item in rasters:
        metadata = inspect_geotiff(item.path)
        provenance = metadata.get("provenance") or {}
        modality = item.modality or provenance.get("modality")
        if modality not in {"optical", "multispectral", "sar"}:
            raise ValueError("Sensor modality could not be inferred from raster tags or sidecar; specify it explicitly.")
        modality_source = (
            provenance["modality_source"]
            if (item.modality is None or item.modality == provenance.get("modality")) and provenance.get("modality_source")
            else "user_provided"
        )
        acquired_at = item.acquired_at or parse_acquisition_datetime(provenance.get("acquired_at"))
        acquisition_source = (
            "user_provided"
            if item.acquired_at is not None
            else provenance.get("acquisition_source")
        )
        resolved_modalities.append(modality)
        resolved_times.append(acquired_at)
        assets.append({
            **metadata,
            "modality": modality,
            "modality_source": modality_source,
            "acquired_at": acquired_at.isoformat() if acquired_at is not None else None,
            "acquisition_source": acquisition_source,
        })
    result = {"mode": mode, "assets": assets, "alignment": None}
    if secondary is None:
        return result

    if mode == "optical_sar":
        if resolved_modalities[0] not in {"optical", "multispectral"} or resolved_modalities[1] != "sar":
            raise ValueError("Optical–SAR mode requires optical or multispectral first and SAR second.")
    if mode == "bi_temporal":
        if resolved_modalities[0] != resolved_modalities[1]:
            raise ValueError("Temporal rasters must have matching modality.")
        if resolved_times[0] is None or resolved_times[1] is None or resolved_times[0] >= resolved_times[1]:
            raise ValueError("Temporal analysis requires explicit, strictly increasing acquisition times.")

    first, second = assets
    if mode == "bi_temporal" and [band["description"] for band in first["bands"]] != [
        band["description"] for band in second["bands"]
    ]:
        raise ValueError("Temporal rasters must have matching band layouts.")
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        first_grid, second_grid = [_validity_grid(item.path) for item in rasters]
        coverage = [_coverage(first_grid, second_grid), _coverage(second_grid, first_grid)]
    if min(coverage) < PAIR_MIN_COVERAGE:
        raise ValueError("Raster pair has insufficient shared valid coverage.")
    same_grid = all(first[key] == second[key] for key in ("crs_wkt", "affine", "width", "height"))
    coregistration = verify_coregistration(primary.path, secondary.path)
    result["alignment"] = {
        "same_native_grid": same_grid,
        "primary_coverage": coverage[0],
        "secondary_coverage": coverage[1],
        "minimum_coverage": PAIR_MIN_COVERAGE,
        "reference_grid": {key: first[key] for key in ("crs_wkt", "affine", "width", "height")},
        "method": "bounded_reprojected_validity_masks",
        "coregistration": coregistration,
    }
    return result


def read_aligned_window(
    mode: Literal["bi_temporal", "optical_sar"], primary: RasterInput, secondary: RasterInput,
    window: Window,
) -> tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    """Read all native bands on the primary grid for a bounded pixel window."""
    if mode not in {"bi_temporal", "optical_sar"}:
        raise ValueError("Alignment requires a supported pair mode.")
    validated = validate_rasters(mode, primary, secondary)
    reference = validated["assets"][0]
    if (
        not all(value == int(value) for value in window.flatten())
        or not (0 < window.width <= MASK_EDGE and 0 < window.height <= MASK_EDGE)
        or not (0 <= window.col_off <= reference["width"] - window.width)
        or not (0 <= window.row_off <= reference["height"] - window.height)
    ):
        raise ValueError("The window must use whole pixels within the primary raster.")
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(primary.path, driver="GTiff") as first, rasterio.open(
            secondary.path, driver="GTiff",
        ) as second:
            primary_values = first.read(window=window, masked=True)
            if validated["alignment"]["same_native_grid"]:
                return primary_values, second.read(window=window, masked=True)
            with WarpedVRT(
                second, crs=first.crs, transform=first.transform, width=first.width, height=first.height,
                resampling=Resampling.nearest, warp_mem_limit=64,
                add_alpha=ColorInterp.alpha not in second.colorinterp,
            ) as projected:
                secondary_values = projected.read(second.indexes, window=window, masked=True)
                alpha_index = projected.colorinterp.index(ColorInterp.alpha) + 1
                valid = projected.read(alpha_index, window=window) > 0
                secondary_values.mask = np.ma.getmaskarray(secondary_values) | ~valid
    return primary_values, secondary_values
