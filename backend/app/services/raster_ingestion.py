"""Inspect native GeoTIFF metadata without converting sensor bands."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_DECODED_BYTES = 512 * 1024 * 1024
MAX_BANDS = 32
PREVIEW_EDGE = 1024


def inspect_geotiff(path: Path) -> dict:
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Expected a .tif or .tiff file.")
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_BYTES:
        raise ValueError("Expected a nonempty local TIFF within the file size limit.")

    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as raster:
            if raster.driver != "GTiff":
                raise ValueError("Input must use the GeoTIFF driver.")
            if not 0 < raster.count <= MAX_BANDS:
                raise ValueError("Raster band count is outside the supported limit.")

            decoded_bytes = raster.width * raster.height * sum(
                np.dtype(dtype).itemsize for dtype in raster.dtypes
            )
            if decoded_bytes > MAX_DECODED_BYTES:
                raise ValueError("Raster exceeds the decoded size limit.")

            affine = raster.transform
            coefficients = tuple(affine)[:6]
            if (
                raster.crs is None
                or affine.is_identity
                or not all(math.isfinite(value) for value in coefficients)
                or affine.determinant == 0
            ):
                raise ValueError("Expected a CRS and a usable non-identity affine transform.")

            corners = [
                affine @ pixel
                for pixel in [(0, 0), (raster.width, 0), (raster.width, raster.height),
                              (0, raster.height), (0, 0)]
            ]
            x, y = zip(*corners)
            longitude, latitude = transform(raster.crs, "EPSG:4326", x, y)
            if not all(
                math.isfinite(lon) and math.isfinite(lat) and abs(lon) <= 360 and abs(lat) <= 90
                for lon, lat in zip(longitude, latitude)
            ):
                raise ValueError("Raster corners could not be transformed to valid geographic coordinates.")
            longitude = tuple(((lon + 180.0) % 360.0) - 180.0 if abs(lon) > 180 else lon for lon in longitude)

            bands = []
            for index, (dtype, description, nodata) in enumerate(
                zip(raster.dtypes, raster.descriptions, raster.nodatavals), start=1
            ):
                bands.append({
                    "index": index,
                    "dtype": dtype,
                    "description": description,
                    "nodata": str(nodata) if nodata is not None and not math.isfinite(nodata) else nodata,
                })

            tags = raster.tags()
            provenance = extract_provenance(path, tags, bands)
            return {
                "crs": raster.crs.to_string(),
                "crs_wkt": raster.crs.to_wkt(),
                "affine": coefficients,
                "width": raster.width,
                "height": raster.height,
                "pixel_size_in_crs_units": raster.res,
                "bands": bands,
                "wgs84_corners": list(zip(longitude, latitude)),
                "metadata_tags": tags,
                "provenance": provenance,
            }


_SAR_BAND_TOKENS = {"vv", "vh", "hh", "hv", "sar", "sigma0", "gamma0", "beta0"}
_OPTICAL_BAND_TOKENS = {"red", "green", "blue", "rgb", "b02", "b03", "b04", "b2", "b3", "b4"}


def parse_acquisition_datetime(raw: object) -> datetime | None:
    """Parse common TIFF, GDAL, or STAC datetime strings into timezone-aware UTC."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if re.fullmatch(r"\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}", text):
        text = text.replace(":", "-", 2).replace(" ", "T") + "Z"
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _read_sidecar_metadata(path: Path) -> dict:
    for candidate in (path.with_suffix(".json"), path.with_name(f"{path.name}.json"), path.with_suffix(".stac.json")):
        if candidate.is_file() and candidate.stat().st_size <= 1024 * 1024:
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    return {"path": candidate.name, "data": payload}
            except (OSError, ValueError):
                continue
    return {}


def extract_provenance(path: Path, tags: dict, bands: list[dict], sidecar_payload: dict | None = None) -> dict:
    """Infer sensor modality, platform, and acquisition time from GeoTIFF tags, bands, and optional sidecar."""
    normalized_tags = {str(k).casefold(): str(v).strip() for k, v in (tags or {}).items() if v is not None}
    sidecar = {"path": "uploaded_sidecar", "data": sidecar_payload} if isinstance(sidecar_payload, dict) else _read_sidecar_metadata(path)
    sidecar_data = sidecar.get("data", {})
    properties = sidecar_data.get("properties", {}) if isinstance(sidecar_data.get("properties"), dict) else {}

    acquired_at: datetime | None = None
    acquisition_source: str | None = None
    for key in ("datetime", "start_datetime", "acquired", "acquisition_time", "acquisition_date"):
        dt = parse_acquisition_datetime(properties.get(key) or sidecar_data.get(key))
        if dt is not None:
            acquired_at = dt
            acquisition_source = "stac_sidecar"
            break
    if acquired_at is None:
        for key in ("tifftag_datetime", "acquisition_time", "acquisition_date", "datetime", "date_time", "sensing_time"):
            dt = parse_acquisition_datetime(normalized_tags.get(key))
            if dt is not None:
                acquired_at = dt
                acquisition_source = "geotiff_tags"
                break

    sensor = (
        properties.get("instruments", [None])[0]
        if isinstance(properties.get("instruments"), list) and properties.get("instruments")
        else properties.get("sensor") or sidecar_data.get("sensor") or normalized_tags.get("sensor")
        or normalized_tags.get("instrument") or normalized_tags.get("tifftag_software")
    )
    platform = (
        properties.get("platform") or sidecar_data.get("platform")
        or normalized_tags.get("platform") or normalized_tags.get("satellite")
    )
    pipeline = normalized_tags.get("pipeline")
    band_desc = {str(b.get("description") or "").strip().casefold() for b in bands}

    modality: str | None = None
    modality_source: str | None = None
    sidecar_modality = properties.get("satquery:modality") or sidecar_data.get("modality")
    if isinstance(sidecar_modality, str) and sidecar_modality in {"optical", "multispectral", "sar"}:
        modality = sidecar_modality
        modality_source = "stac_sidecar"
    elif pipeline == "s1_preprocessing" or any(tok in band_desc for tok in _SAR_BAND_TOKENS) or "sar" in str(sensor or "").casefold():
        modality = "sar"
        modality_source = "geotiff_tags"
    elif pipeline == "s2_preprocessing" or (len(bands) > 4 and not any(tok in band_desc for tok in _SAR_BAND_TOKENS)):
        modality = "multispectral"
        modality_source = "geotiff_tags"
    elif len(bands) in (3, 4) or any(tok in band_desc for tok in _OPTICAL_BAND_TOKENS):
        modality = "optical"
        modality_source = "geotiff_tags"

    return {
        "modality": modality,
        "modality_source": modality_source,
        "acquired_at": acquired_at.isoformat() if acquired_at is not None else None,
        "acquisition_source": acquisition_source,
        "sensor": sensor,
        "platform": platform,
        "sidecar": sidecar.get("path"),
    }


def write_preview(path: Path, destination: Path) -> None:
    """Write a bounded display derivative of a checked GeoTIFF."""
    if destination.suffix.lower() != ".png" or destination.resolve() == path.resolve():
        raise ValueError("Preview destination must be a separate PNG path.")
    inspect_geotiff(path)
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path, driver="GTiff") as raster:
            colors = raster.colorinterp
            rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            indexes = [colors.index(channel) + 1 for channel in rgb if channel in colors]
            if len(indexes) != 3:
                indexes = [1]
            scale = min(1.0, PREVIEW_EDGE / max(raster.width, raster.height))
            width = max(1, round(raster.width * scale))
            height = max(1, round(raster.height * scale))
            data = raster.read(
                indexes, out_shape=(len(indexes), height, width),
                masked=True, resampling=Resampling.nearest,
            )

    channels = []
    valid = np.ones((height, width), dtype=bool)
    for band in data:
        values = np.abs(band.data) if np.iscomplexobj(band.data) else band.data
        band_valid = ~np.ma.getmaskarray(band) & np.isfinite(values)
        valid &= band_valid
        display = np.zeros((height, width), dtype=np.uint8)
        if band_valid.any():
            low, high = np.percentile(values[band_valid], [2, 98])
            if high > low:
                display[band_valid] = np.clip(
                    (values[band_valid] - low) * (255 / (high - low)), 0, 255,
                ).astype(np.uint8)
            else:
                display[band_valid] = 127
        channels.append(display)
    if len(channels) == 1:
        channels *= 3
    pixels = np.stack([*channels, valid.astype(np.uint8) * 255], axis=-1)
    with destination.open("xb") as output:
        Image.fromarray(pixels).save(output, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--preview", type=Path, help="Write a display PNG to a new path.")
    args = parser.parse_args()
    try:
        metadata = inspect_geotiff(args.path)
        if args.preview is not None:
            write_preview(args.path, args.preview)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        parser.exit(1, f"GeoTIFF inspection failed: {exc}\n")
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
