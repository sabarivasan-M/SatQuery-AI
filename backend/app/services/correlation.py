"""CorrelationService -- Innovation 2: Cross-Domain Phenomenon Correlation.

Computes a genuine linear trend (numpy polyfit) over the seeded external signal and
checks spatial proximity to the satellite-derived feature of interest. It explicitly
outputs an association-strength score, never a causal claim.
"""

from __future__ import annotations

import math

import numpy as np

from app.db.models import ExternalObservation
from app.services.geo_utils import px_to_lonlat

DEFAULT_PROXIMITY_KM = 2.0
DEMO_RASTER_SIZE = 512


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _extract_lonlat(
    geometry: dict | None,
    region_bbox: list[float] | None,
    raster_size: int = DEMO_RASTER_SIZE,
) -> tuple[float, float] | None:
    if not isinstance(geometry, dict):
        return None
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if gtype == "Point" and isinstance(coords, (list, tuple)) and len(coords) >= 2:
        return float(coords[0]), float(coords[1])
    if gtype == "Polygon" and isinstance(coords, list) and coords and coords[0]:
        ring = coords[0]
        return float(sum(p[0] for p in ring) / len(ring)), float(sum(p[1] for p in ring) / len(ring))
    cx, cy = geometry.get("cx"), geometry.get("cy")
    if cx is not None and cy is not None and region_bbox and len(region_bbox) == 4:
        return px_to_lonlat(float(cx), float(cy), raster_size, region_bbox)
    return None


def correlate_external_signal(
    external_points: list[ExternalObservation],
    feature_px: tuple[float, float] | None = None,
    *,
    feature_geo: dict | tuple[float, float] | None = None,
    region_bbox: list[float] | None = None,
    proximity_km: float = DEFAULT_PROXIMITY_KM,
) -> dict:
    if not external_points:
        return {
            "trend_slope_per_day": 0.0,
            "spatial_overlap": False,
            "support_level": "INSUFFICIENT_DATA",
            "strength": 0.0,
            "narrative": "No external observation data is available for this region.",
            "disclaimer": "Observed association does not independently establish causation.",
        }

    t0 = min(p.observed_at for p in external_points)
    days = np.array([(p.observed_at - t0).total_seconds() / 86400 for p in external_points])
    values = np.array([p.value for p in external_points])

    slope, _intercept = np.polyfit(days, values, 1) if len(days) >= 2 else (0.0, values[0])
    slope = float(slope)

    target_lonlat: tuple[float, float] | None = None
    if isinstance(feature_geo, tuple) and len(feature_geo) == 2:
        target_lonlat = (float(feature_geo[0]), float(feature_geo[1]))
    elif isinstance(feature_geo, dict):
        target_lonlat = _extract_lonlat(feature_geo, region_bbox)
    elif feature_px is not None and region_bbox and len(region_bbox) == 4:
        target_lonlat = px_to_lonlat(float(feature_px[0]), float(feature_px[1]), DEMO_RASTER_SIZE, region_bbox)

    spatial_overlap = False
    min_distance_km: float | None = None
    if target_lonlat is not None:
        tlon, tlat = target_lonlat
        for p in external_points:
            pt_lonlat = _extract_lonlat(p.geometry, region_bbox)
            if pt_lonlat is None:
                continue
            dist_km = _haversine_km(tlon, tlat, pt_lonlat[0], pt_lonlat[1])
            min_distance_km = dist_km if min_distance_km is None else min(min_distance_km, dist_km)
            if dist_km <= proximity_km:
                spatial_overlap = True
    elif feature_px is not None:
        # Fallback when no CRS/bbox is supplied
        fx, fy = feature_px
        for p in external_points:
            geo = p.geometry or {}
            px, py = geo.get("cx"), geo.get("cy")
            if px is not None and py is not None and math.dist((fx, fy), (px, py)) <= 60:
                spatial_overlap = True
                break

    trend_strength = min(1.0, abs(slope) / 0.5)  # normalize: +0.5 units/day saturates strength
    strength = round((trend_strength * 0.6 + (0.4 if spatial_overlap else 0.0)), 3)

    if spatial_overlap and trend_strength > 0.3:
        support_level = "POSSIBLE_ASSOCIATION"
    elif spatial_overlap or trend_strength > 0.3:
        support_level = "WEAK_ASSOCIATION"
    else:
        support_level = "NO_ASSOCIATION_OBSERVED"

    direction = "rising" if slope > 0.02 else ("falling" if slope < -0.02 else "flat")
    narrative = (
        f"The external signal ({external_points[0].source}) shows a {direction} trend "
        f"({slope:+.2f} {external_points[0].unit}/day) over the observed window"
        + (", spatially coincident with the satellite-derived feature of interest." if spatial_overlap
           else ", with no confirmed spatial coincidence to the satellite-derived feature.")
    )

    return {
        "trend_slope_per_day": round(slope, 4),
        "spatial_overlap": spatial_overlap,
        "support_level": support_level,
        "strength": strength,
        "narrative": narrative,
        "disclaimer": "Observed association does not independently establish causation.",
    }
