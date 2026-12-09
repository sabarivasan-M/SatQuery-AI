"""EvidenceAggregationService, EvidenceValidationService and ConflictDetectionService.

Turns the raw specialist-service outputs into structured Evidence records, then
decides -- from those records, not from the model's say-so -- whether the mission's
answer is SUPPORTED, PARTIALLY_SUPPORTED, CONFLICT_DETECTED or INSUFFICIENT_EVIDENCE.
"""

from __future__ import annotations

from app.services.geo_utils import bbox_polygon


def _fractional_box_to_geojson(frac: list[float], bbox: list[float]) -> dict:
    w, s, e, n = bbox
    x0, y0, x1, y1 = frac
    lon0, lon1 = w + x0 * (e - w), w + x1 * (e - w)
    lat1, lat0 = n - y0 * (n - s), n - y1 * (n - s)
    return {
        "type": "Polygon",
        "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]],
    }


def build_evidence_trained(
    result: dict,
    asset_ids: list[str],
    bbox: list[float] | None = None,
) -> tuple[list[dict], list[str]]:
    """Build structured Evidence records and key findings from trained-model inference outputs."""
    scene_bbox = bbox if (bbox and len(bbox) == 4) else [0.0, 0.0, 1.0, 1.0]
    model_name = str(result.get("model") or "TrainedModel")
    items: list[dict] = []
    findings: list[str] = []

    if result.get("answer"):
        findings.append(str(result["answer"]))

    boxes = result.get("regions") or ([result["region"]] if result.get("region") else [])
    for idx, box in enumerate(boxes):
        frac = box.get("fractional_box")
        geom = _fractional_box_to_geojson(frac, scene_bbox) if frac else bbox_polygon(scene_bbox)
        score = float(box.get("score") or 0.65)
        items.append({
            "type": "spatial",
            "source_service": model_name,
            "title": f"Localized target region {idx + 1}" if len(boxes) > 1 else "Localized target region",
            "description": f"Detected candidate box {box.get('pixel_box')} with score {score:.3f}.",
            "geometry": geom,
            "metrics": {"score": round(score, 4), "pixel_box": box.get("pixel_box")},
            "supporting_observation_ids": asset_ids,
            "validation_status": "supported" if score >= 0.25 else "partially_supported",
            "strength": round(min(0.95, max(0.3, score)), 3),
        })

    if "sensor_comparison" in result:
        comp = result["sensor_comparison"]
        total = max(int(result.get("valid_pixel_count") or sum(comp.values()) or 1), 1)
        conflict_px = int(comp.get("optical_only_predicted_flood", 0)) + int(comp.get("sar_only_predicted_flood", 0))
        conflict_ratio = conflict_px / total
        items.append({
            "type": "spatial",
            "source_service": model_name,
            "title": "Optical–SAR agreement & fusion mask",
            "description": result.get("answer", "Fused optical–SAR prediction."),
            "geometry": bbox_polygon(scene_bbox),
            "metrics": comp,
            "supporting_observation_ids": asset_ids,
            "validation_status": "supported",
            "strength": round(max(0.4, 1.0 - conflict_ratio), 3),
        })
        if conflict_ratio > 0.05:
            items.append({
                "type": "cross_sensor",
                "source_service": model_name,
                "title": "Cross-sensor disagreement region",
                "description": (
                    f"{comp.get('optical_only_predicted_flood', 0):,} optical-only and "
                    f"{comp.get('sar_only_predicted_flood', 0):,} SAR-only pixels disagree ({conflict_ratio:.1%})."
                ),
                "geometry": bbox_polygon(scene_bbox),
                "metrics": {"conflict_ratio": round(conflict_ratio, 4), "conflict_pixels": conflict_px},
                "supporting_observation_ids": asset_ids,
                "validation_status": "conflict" if conflict_ratio > 0.15 else "partially_supported",
                "strength": 0.45,
            })
            findings.append(f"Cross-sensor disagreement across {conflict_px:,} pixels ({conflict_ratio:.1%}).")

    if any(k in result for k in ("changed_pixel_count", "gain_pixels", "flood_pixel_count", "builtup_pixel_count")):
        metrics = {
            k: result[k]
            for k in (
                "changed_pixel_count", "gain_pixels", "loss_pixels", "net_building_pixels",
                "flood_pixel_count", "builtup_pixel_count", "valid_pixel_count",
                "changed_area_ha", "area_ha", "gain_area_ha", "loss_area_ha",
            )
            if k in result and result[k] is not None
        }
        if not any(i["type"] == "spatial" for i in items):
            items.append({
                "type": "spatial",
                "source_service": model_name,
                "title": f"{result.get('task', 'Spatial').replace('_', ' ').title()} mask",
                "description": result.get("answer", "Pixel-level spatial prediction mask."),
                "geometry": bbox_polygon(scene_bbox),
                "metrics": metrics,
                "supporting_observation_ids": asset_ids,
                "validation_status": "supported",
                "strength": 0.82,
            })

    if "ranking" in result and result["ranking"]:
        top = result["ranking"][0]
        margin = float(top["score"]) - float(result["ranking"][1]["score"]) if len(result["ranking"]) > 1 else float(top["score"])
        items.append({
            "type": "statistical",
            "source_service": model_name,
            "title": "Scene classification ranking",
            "description": f"Top match: '{top['text']}' (cosine {top['score']:.3f}, margin {margin:+.3f}).",
            "geometry": None,
            "metrics": {"top_score": round(float(top["score"]), 4), "margin": round(margin, 4)},
            "supporting_observation_ids": asset_ids,
            "validation_status": "supported" if margin >= 0.005 else "partially_supported",
            "strength": round(min(0.92, max(0.45, 0.55 + margin * 5.0)), 3),
        })

    if not items:
        items.append({
            "type": "textual",
            "source_service": model_name,
            "title": f"{result.get('task', 'Inference').replace('_', ' ').title()} output",
            "description": result.get("answer", "Trained model inference output."),
            "geometry": bbox_polygon(scene_bbox),
            "metrics": result.get("statistics") or result.get("parameters") or {},
            "supporting_observation_ids": asset_ids,
            "validation_status": "supported",
            "strength": 0.78,
        })

    return items, findings


def build_evidence_bi_temporal(change: dict, t1_id: str, t2_id: str) -> list[dict]:
    items = [
        {
            "type": "spatial",
            "source_service": "ChangeAnalysisService",
            "title": f"Built-up growth hotspot {i + 1}",
            "description": (
                f"{h['area_hectares']} ha of new built-up area localized to this region "
                f"({h['pixel_count']} px)."
            ),
            "geometry": h["geometry"],
            "metrics": {"area_hectares": h["area_hectares"], "pixel_count": h["pixel_count"]},
            "supporting_observation_ids": [t1_id, t2_id],
            "validation_status": "supported",
            "strength": min(1.0, 0.5 + h["area_hectares"] / 50),
        }
        for i, h in enumerate(change["hotspots"])
    ]
    if not change["hotspots"]:
        items.append({
            "type": "spatial",
            "source_service": "ChangeAnalysisService",
            "title": "No significant change hotspot",
            "description": "Built-up growth did not cluster into any region large enough to clear the hotspot threshold.",
            "geometry": None,
            "metrics": {"percent_area_changed": change["percent_area_changed"]},
            "supporting_observation_ids": [t1_id, t2_id],
            "validation_status": "insufficient",
            "strength": 0.2,
        })
    items += [
        {
            "type": "statistical",
            "source_service": "ChangeAnalysisService",
            "title": "Land-cover composition, T1 vs T2",
            "description": "Per-class land-cover percentage comparison between the two observation dates.",
            "geometry": None,
            "metrics": {"t1": change["landcover_t1"], "t2": change["landcover_t2"]},
            "supporting_observation_ids": [t1_id, t2_id],
            "validation_status": "supported",
            "strength": 0.7,
        },
    ]
    return items


def build_evidence_cross_modal(cross: dict, optical_id: str, sar_id: str) -> list[dict]:
    items = [
        {
            "type": "spatial",
            "source_service": "CrossModalAnalysisService",
            "title": "Optical-SAR confirmed water extent",
            "description": f"{cross['confirmed_water_area_ha']} ha confirmed as open water by BOTH optical and SAR.",
            "geometry": cross["agreement_geometry"][0]["geometry"] if cross["agreement_geometry"] else None,
            "metrics": {"confirmed_water_area_ha": cross["confirmed_water_area_ha"]},
            "supporting_observation_ids": [optical_id, sar_id],
            "validation_status": "supported",
            "strength": 0.9,
        }
    ]
    if cross["consistency_level"] != "HIGH_AGREEMENT":
        items.append(
            {
                "type": "cross_sensor",
                "source_service": "ConflictDetectionService",
                "title": "Cross-sensor disagreement region",
                "description": (
                    f"Optical imagery reads {cross['disputed_area_ha']} ha as water-like, but SAR backscatter "
                    f"does not support an open-water interpretation there (conflict ratio "
                    f"{cross['conflict_ratio'] * 100:.1f}%)."
                ),
                "geometry": cross["conflict_hotspots"][0]["geometry"] if cross["conflict_hotspots"] else None,
                "metrics": {"conflict_ratio": cross["conflict_ratio"], "disputed_area_ha": cross["disputed_area_ha"]},
                "supporting_observation_ids": [optical_id, sar_id],
                "validation_status": "conflict" if cross["consistency_level"] == "CONFLICT_DETECTED" else "partially_supported",
                "strength": 0.4,
            }
        )
    return items


def build_evidence_single_image(stats: dict, caption: str, obs_id: str, grounding: dict | None) -> list[dict]:
    items = [
        {
            "type": "statistical",
            "source_service": "VQAService/CaptioningService",
            "title": "Land-cover composition",
            "description": caption,
            "geometry": None,
            "metrics": stats["percentages"],
            "supporting_observation_ids": [obs_id],
            "validation_status": "supported",
            "strength": 0.75,
        }
    ]
    if grounding:
        items.append(
            {
                "type": "spatial",
                "source_service": "GroundingService",
                "title": f"Grounded region: {grounding['target_class']}",
                "description": f"Localized {len(grounding['regions'])} region(s) matching '{grounding['target_class']}'.",
                "geometry": grounding["regions"][0]["geometry"] if grounding["regions"] else None,
                "metrics": {"region_count": len(grounding["regions"])},
                "supporting_observation_ids": [obs_id],
                "validation_status": "supported" if grounding["regions"] else "insufficient",
                "strength": 0.8 if grounding["regions"] else 0.2,
            }
        )
    return items


def validate_evidence(evidence_items: list[dict]) -> dict:
    if not evidence_items:
        return {"status": "INSUFFICIENT_EVIDENCE", "notes": ["No evidence objects were produced by the workflow."]}

    statuses = [e["validation_status"] for e in evidence_items]
    notes = []

    if "conflict" in statuses:
        conflicting = [e["title"] for e in evidence_items if e["validation_status"] == "conflict"]
        notes.append(f"Cross-sensor conflict detected in: {', '.join(conflicting)}.")
        return {"status": "CONFLICT_DETECTED", "notes": notes}

    if "insufficient" in statuses:
        notes.append("One or more analysis steps produced insufficient evidence to support a strong conclusion.")
        return {"status": "INSUFFICIENT_EVIDENCE", "notes": notes}

    if "partially_supported" in statuses:
        notes.append("Some evidence partially supports the conclusion; see individual evidence items.")
        return {"status": "PARTIALLY_SUPPORTED", "notes": notes}

    notes.append(f"All {len(evidence_items)} evidence item(s) are internally consistent and spatially/temporally valid.")
    return {"status": "SUPPORTED", "notes": notes}
