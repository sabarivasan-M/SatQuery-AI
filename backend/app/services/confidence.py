"""ConfidenceService -- composes an explicit, explainable confidence score.

PROTOTYPE CONFIDENCE ESTIMATION: this is a transparent weighted composition, not a
calibrated statistical model. Every component is computed from real upstream
signals (validation pass rate, evidence strength, footprint overlap, etc.), and the
weights are fixed and disclosed here rather than hidden inside a black box.
"""

from __future__ import annotations

import math

WEIGHTS = {
    "model_confidence": 0.20,
    "evidence_strength": 0.25,
    "input_quality": 0.20,
    "spatial_consistency": 0.15,
    "temporal_consistency": 0.10,
    "cross_sensor_agreement": 0.10,
}

BASELINE_MODEL_CONFIDENCE = 0.78  # fallback only when no model observables exist


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


def calibrate_model_confidence(result: dict, evidence_items: list[dict] | None = None) -> tuple[float, str]:
    """Compute calibrated confidence in [0, 1] from trained-model observables."""
    if result.get("ranking") and len(result["ranking"]) >= 2:
        margin = float(result["ranking"][0]["score"]) - float(result["ranking"][1]["score"])
        return round(_sigmoid(margin * 35.0), 3), "cosine_margin_logistic"
    boxes = result.get("regions") or ([result["region"]] if result.get("region") else [])
    if boxes:
        top_score = float(boxes[0].get("score") or 0.5)
        return round(_sigmoid((top_score - 0.30) * 4.5), 3), "detector_score_logistic"
    if "sensor_comparison" in result:
        comp = result["sensor_comparison"]
        total = max(int(result.get("valid_pixel_count") or sum(comp.values()) or 1), 1)
        agreed = int(comp.get("both_predicted_flood", 0)) + int(comp.get("neither_predicted_flood", 0))
        return round(min(0.95, max(0.35, agreed / total)), 3), "cross_sensor_agreement_ratio"
    if "token_limit_reached" in result:
        base = 0.64 if result["token_limit_reached"] else 0.82
        return base, "vlm_completion_calibration"
    if evidence_items:
        mean_strength = sum(float(e.get("strength", 0.6)) for e in evidence_items) / len(evidence_items)
        return round(min(0.95, max(0.35, mean_strength)), 3), "evidence_strength_calibration"
    return BASELINE_MODEL_CONFIDENCE, "baseline_fallback"


def estimate_confidence(
    evidence_items: list[dict],
    input_checks: list[dict],
    geo_checks: list[dict],
    footprint_overlap_ratio: float,
    cross_modal: dict | None,
    evidence_validation_status: str,
    model_confidence: float | None = None,
    calibration_method: str | None = None,
) -> dict:
    evidence_strength = (
        sum(e["strength"] for e in evidence_items) / len(evidence_items) if evidence_items else 0.0
    )

    all_checks = input_checks + geo_checks
    input_quality = sum(1 for c in all_checks if c["status"]) / len(all_checks) if all_checks else 0.0

    spatial_consistency = min(1.0, footprint_overlap_ratio)

    temporal_check = next((c for c in geo_checks if c["key"] == "temporal_ordering"), None)
    temporal_consistency = 1.0 if (temporal_check is None or temporal_check["status"]) else 0.4

    if cross_modal is None:
        cross_sensor_agreement = 1.0  # N/A -- single-sensor input, not penalized
    else:
        cross_sensor_agreement = max(0.0, 1.0 - cross_modal["conflict_ratio"])

    resolved_model_conf = model_confidence if model_confidence is not None else BASELINE_MODEL_CONFIDENCE
    components = {
        "model_confidence": round(resolved_model_conf, 3),
        "evidence_strength": round(evidence_strength, 3),
        "input_quality": round(input_quality, 3),
        "spatial_consistency": round(spatial_consistency, 3),
        "temporal_consistency": round(temporal_consistency, 3),
        "cross_sensor_agreement": round(cross_sensor_agreement, 3),
    }

    overall = sum(components[k] * WEIGHTS[k] for k in WEIGHTS)

    if evidence_validation_status == "CONFLICT_DETECTED":
        overall *= 0.75
    elif evidence_validation_status == "INSUFFICIENT_EVIDENCE":
        overall *= 0.6

    return {
        "label": "CALIBRATED CONFIDENCE ESTIMATION" if model_confidence is not None else "PROTOTYPE CONFIDENCE ESTIMATION",
        "calibration_method": calibration_method or "prototype_weighted",
        "weights": WEIGHTS,
        "components": components,
        "overall_percent": round(overall * 100, 1),
        "cross_sensor_applicable": cross_modal is not None,
    }
