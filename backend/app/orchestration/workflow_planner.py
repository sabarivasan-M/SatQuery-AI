"""TaskRouter + WorkflowPlanner (spec §7 / §8).

classify_tasks() implements the explicit IF/THEN routing rules from the spec.
select_services() then queries the Model Registry (never a hardcoded model name)
to resolve each task to an actual registered service.
"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from app.db.models import ModelRegistryEntry

REGISTRY_BACKED_TASKS = {
    "vqa", "captioning", "grounding", "change_detection", "cross_modal",
    "built_up_classification", "sar_water_index", "scene_classification",
}


def classify_tasks(mode: str, qu: dict, modalities: set[str] | None = None) -> dict:
    supporting_tasks: list[str] = []
    validation_tasks: list[str] = ["evidence_validation"]
    limitations: list[str] = []
    mods = modalities or set()
    query = qu.get("normalized_query", "")

    if mode == "bi_temporal":
        if "sar" in mods:
            primary_task = "sar_change"
        else:
            primary_task = "change_detection"
            supporting_tasks.append("built_up_classification")
            supporting_tasks.append("area_quantification")
            if any(tok in query for tok in ("build", "gain", "loss", "increas", "decreas", "what changed")):
                supporting_tasks.append("cdvqa")
        if qu["wants_grounding"]:
            supporting_tasks.append("spatial_grounding")
        if qu["wants_cross_sensor_verification"] and "sar" not in mods:
            limitations.append(
                "Query requested SAR verification, but this mission's inputs are optical-only -- "
                "cross-modal verification was not run. Provide a co-registered SAR observation to enable it."
            )

    elif mode == "optical_sar":
        primary_task = "cross_modal"
        supporting_tasks.append("sar_water_index")
        if any(tok in query for tok in ("built", "urban", "building", "settlement")):
            supporting_tasks.append("built_up_classification")
        validation_tasks.append("conflict_detection")

    elif mode == "single_image":
        if mods == {"sar"}:
            primary_task = "sar_flood" if "flood" in query else "sar_vqa"
            supporting_tasks.append("sar_water_index")
        elif "flood" in query and "multispectral" in mods:
            primary_task = "multispectral_flood"
        elif qu["intent"] == "text_guided_grounding":
            primary_task = "grounding"
            supporting_tasks.append("vqa")
        elif any(tok in query for tok in ("classify", "scene type", "category")):
            primary_task = "scene_classification"
        elif qu["intent"] == "scene_captioning":
            primary_task = "captioning"
        elif "multispectral" in mods and any(tok in query for tok in ("ndvi", "ndwi", "spectral")):
            primary_task = "multispectral_vqa"
        else:
            primary_task = "vqa"

    else:  # region_centric -- delegate to whichever compatible pair the region offers
        primary_task = "cross_modal"
        supporting_tasks.append("sar_water_index")
        validation_tasks.append("conflict_detection")

    return {
        "primary_task": primary_task,
        "supporting_tasks": supporting_tasks,
        "validation_tasks": validation_tasks,
        "limitations": limitations,
    }


def _parse_notes(raw: str | None) -> dict:
    if raw and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def select_services(db: Session, tasks: dict) -> list[dict]:
    candidate_tasks = [tasks["primary_task"]] + [t for t in tasks["supporting_tasks"] if t in REGISTRY_BACKED_TASKS]
    selected = []
    for task in dict.fromkeys(candidate_tasks):
        lookup_task = {
            "sar_vqa": "sar_water_index",
            "sar_flood": "sar_water_index",
            "sar_change": "change_detection",
            "multispectral_flood": "sar_water_index",
            "multispectral_vqa": "vqa",
        }.get(task, task)
        entry = db.query(ModelRegistryEntry).filter_by(task=lookup_task, status="available").first()
        if entry:
            meta = _parse_notes(entry.performance_notes)
            selected.append(
                {
                    "task": task,
                    "model_id": entry.id,
                    "name": entry.name,
                    "version": entry.version,
                    "capabilities": entry.capabilities,
                    "dispatch": meta.get("dispatch"),
                    "checkpoint": meta.get("checkpoint"),
                }
            )
    return selected
