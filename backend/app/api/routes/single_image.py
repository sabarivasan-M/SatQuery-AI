"""Execute trained single-image tasks against a prepared, native RGB mission."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
import rasterio
from rasterio.enums import ColorInterp
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import CHECKPOINTS_DIR
from app.db.models import Evidence, ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset
from app.db.session import get_db
from app.services.adapter_registry import resolve_scene_classifier_adapter
from app.services.audit import record_audit
from app.services.confidence import calibrate_model_confidence, estimate_confidence
from app.services.dino_grounding import detect_region
from app.services.eurosat_adaptation import checksum
from app.services.evidence import build_evidence_trained, validate_evidence
from app.services.inference_runtime import get_device, mission_inference_slot
from app.services.multisensor_vqa import answer_multisensor_vqa
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_grounding import retrieve_region
from app.services.raster_ingestion import write_preview
from app.services.region_catalog import get_region
from app.services.remoteclip import rank_text
from app.services.sar_flood import predict as predict_flood
from app.services.tinyrs import predict

router = APIRouter(prefix="/api", tags=["single-image inference"])
CHECKPOINTS = CHECKPOINTS_DIR
FLOOD_TASKS = {
    "sar_flood": ("sar", "sturm-sar-cnn-seed42"),
    "multispectral_flood": ("multispectral", "sturm-multispectral-cnn-seed42"),
    "sar_flood_vqa": ("sar", "sturm-sar-cnn-seed42"),
    "multispectral_flood_vqa": ("multispectral", "sturm-multispectral-cnn-seed42"),
}
FLOOD_VQA_TASKS = {"sar_flood_vqa", "multispectral_flood_vqa"}
MULTISENSOR_VQA_TASKS = {"sar_vqa": "sar", "multispectral_vqa": "multispectral"}


class SingleImageRequest(BaseModel):
    task: Literal[
        "vqa", "caption", "scene_classification", "grounding", "object_grounding",
        "sar_flood", "multispectral_flood", "sar_flood_vqa", "multispectral_flood_vqa",
        "sar_vqa", "multispectral_vqa",
    ]
    adapter_name: str | None = None
    candidate_prompts: list[str] | None = None
    tiled_grounding: bool = False


@router.post("/missions/{mission_id}/single-image-inference")
def run_single_image(mission_id: str, request: SingleImageRequest, db: Session = Depends(get_db)):
    try:
        slot = mission_inference_slot(mission_id)
        slot.__enter__()
    except BlockingIOError:
        raise HTTPException(409, "Single-image inference is already running for this mission.")
    artifact = None
    try:
        mission = db.get(Mission, mission_id)
        if mission is None:
            raise HTTPException(404, "Mission not found.")
        if mission.mode != "single_image" or mission.is_demo or not mission.region_key.startswith("native-"):
            raise HTTPException(422, "Prepare a native single-image mission first.")
        asset = db.scalar(select(RasterAsset).where(RasterAsset.mission_id == mission_id, RasterAsset.role == "single"))
        if asset is None or not asset.storage_key:
            raise HTTPException(422, "This mission has no native raster.")
        modality = asset.sensor_metadata.get("modality")
        flood_task = FLOOD_TASKS.get(request.task)
        ms_vqa_modality = MULTISENSOR_VQA_TASKS.get(request.task)
        if flood_task and modality != flood_task[0]:
            raise HTTPException(422, f"This flood model requires a {flood_task[0]} tile.")
        if ms_vqa_modality and modality != ms_vqa_modality:
            raise HTTPException(422, f"This VQA service requires a {ms_vqa_modality} raster.")
        if not flood_task and not ms_vqa_modality and modality not in {"optical", "multispectral"}:
            raise HTTPException(422, "The installed single-image models require optical RGB bands.")
        raw = UPLOAD_DIRECTORY / asset.storage_key
        start = datetime.now(timezone.utc)
        try:
            if checksum(raw) != asset.sha256:
                raise ValueError("The stored raster differs from the validated original.")
            if flood_task:
                sensor, checkpoint = flood_task
                question = mission.query_text if request.task in FLOOD_VQA_TASKS else None
                result = predict_flood(raw, CHECKPOINTS / checkpoint / "model.pt", sensor, question=question)
            elif ms_vqa_modality:
                result = answer_multisensor_vqa(raw, ms_vqa_modality, mission.query_text)
            else:
                result = _predict_optical(
                    raw, asset, mission, request.task,
                    db=db, adapter_name=request.adapter_name, candidate_prompts=request.candidate_prompts,
                    tiled_grounding=request.tiled_grounding,
                )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained inference was unavailable: {exc}") from exc

        region_info = get_region(db, mission.region_key) or {}
        evidence_dicts, key_findings = build_evidence_trained(result, [asset.id], region_info.get("bbox"))
        evidence_validation = validate_evidence(evidence_dicts)
        model_conf, cal_method = calibrate_model_confidence(result, evidence_dicts)
        confidence_breakdown = estimate_confidence(
            evidence_dicts,
            [{"key": "native_sha256", "status": True}],
            [{"key": "native_crs", "status": bool(asset.raster_metadata.get("crs"))}],
            1.0, None, evidence_validation["status"],
            model_confidence=model_conf, calibration_method=cal_method,
        )
        result.update({
            "task": request.task, "raster_asset_id": asset.id, "source_sha256": asset.sha256,
            "demo_label": "TRAINED FLOOD MODEL" if flood_task else "TRAINED OPTICAL MODEL",
            "key_findings": key_findings,
            "confidence": round(confidence_breakdown["overall_percent"] / 100.0, 3),
            "uncertainty": ["Calibrated against model observables; verify against local ground truth."],
            "evidence_validation": evidence_validation,
        })
        for ev in evidence_dicts:
            db.add(Evidence(mission_id=mission_id, **ev))
        mission.confidence = confidence_breakdown
        step_index = db.scalar(select(func.max(ExecutionStep.step_index)).where(ExecutionStep.mission_id == mission_id))
        step = ExecutionStep(
            mission_id=mission_id, step_index=(step_index or 0) + 1, stage="workflow_execution",
            service_name=result["model"], status="completed", input_summary=f"{request.task} on raster {asset.id}",
            output_summary="Trained single-image inference completed.",
            started_at=start, completed_at=datetime.now(timezone.utc),
        )
        db.add(step)
        db.flush()
        db.add(ModelExecution(
            step_id=step.id, implementation=result["model"], inference_kind="trained",
            version=result["checkpoint_revision"], checkpoint=result["checkpoint_sha256"],
            parameters={**result["parameters"], "task": request.task, "adapter_sha256": result.get("adapter_sha256")},
        ))
        db.flush()
        key = f"{uuid4().hex}.json"
        with (UPLOAD_DIRECTORY / key).open("x", encoding="utf-8") as output:
            artifact = UPLOAD_DIRECTORY / key
            json.dump(result, output, allow_nan=False)
        db.add(OutputArtifact(execution_step_id=step.id, kind="single_image_prediction", storage_key=key))
        mission.result = result
        mission.status = "completed"
        record_audit(
            db, "single_image_inference", mission_id=mission_id,
            details=f"Ran {request.task} using {result['model']}.",
        )
        db.commit()
        return result
    except Exception:
        db.rollback()
        if artifact is not None:
            artifact.unlink(missing_ok=True)
        raise
    finally:
        slot.__exit__(None, None, None)


def _predict_optical(
    raw: Path, asset: RasterAsset, mission: Mission, task: str,
    *, db: Session, adapter_name: str | None = None, candidate_prompts: list[str] | None = None,
    tiled_grounding: bool = False,
) -> dict:
    device = get_device()
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(raw, driver="GTiff") as dataset:
            if not all(color in dataset.colorinterp for color in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
                raise ValueError("The native raster needs explicit red, green and blue band interpretations.")
    with TemporaryDirectory(prefix="satquery-native-rgb-") as directory:
        preview = Path(directory) / "optical.png"
        write_preview(raw, preview)
        if task == "scene_classification":
            backbone, adapter, prompts, reg_meta = resolve_scene_classifier_adapter(
                db, CHECKPOINTS, adapter_name=adapter_name, candidate_prompts=candidate_prompts,
            )
            result = rank_text(preview, backbone, prompts, device=device, adapter_path=adapter)
            result["answer"] = result["ranking"][0]["text"]
            result["parameters"] = {
                "device": device,
                "candidate_count": len(prompts),
                **{k: v for k, v in reg_meta.items() if v is not None},
            }
            result["adapter_sha256"] = checksum(adapter) if adapter is not None else None
            result["confidence"] = None
        elif task == "grounding":
            result = retrieve_region(
                preview, CHECKPOINTS / "RemoteCLIP-ViT-B-32.pt", mission.query_text,
                (asset.raster_metadata["width"], asset.raster_metadata["height"]),
                device=device,
            )
        elif task == "object_grounding":
            result = detect_region(
                preview, CHECKPOINTS / "grounding-dino-tiny", mission.query_text,
                (asset.raster_metadata["width"], asset.raster_metadata["height"]),
                device=device, tiled=tiled_grounding,
            )
        else:
            result = predict(preview, CHECKPOINTS / "tinyrs", task, mission.query_text, device=device)
        return result
