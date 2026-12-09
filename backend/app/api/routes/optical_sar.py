"""Execute the trained flood specialists for a validated native pair."""
from datetime import datetime, timezone
import json
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.routes.single_image import CHECKPOINTS
from app.db.models import Evidence, ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset
from app.db.session import get_db
from app.services.audit import record_audit
from app.services.confidence import calibrate_model_confidence, estimate_confidence
from app.services.eurosat_adaptation import checksum
from app.services.evidence import build_evidence_trained, validate_evidence
from app.services.general_optical_sar import predict_general_optical_sar
from app.services.inference_runtime import mission_inference_slot
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_sar_fusion import SINGLE_VERSION, predict
from app.services.raster_pairs import RasterInput
from app.services.region_catalog import get_region
from app.services.sar_change import predict_cross_sensor_change
from app.services.sar_flood import MODEL_NAME, MULTISPECTRAL_MODEL_NAME

router = APIRouter(prefix="/api", tags=["optical–SAR inference"])


class OpticalSarRequest(BaseModel):
    mode: Literal["flood_fusion", "cross_sensor_change", "builtup_fusion", "general_flood_fusion", "cross_modal_vqa"] = "flood_fusion"
    sensor_profile: Literal["auto", "sentinel", "cartosat_risat"] = "auto"


@router.post("/missions/{mission_id}/optical-sar-inference")
def run_fusion(mission_id: str, request: OpticalSarRequest | None = None, db: Session = Depends(get_db)):
    try:
        slot = mission_inference_slot(mission_id)
        slot.__enter__()
    except BlockingIOError:
        raise HTTPException(409, "Local inference is already running for this mission.")
    artifact = None
    try:
        mission = db.get(Mission, mission_id)
        if mission is None:
            raise HTTPException(404, "Mission not found.")
        if mission.mode != "optical_sar" or mission.is_demo or not mission.region_key.startswith("native-"):
            raise HTTPException(422, "Prepare a native optical and SAR mission first.")
        assets = db.scalars(select(RasterAsset).where(RasterAsset.mission_id == mission_id)).all()
        roles = {asset.role: asset for asset in assets}
        if len(assets) != 2 or set(roles) != {"optical", "sar"}:
            raise HTTPException(422, "One multispectral and one SAR raster are required.")
        started = datetime.now(timezone.utc)
        req_mode = request.mode if request else "flood_fusion"
        sensor_profile = request.sensor_profile if request else "auto"
        try:
            paths = {}
            modalities = {}
            allow_optical = req_mode in {"cross_sensor_change", "builtup_fusion", "general_flood_fusion", "cross_modal_vqa"}
            for role in ("optical", "sar"):
                asset = roles[role]
                mod = asset.sensor_metadata.get("modality")
                expected = ("optical", "multispectral") if (role == "optical" and allow_optical) else (("multispectral",) if role == "optical" else ("sar",))
                if mod not in expected or not asset.storage_key:
                    raise ValueError(f"The {role} asset requires a native {' or '.join(expected)} raster.")
                original = UPLOAD_DIRECTORY / asset.storage_key
                if checksum(original) != asset.sha256:
                    raise ValueError(f"The {role} raster differs from its validated source.")
                paths[role] = original
                modalities[role] = mod
            if req_mode == "cross_sensor_change":
                result = predict_cross_sensor_change(
                    RasterInput(paths["optical"], modalities["optical"]),
                    RasterInput(paths["sar"], modalities["sar"]),
                )
            elif req_mode in {"builtup_fusion", "general_flood_fusion"}:
                result = predict_general_optical_sar(
                    RasterInput(paths["optical"], modalities["optical"]),
                    RasterInput(paths["sar"], modalities["sar"]),
                    task="builtup_mapping" if req_mode == "builtup_fusion" else "flood_mapping",
                    sensor_profile=sensor_profile,
                )
            elif req_mode == "cross_modal_vqa":
                try:
                    fusion_ckpt = CHECKPOINTS / "sturm-fusion-gated-seed42" / "model.pt"
                    if not fusion_ckpt.is_file():
                        fusion_ckpt = CHECKPOINTS / "sturm-fusion-cnn-seed42" / "model.pt"
                    result = predict(
                        paths["optical"], paths["sar"],
                        fusion_ckpt,
                        CHECKPOINTS / "sturm-multispectral-cnn-seed42" / "model.pt",
                        CHECKPOINTS / "sturm-sar-cnn-seed42" / "model.pt",
                        question=mission.query_text,
                    )
                except ValueError:
                    result = predict_general_optical_sar(
                        RasterInput(paths["optical"], modalities["optical"]),
                        RasterInput(paths["sar"], modalities["sar"]),
                        task="flood_mapping",
                        sensor_profile=sensor_profile,
                        question=mission.query_text,
                    )
            else:
                result = predict(
                    paths["optical"], paths["sar"],
                    CHECKPOINTS / "sturm-fusion-cnn-seed42" / "model.pt",
                    CHECKPOINTS / "sturm-multispectral-cnn-seed42" / "model.pt",
                    CHECKPOINTS / "sturm-sar-cnn-seed42" / "model.pt",
                )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained paired flood inference was unavailable: {exc}") from exc
        task_map = {
            "flood_fusion": "paired_flood_mapping",
            "cross_sensor_change": "cross_sensor_change",
            "builtup_fusion": "paired_builtup_mapping",
            "general_flood_fusion": "general_flood_fusion",
            "cross_modal_vqa": "cross_modal_vqa",
        }
        region_info = get_region(db, mission.region_key) or {}
        evidence_dicts, key_findings = build_evidence_trained(result, [asset.id for asset in roles.values()], region_info.get("bbox"))
        evidence_validation = validate_evidence(evidence_dicts)
        model_conf, cal_method = calibrate_model_confidence(result, evidence_dicts)
        alignment = (mission.validation or {}).get("alignment") or {}
        overlap = float(min(alignment.get("primary_coverage", 1.0), alignment.get("secondary_coverage", 1.0)))
        comp = result.get("sensor_comparison") or {}
        total_px = max(int(result.get("valid_pixel_count") or sum(comp.values()) or 1), 1)
        conflict_px = int(comp.get("optical_only_predicted_flood", 0)) + int(comp.get("sar_only_predicted_flood", 0))
        cross_modal_signal = {"conflict_ratio": conflict_px / total_px} if comp else None
        confidence_breakdown = estimate_confidence(
            evidence_dicts,
            [{"key": "native_sha256", "status": True}],
            [{"key": "footprint", "status": overlap >= 0.85}],
            overlap, cross_modal_signal, evidence_validation["status"],
            model_confidence=model_conf, calibration_method=cal_method,
        )
        result.update({
            "task": task_map[req_mode],
            "demo_label": "TRAINED OPTICAL–SAR MODEL",
            "sources": {role: {"asset_id": asset.id, "sha256": asset.sha256} for role, asset in roles.items()},
            "key_findings": key_findings,
            "confidence": round(confidence_breakdown["overall_percent"] / 100.0, 3),
            "uncertainty": ["Calibrated against cross-sensor agreement and alignment coverage; verify against local ground truth."],
            "evidence_validation": evidence_validation,
        })
        for ev in evidence_dicts:
            db.add(Evidence(mission_id=mission_id, **ev))
        mission.confidence = confidence_breakdown
        last = db.scalar(select(func.max(ExecutionStep.step_index)).where(ExecutionStep.mission_id == mission_id))
        step = ExecutionStep(
            mission_id=mission_id, step_index=(last or 0) + 1, stage="workflow_execution",
            service_name=result["model"], status="completed", started_at=started,
            completed_at=datetime.now(timezone.utc), input_summary="Optical and SAR native rasters.",
            output_summary=f"Executed {task_map[req_mode]} with optical-SAR alignment.",
        )
        db.add(step)
        db.flush()
        parameters = result["parameters"]
        db.add(ModelExecution(
            step_id=step.id, implementation=result["model"], inference_kind="trained",
            version=result["checkpoint_revision"], checkpoint=result["checkpoint_sha256"], parameters=parameters,
        ))
        if req_mode in {"flood_fusion", "cross_modal_vqa"} and "optical_checkpoint_sha256" in parameters:
            for offset, (sensor, implementation) in enumerate(
                (("optical", MULTISPECTRAL_MODEL_NAME), ("sar", MODEL_NAME)), start=2
            ):
                comparison_step = ExecutionStep(
                    mission_id=mission_id, step_index=(last or 0) + offset, stage="workflow_execution",
                    service_name=implementation, status="completed", started_at=started,
                    completed_at=step.completed_at, input_summary=f"Shared-valid {sensor} pixels on the optical grid.",
                    output_summary="Single-sensor flood predictions used in the sensor comparison.",
                )
                db.add(comparison_step)
                db.flush()
                db.add(ModelExecution(
                    step_id=comparison_step.id, implementation=implementation, inference_kind="trained",
                    version=SINGLE_VERSION, checkpoint=parameters[f"{sensor}_checkpoint_sha256"],
                    parameters={"device": "cpu", "threshold": parameters[f"{sensor}_threshold"]},
                ))
        db.flush()
        storage_key = f"{uuid4().hex}.json"
        with (UPLOAD_DIRECTORY / storage_key).open("x", encoding="utf-8") as stream:
            artifact = UPLOAD_DIRECTORY / storage_key
            json.dump(result, stream, allow_nan=False)
        db.add(OutputArtifact(execution_step_id=step.id, kind="optical_sar_flood_prediction", storage_key=storage_key))
        mission.result = result
        mission.status = "completed"
        record_audit(
            db, "optical_sar_inference", mission_id=mission_id,
            details=f"Ran {result['task']} using {result['model']}.",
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
