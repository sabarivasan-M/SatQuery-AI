"""Run trained binary change segmentation on a prepared temporal mission."""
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
from app.services.cdvqa import answer_general_cdvqa
from app.services.confidence import calibrate_model_confidence, estimate_confidence
from app.services.directional_change import predict_native_pair
from app.services.eurosat_adaptation import checksum
from app.services.evidence import build_evidence_trained, validate_evidence
from app.services.inference_runtime import mission_inference_slot
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_change import predict
from app.services.raster_pairs import RasterInput
from app.services.region_catalog import get_region
from app.services.sar_change import predict_sar_change

router = APIRouter(prefix="/api", tags=["bi-temporal inference"])


class BitemporalRequest(BaseModel):
    answer_question: bool = False
    mode: Literal["binary", "directional", "cdvqa", "sar_change"] = "binary"


@router.post("/missions/{mission_id}/bitemporal-inference")
def run_bitemporal(mission_id: str, request: BitemporalRequest | None = None, db: Session = Depends(get_db)):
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
        if mission.mode != "bi_temporal" or mission.is_demo or not mission.region_key.startswith("native-"):
            raise HTTPException(422, "Prepare a native before-and-after mission first.")
        assets = db.scalars(select(RasterAsset).where(RasterAsset.mission_id == mission_id)).all()
        roles = {asset.role: asset for asset in assets}
        if len(assets) != 2 or set(roles) != {"before", "after"}:
            raise HTTPException(422, "Two dated native raster assets are required.")
        started = datetime.now(timezone.utc)
        req_mode = request.mode if request else "binary"
        try:
            inputs = []
            modalities = set()
            for role in ("before", "after"):
                asset = roles[role]
                modality = asset.sensor_metadata.get("modality")
                acquired_at = asset.raster_metadata.get("acquired_at")
                if not asset.storage_key or not acquired_at:
                    raise ValueError("Both inputs must be dated native rasters.")
                if req_mode == "sar_change" and modality != "sar":
                    raise ValueError("Bi-temporal SAR change requires two dated SAR rasters.")
                if req_mode != "sar_change" and modality not in {"optical", "multispectral"}:
                    raise ValueError("Both inputs must be dated native optical rasters.")
                original = UPLOAD_DIRECTORY / asset.storage_key
                if checksum(original) != asset.sha256:
                    raise ValueError(f"The {role} raster differs from its validated source.")
                modalities.add(modality)
                inputs.append(RasterInput(original, modality, datetime.fromisoformat(acquired_at)))

            if req_mode == "sar_change":
                result = predict_sar_change(*inputs)
                task_name = "sar_change"
            elif req_mode == "directional":
                dir_ckpt = CHECKPOINTS / "second-building-resnet18-seed42" / "model.pt"
                if not dir_ckpt.is_file():
                    dir_ckpt = CHECKPOINTS / "second-building-direction-seed42" / "model.pt"
                raw_res = predict_native_pair(*inputs, dir_ckpt, question=mission.query_text if (request and request.answer_question) else None)
                result = {k: v for k, v in raw_res.items() if not k.startswith("_")}
                task_name = "directional_building_change"
            elif req_mode == "cdvqa":
                dir_ckpt = CHECKPOINTS / "second-building-resnet18-seed42" / "model.pt"
                bin_ckpt = CHECKPOINTS / "oscd-change-cnn-seed42" / "model.pt"
                result = answer_general_cdvqa(*inputs, mission.query_text, directional_checkpoint=dir_ckpt, binary_checkpoint=bin_ckpt)
                task_name = "cdvqa"
            else:
                question = mission.query_text if request and request.answer_question else None
                result = predict(*inputs, CHECKPOINTS / "oscd-change-cnn-seed42" / "model.pt", question=question)
                task_name = "binary_change_vqa" if question is not None else "binary_change"
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained change inference was unavailable: {exc}") from exc
        region_info = get_region(db, mission.region_key) or {}
        evidence_dicts, key_findings = build_evidence_trained(result, [item.id for item in roles.values()], region_info.get("bbox"))
        evidence_validation = validate_evidence(evidence_dicts)
        model_conf, cal_method = calibrate_model_confidence(result, evidence_dicts)
        alignment = (mission.validation or {}).get("alignment") or {}
        overlap = float(min(alignment.get("primary_coverage", 1.0), alignment.get("secondary_coverage", 1.0)))
        confidence_breakdown = estimate_confidence(
            evidence_dicts,
            [{"key": "native_sha256", "status": True}],
            [{"key": "temporal_ordering", "status": True}],
            overlap, None, evidence_validation["status"],
            model_confidence=model_conf, calibration_method=cal_method,
        )
        result.update({
            "task": task_name,
            "demo_label": "TRAINED SAR CHANGE MODEL" if req_mode == "sar_change" else "TRAINED OPTICAL CHANGE MODEL",
            "key_findings": key_findings,
            "confidence": round(confidence_breakdown["overall_percent"] / 100.0, 3),
            "sources": {role: {"asset_id": item.id, "sha256": item.sha256,
                               "acquired_at": item.raster_metadata["acquired_at"]} for role, item in roles.items()},
            "uncertainty": (
                ["Backscatter change does not distinguish land-cover semantics without ground truth."]
                if req_mode == "sar_change"
                else ["This binary model cannot determine change type, growth, or loss."] if req_mode == "binary"
                else ["Directional predictions are trained on SECOND urban building labels."]
            ),
            "evidence_validation": evidence_validation,
        })
        for ev in evidence_dicts:
            db.add(Evidence(mission_id=mission_id, **ev))
        mission.confidence = confidence_breakdown
        last = db.scalar(select(func.max(ExecutionStep.step_index)).where(ExecutionStep.mission_id == mission_id))
        step = ExecutionStep(
            mission_id=mission_id, step_index=(last or 0) + 1, stage="workflow_execution",
            service_name=result["model"], status="completed",
            input_summary="Before and after native optical RGB rasters.",
            output_summary="Binary change mask, source-pixel extent, and shared-valid-pixel counts.",
            started_at=started, completed_at=datetime.now(timezone.utc),
        )
        db.add(step)
        db.flush()
        db.add(ModelExecution(
            step_id=step.id, implementation=result["model"], inference_kind="trained",
            version=result["checkpoint_revision"], checkpoint=result["checkpoint_sha256"],
            parameters=result["parameters"],
        ))
        db.flush()
        storage_key = f"{uuid4().hex}.json"
        with (UPLOAD_DIRECTORY / storage_key).open("x", encoding="utf-8") as stream:
            artifact = UPLOAD_DIRECTORY / storage_key
            json.dump(result, stream, allow_nan=False)
        db.add(OutputArtifact(execution_step_id=step.id, kind="bitemporal_change_prediction", storage_key=storage_key))
        mission.result = result
        mission.status = "completed"
        record_audit(
            db, "bitemporal_inference", mission_id=mission_id,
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
