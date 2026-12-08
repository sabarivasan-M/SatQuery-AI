"""Run trained binary change segmentation on a prepared temporal mission."""
from datetime import datetime, timezone
import json
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.routes.single_image import CHECKPOINTS, RUN_LOCK
from app.db.models import ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset
from app.db.session import get_db
from app.services.eurosat_adaptation import checksum
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_change import predict
from app.services.raster_pairs import RasterInput

router = APIRouter(prefix="/api", tags=["bi-temporal inference"])


class BitemporalRequest(BaseModel):
    answer_question: bool = False


@router.post("/missions/{mission_id}/bitemporal-inference")
def run_bitemporal(mission_id: str, request: BitemporalRequest | None = None, db: Session = Depends(get_db)):
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Local inference is busy.")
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
        try:
            inputs = []
            for role in ("before", "after"):
                asset = roles[role]
                modality = asset.sensor_metadata.get("modality")
                acquired_at = asset.raster_metadata.get("acquired_at")
                if not asset.storage_key or not acquired_at or modality not in {"optical", "multispectral"}:
                    raise ValueError("Both inputs must be dated native optical rasters.")
                original = UPLOAD_DIRECTORY / asset.storage_key
                if checksum(original) != asset.sha256:
                    raise ValueError(f"The {role} raster differs from its validated source.")
                inputs.append(RasterInput(original, modality, datetime.fromisoformat(acquired_at)))
            question = mission.query_text if request and request.answer_question else None
            result = predict(*inputs, CHECKPOINTS / "oscd-change-cnn-seed42" / "model.pt", question=question)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained change inference was unavailable: {exc}") from exc
        result.update({
            "task": "binary_change_vqa" if question is not None else "binary_change",
            "demo_label": "TRAINED OPTICAL CHANGE MODEL", "key_findings": [],
            "sources": {role: {"asset_id": item.id, "sha256": item.sha256,
                               "acquired_at": item.raster_metadata["acquired_at"]} for role, item in roles.items()},
            "uncertainty": ["This binary model cannot determine change type, growth, or loss."],
            "evidence_validation": {"status": "INSUFFICIENT_EVIDENCE",
                                    "notes": ["The mask contains predictions on the before-image grid."]},
        })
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
        db.commit()
        return result
    except Exception:
        db.rollback()
        if artifact is not None:
            artifact.unlink(missing_ok=True)
        raise
    finally:
        RUN_LOCK.release()
