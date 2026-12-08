"""Execute the trained flood specialists for a validated native pair."""
from datetime import datetime, timezone
import json
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.routes.single_image import CHECKPOINTS, RUN_LOCK
from app.db.models import ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset
from app.db.session import get_db
from app.services.eurosat_adaptation import checksum
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_sar_fusion import SINGLE_VERSION, predict
from app.services.sar_flood import MODEL_NAME, MULTISPECTRAL_MODEL_NAME

router = APIRouter(prefix="/api", tags=["optical–SAR inference"])


@router.post("/missions/{mission_id}/optical-sar-inference")
def run_fusion(mission_id: str, db: Session = Depends(get_db)):
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Local inference is busy.")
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
        try:
            paths = {}
            for role, modality in (("optical", "multispectral"), ("sar", "sar")):
                asset = roles[role]
                if asset.sensor_metadata.get("modality") != modality or not asset.storage_key:
                    raise ValueError(f"The {role} asset requires a native {modality} raster.")
                original = UPLOAD_DIRECTORY / asset.storage_key
                if checksum(original) != asset.sha256:
                    raise ValueError(f"The {role} raster differs from its validated source.")
                paths[role] = original
            result = predict(
                paths["optical"], paths["sar"],
                CHECKPOINTS / "sturm-fusion-cnn-seed42" / "model.pt",
                CHECKPOINTS / "sturm-multispectral-cnn-seed42" / "model.pt",
                CHECKPOINTS / "sturm-sar-cnn-seed42" / "model.pt",
            )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained paired flood inference was unavailable: {exc}") from exc
        result.update({
            "task": "paired_flood_mapping", "demo_label": "TRAINED OPTICAL–SAR FLOOD MODEL",
            "sources": {role: {"asset_id": asset.id, "sha256": asset.sha256} for role, asset in roles.items()},
            "key_findings": [], "uncertainty": ["Confidence has not been calibrated. The model was evaluated on one flood event."],
            "evidence_validation": {"status": "INSUFFICIENT_EVIDENCE",
                                    "notes": ["The prediction mask uses the optical raster grid."]},
        })
        last = db.scalar(select(func.max(ExecutionStep.step_index)).where(ExecutionStep.mission_id == mission_id))
        step = ExecutionStep(
            mission_id=mission_id, step_index=(last or 0) + 1, stage="workflow_execution",
            service_name=result["model"], status="completed", started_at=started,
            completed_at=datetime.now(timezone.utc), input_summary="Nine-band Sentinel-2 and dual-polarization Sentinel-1.",
            output_summary="Fused flood mask and pixel-level comparison of the two single-sensor predictions.",
        )
        db.add(step)
        db.flush()
        parameters = result["parameters"]
        db.add(ModelExecution(
            step_id=step.id, implementation=result["model"], inference_kind="trained",
            version=result["checkpoint_revision"], checkpoint=result["checkpoint_sha256"], parameters=parameters,
        ))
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
        db.commit()
        return result
    except Exception:
        db.rollback()
        if artifact is not None:
            artifact.unlink(missing_ok=True)
        raise
    finally:
        RUN_LOCK.release()
