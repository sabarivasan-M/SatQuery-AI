"""Execute trained single-image tasks against a prepared, native RGB mission."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
import rasterio
from rasterio.enums import ColorInterp
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset
from app.db.session import get_db
from app.services.dino_grounding import detect_region
from app.services.eurosat_adaptation import PROMPTS, checksum
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.optical_grounding import retrieve_region
from app.services.raster_ingestion import write_preview
from app.services.remoteclip import rank_text
from app.services.sar_flood import predict as predict_flood
from app.services.tinyrs import predict

router = APIRouter(prefix="/api", tags=["single-image inference"])
CHECKPOINTS = Path(__file__).resolve().parents[4] / "data" / "checkpoints"
RUN_LOCK = Lock()
FLOOD_TASKS = {
    "sar_flood": ("sar", "sturm-sar-cnn-seed42"),
    "multispectral_flood": ("multispectral", "sturm-multispectral-cnn-seed42"),
    "sar_flood_vqa": ("sar", "sturm-sar-cnn-seed42"),
    "multispectral_flood_vqa": ("multispectral", "sturm-multispectral-cnn-seed42"),
}
FLOOD_VQA_TASKS = {"sar_flood_vqa", "multispectral_flood_vqa"}


class SingleImageRequest(BaseModel):
    task: Literal[
        "vqa", "caption", "scene_classification", "grounding", "object_grounding",
        "sar_flood", "multispectral_flood", "sar_flood_vqa", "multispectral_flood_vqa",
    ]


@router.post("/missions/{mission_id}/single-image-inference")
def run_single_image(mission_id: str, request: SingleImageRequest, db: Session = Depends(get_db)):
    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Single-image inference is busy.")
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
        if flood_task and modality != flood_task[0]:
            raise HTTPException(422, f"This flood model requires a {flood_task[0]} tile.")
        if not flood_task and modality not in {"optical", "multispectral"}:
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
            else:
                result = _predict_optical(raw, asset, mission, request.task)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, f"Trained inference was unavailable: {exc}") from exc

        result.update({
            "task": request.task, "raster_asset_id": asset.id, "source_sha256": asset.sha256,
            "demo_label": "TRAINED FLOOD MODEL" if flood_task else "TRAINED OPTICAL MODEL", "key_findings": [],
            "uncertainty": ["This single-model prediction has no calibrated confidence score."],
            "evidence_validation": {
                "status": "INSUFFICIENT_EVIDENCE",
                "notes": ["The prediction is linked to the source raster. Spatial evidence has not been generated."],
            },
        })
        if flood_task:
            result["evidence_validation"]["notes"] = [
                "The overlay shows predicted flooding on the source raster grid. It has not been independently confirmed.",
            ]
        if request.task == "grounding":
            result["evidence_validation"]["notes"] = [
                "The box is a ranked image window. Its similarity score does not confirm the object is present.",
            ]
        if request.task == "object_grounding":
            result["evidence_validation"]["notes"] = [
                "The optical detector produces candidate boxes. A box or score does not independently confirm the object.",
            ]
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
        db.commit()
        return result
    except Exception:
        db.rollback()
        if artifact is not None:
            artifact.unlink(missing_ok=True)
        raise
    finally:
        RUN_LOCK.release()


def _predict_optical(raw: Path, asset: RasterAsset, mission: Mission, task: str) -> dict:
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(raw, driver="GTiff") as dataset:
            if not all(color in dataset.colorinterp for color in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
                raise ValueError("The native raster needs explicit red, green and blue band interpretations.")
    with TemporaryDirectory(prefix="satquery-native-rgb-") as directory:
        preview = Path(directory) / "optical.png"
        write_preview(raw, preview)
        if task == "scene_classification":
            adapter = CHECKPOINTS / "eurosat-remoteclip-comparison-seed42" / "adapter.pt"
            result = rank_text(preview, CHECKPOINTS / "RemoteCLIP-ViT-B-32.pt", list(PROMPTS), adapter_path=adapter)
            result["answer"] = result["ranking"][0]["text"]
            result["parameters"] = {"device": "cpu", "candidate_count": len(PROMPTS)}
            result["adapter_sha256"] = checksum(adapter)
            result["confidence"] = None
        elif task == "grounding":
            result = retrieve_region(
                preview, CHECKPOINTS / "RemoteCLIP-ViT-B-32.pt", mission.query_text,
                (asset.raster_metadata["width"], asset.raster_metadata["height"]),
            )
        elif task == "object_grounding":
            result = detect_region(
                preview, CHECKPOINTS / "grounding-dino-tiny", mission.query_text,
                (asset.raster_metadata["width"], asset.raster_metadata["height"]),
            )
        else:
            result = predict(preview, CHECKPOINTS / "tinyrs", task, mission.query_text)
        return result
