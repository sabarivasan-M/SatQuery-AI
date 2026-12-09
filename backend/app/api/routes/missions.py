from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from sqlalchemy.orm import Session

from app.db.models import (
    AuditLogEntry, Evidence, ExecutionStep, Mission, ModelExecution, Observation, OutputArtifact, RasterAsset, UploadedRegion,
)
from app.db.session import get_db
from app.demo_data.generate_imagery import IMG_SIZE, STATIC_DIR
from app.demo_data.scenarios import REGIONS
from app.orchestration.orchestrator import PipelineError, run_mission_pipeline
from app.schemas.schemas import (
    AnalyzeRequest,
    AuditLogOut,
    EvidenceOut,
    ExecutionStepOut,
    FeedbackRequest,
    KnowledgeGraphOut,
    MissionDetailOut,
    MissionSummaryOut,
    UnderstandQueryRequest,
    ValidateInputsRequest,
)
from app.services.audit import record_audit
from app.services.geo_utils import bbox_polygon
from app.services.inference_runtime import mission_inference_slot
from app.services.input_validation import validate_geospatial, validate_inputs
from app.services.knowledge_graph import build_knowledge_graph
from app.services.native_uploads import UPLOAD_DIRECTORY, wgs84_bbox
from app.services.query_understanding import understand_query
from app.services.raster_ingestion import inspect_geotiff, write_preview
from app.services.region_catalog import get_region

router = APIRouter(prefix="/api", tags=["missions"])
ORIGINAL_UPLOAD_DIR = Path(__file__).resolve().parents[3] / "uploads"
PROTOTYPE_BBOX = [77.101, 15.602, 77.151, 15.652]
MAX_PROTOTYPE_UPLOAD_BYTES = 32 * 1024 * 1024


def _mission_detail(db: Session, mission: Mission) -> MissionDetailOut:
    region = get_region(db, mission.region_key) or {
        "label": f"User Upload — {mission.title}",
        "description": "User-uploaded observation analyzed via SatQuery AI pipeline.",
        "bbox": PROTOTYPE_BBOX,
        "modes": [mission.mode],
        "metadata_source": "legacy_prototype",
    }
    observations = db.query(Observation).filter(Observation.region_key == mission.region_key).all()
    evidence_items = db.query(Evidence).filter(Evidence.mission_id == mission.id).all()
    steps = (
        db.query(ExecutionStep)
        .filter(ExecutionStep.mission_id == mission.id)
        .order_by(ExecutionStep.step_index)
        .all()
    )
    model_executions = (
        db.query(ModelExecution).join(ExecutionStep)
        .filter(ExecutionStep.mission_id == mission.id)
        .order_by(ExecutionStep.step_index).all()
    )
    raster_assets = db.query(RasterAsset).filter(RasterAsset.mission_id == mission.id).all()
    output_artifacts = (
        db.query(OutputArtifact).join(ModelExecution).join(ExecutionStep)
        .filter(ExecutionStep.mission_id == mission.id).order_by(ExecutionStep.step_index, OutputArtifact.id).all()
    )
    return MissionDetailOut(
        id=mission.id, title=mission.title, query_text=mission.query_text, mode=mission.mode,
        region_key=mission.region_key, status=mission.status, is_demo=mission.is_demo, saved=mission.saved,
        created_at=mission.created_at, updated_at=mission.updated_at,
        result=mission.result, confidence=mission.confidence, workflow=mission.workflow,
        query_understanding=mission.query_understanding, validation=mission.validation,
        region={"key": mission.region_key, **region},
        observations=observations, evidence_items=evidence_items, execution_steps=steps,
        model_executions=model_executions, raster_assets=raster_assets,
        output_artifacts=output_artifacts,
    )


@router.post("/understand-query")
def api_understand_query(req: UnderstandQueryRequest):
    return understand_query(req.query_text)


@router.post("/validate-inputs")
def api_validate_inputs(req: ValidateInputsRequest, db: Session = Depends(get_db)):
    region = get_region(db, req.region_key)
    if region and region.get("metadata_source") == "native_geotiff":
        assets = db.query(RasterAsset).filter(RasterAsset.region_key == req.region_key).all()
        expected_roles = {
            "single_image": {"single"}, "bi_temporal": {"before", "after"}, "optical_sar": {"optical", "sar"},
        }.get(req.mode, set())
        passed = bool(expected_roles) and len(assets) == len(expected_roles) and {
            asset.role for asset in assets
        } == expected_roles and all(
            asset.storage_key and (ORIGINAL_UPLOAD_DIR / asset.storage_key).is_file() for asset in assets
        )
        return {
            "checks": [{
                "key": "native_preflight", "label": "Validated native assets available", "status": passed,
                "detail": "Checks availability of the native originals for the requested mode.",
            }],
            "observations_count": len(assets),
            "overall_status": passed,
        }
    obs = db.query(Observation).filter(Observation.region_key == req.region_key).all()
    role_sets = {
        "bi_temporal": {"before", "after"},
        "optical_sar": {"optical", "sar"},
        "region_centric": {"optical", "sar"},
        "single_image": {"single"},
    }
    needed = role_sets.get(req.mode, set())
    relevant = [o for o in obs if o.role in needed]
    if len(relevant) < len(needed):
        return {
            "checks": [{"key": "availability", "label": "Required observations available", "status": False,
                        "detail": f"Region '{req.region_key}' does not provide the observation roles {needed} needed for '{req.mode}'."}],
            "observations_count": len(relevant),
            "overall_status": False,
        }
    input_result = validate_inputs(relevant)
    geo_result = validate_geospatial(relevant)
    all_checks = input_result["checks"] + geo_result["checks"]
    return {
        "checks": all_checks,
        "observations_count": len(relevant),
        "overall_status": all(c["status"] for c in all_checks),
        "footprint_overlap_ratio": geo_result.get("footprint_overlap_ratio"),
    }


@router.post("/analyze", response_model=MissionDetailOut)
def api_analyze(req: AnalyzeRequest, db: Session = Depends(get_db)):
    if req.region_key not in REGIONS:
        raise HTTPException(404, f"Unknown region '{req.region_key}'")

    mission = Mission(
        title=req.title or f"{REGIONS[req.region_key]['label']} — {req.mode.replace('_', ' ').title()}",
        query_text=req.query_text, mode=req.mode, region_key=req.region_key, status="running",
    )
    db.add(mission)
    db.commit()
    db.refresh(mission)

    try:
        run_mission_pipeline(db, mission)
    except PipelineError as exc:
        raise HTTPException(400, str(exc))

    return _mission_detail(db, mission)


@router.post("/upload-and-analyze", response_model=MissionDetailOut)
async def api_upload_and_analyze(
    file: UploadFile = File(...),
    query_text: str = Form("Describe this scene and analyze land-cover composition."),
    title: str | None = Form(None),
    mode: str = Form("single_image"),
    file_after: UploadFile | None = File(None),
    db: Session = Depends(get_db),
):
    region_key = f"upload-region-{uuid.uuid4().hex}"
    upload_title = (title or "").strip() or f"Upload Analysis — {file.filename or 'Custom Image'}"
    actual_mode = "bi_temporal" if file_after else "single_image"
    uploads = [(file, "before" if file_after else "single")]
    if file_after:
        uploads.append((file_after, "after"))

    decoded = []
    for upload, role in uploads:
        content = await upload.read(MAX_PROTOTYPE_UPLOAD_BYTES + 1)
        if len(content) > MAX_PROTOTYPE_UPLOAD_BYTES:
            raise HTTPException(413, "Prototype upload exceeds the 32 MiB file limit.")
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.width * image.height > 25_000_000:
                    raise HTTPException(413, "Prototype upload exceeds the decoded pixel limit.")
                original_metadata = {
                    "format": image.format, "width": image.width, "height": image.height,
                    "source": "prototype_image_decoder",
                }
                preview = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Invalid or unsupported prototype image.") from exc
        decoded.append((upload.filename or "Uploaded Observation", role, content, original_metadata, preview))

    uploaded_region = UploadedRegion(
        key=region_key,
        label=upload_title,
        description="User-uploaded observation processed by the prototype pipeline.",
        bbox=PROTOTYPE_BBOX,
        modes=[actual_mode],
        metadata_source="legacy_prototype",
    )
    db.add(uploaded_region)
    mission = Mission(
        title=upload_title,
        query_text=query_text.strip() or "Describe this scene and analyze land-cover composition.",
        mode=actual_mode, region_key=region_key, status="running", is_demo=False,
    )
    db.add(mission)
    written_paths = []
    try:
        db.flush()
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        ORIGINAL_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        for name, role, content, original_metadata, preview in decoded:
            token = uuid.uuid4().hex
            filename = f"upload_{token}.png"
            is_tiff = original_metadata["format"] == "TIFF"
            storage_key = f"{token}.tif" if is_tiff else f"{token}.raster"
            original_path = ORIGINAL_UPLOAD_DIR / storage_key
            preview_path = STATIC_DIR / filename
            with original_path.open("xb") as original:
                written_paths.append(original_path)
                original.write(content)
            if is_tiff:
                try:
                    original_metadata = {**inspect_geotiff(original_path), "source": "native_geotiff"}
                    if role in ("single", "before"):
                        real_bbox, _ = wgs84_bbox(original_metadata["wgs84_corners"])
                        uploaded_region.bbox = real_bbox
                except (OSError, ValueError):
                    raise HTTPException(400, "TIFF requires a valid native CRS and affine transform.") from None
            with preview_path.open("xb") as display:
                written_paths.append(preview_path)
                preview.save(display, format="PNG")

            db.add(RasterAsset(
                mission_id=mission.id, region_key=region_key, role=role,
                original_name=name, storage_key=storage_key, preview_path=filename,
                sha256=hashlib.sha256(content).hexdigest(), raster_metadata=original_metadata,
                sensor_metadata={"provenance": "unverified", **(original_metadata.get("provenance") or {})},
            ))
            db.add(Observation(
                mission_id=mission.id, region_key=region_key, name=name, role=role,
                sensor_type="optical", modality="multispectral (RGB)",
                acquisition_time=now - timedelta(days=365) if role == "before" else now,
                crs="EPSG:4326", resolution_m=10.0, bands=["Red", "Green", "Blue"],
                footprint_geometry=bbox_polygon(PROTOTYPE_BBOX),
                preprocessing="Prototype RGB derivative; geospatial metadata is synthetic.",
                image_path=filename, width=IMG_SIZE, height=IMG_SIZE,
            ))
        db.commit()
    except Exception:
        db.rollback()
        for path in written_paths:
            path.unlink(missing_ok=True)
        raise

    try:
        run_mission_pipeline(db, mission)
    except PipelineError as exc:
        raise HTTPException(400, str(exc))

    return _mission_detail(db, mission)


@router.get("/missions", response_model=list[MissionSummaryOut])
def api_list_missions(db: Session = Depends(get_db)):
    return db.query(Mission).order_by(Mission.created_at.desc()).all()


@router.get("/missions/{mission_id}", response_model=MissionDetailOut)
def api_get_mission(mission_id: str, db: Session = Depends(get_db)):
    mission = db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(404, "Mission not found")
    return _mission_detail(db, mission)


@router.post("/missions/{mission_id}/run-orchestrator", response_model=MissionDetailOut)
def api_run_orchestrator(mission_id: str, db: Session = Depends(get_db)):
    mission = db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(404, "Mission not found")
    try:
        slot = mission_inference_slot(mission_id)
        slot.__enter__()
    except BlockingIOError:
        raise HTTPException(409, "Workflow is already running for this mission.")
    try:
        mission.status = "running"
        db.commit()
        run_mission_pipeline(db, mission)
        return _mission_detail(db, mission)
    except PipelineError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise HTTPException(422, f"Orchestrated workflow failed: {exc}") from exc
    finally:
        slot.__exit__(None, None, None)


@router.patch("/missions/{mission_id}/feedback", response_model=MissionSummaryOut)
def api_update_feedback(mission_id: str, req: FeedbackRequest, db: Session = Depends(get_db)):
    mission = db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(404, "Mission not found")
    if req.saved is not None:
        mission.saved = req.saved
    if req.user_feedback is not None:
        mission.user_feedback = req.user_feedback
    record_audit(db, "mission_feedback_updated", mission_id=mission_id, details=f"saved={mission.saved}")
    db.commit()
    db.refresh(mission)
    return mission


@router.get("/evidence/{mission_id}", response_model=list[EvidenceOut])
def api_get_evidence(mission_id: str, db: Session = Depends(get_db)):
    return db.query(Evidence).filter(Evidence.mission_id == mission_id).all()


@router.get("/knowledge-graph/{mission_id}", response_model=KnowledgeGraphOut)
def api_knowledge_graph(mission_id: str, db: Session = Depends(get_db)):
    mission = db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(404, "Mission not found")
    observations = db.query(Observation).filter(Observation.region_key == mission.region_key).all()
    evidence_items = db.query(Evidence).filter(Evidence.mission_id == mission_id).all()
    raster_assets = db.query(RasterAsset).filter(RasterAsset.mission_id == mission_id).all()
    model_executions = (
        db.query(ModelExecution).join(ExecutionStep)
        .filter(ExecutionStep.mission_id == mission_id)
        .order_by(ExecutionStep.step_index).all()
    )
    output_artifacts = (
        db.query(OutputArtifact).join(ModelExecution).join(ExecutionStep)
        .filter(ExecutionStep.mission_id == mission_id).order_by(ExecutionStep.step_index, OutputArtifact.id).all()
    )
    return build_knowledge_graph(
        mission, observations, evidence_items, get_region(db, mission.region_key),
        raster_assets=raster_assets, model_executions=model_executions, output_artifacts=output_artifacts,
    )


@router.post("/report/{mission_id}")
def api_generate_report(mission_id: str, db: Session = Depends(get_db)):
    mission = db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(404, "Mission not found")
    detail = _mission_detail(db, mission)
    native = detail.region.get("metadata_source") == "native_geotiff"
    lines = [
        f"# SatQuery AI — Mission Report", "",
        "**Native raster mission**" if native else "**DEMO / PROTOTYPE OUTPUT** — deterministic prototype analysis.",
        "",
        f"- Mission: {mission.title}", f"- Query: {mission.query_text}", f"- Mode: {mission.mode}",
        f"- Region: {detail.region['label']}", f"- Status: {mission.status}",
        f"- Generated: {mission.updated_at.isoformat()}", "",
        "## AI Assessment", "", (mission.result or {}).get("answer", ""), "",
        "## Key Findings", "",
    ]
    for kf in (mission.result or {}).get("key_findings", []):
        lines.append(f"- {kf}")
    lines += ["", "## Uncertainty / Limitations", ""]
    for u in (mission.result or {}).get("uncertainty", []):
        lines.append(f"- {u}")
    lines += ["", "## Confidence Breakdown", ""]
    conf = mission.confidence or {}
    if conf.get("overall_percent") is None and native:
        lines.append("Calibrated confidence is unavailable for this result.")
    else:
        lines.append(f"Overall: {conf.get('overall_percent')}% ({conf.get('label')})")
    for k, v in (conf.get("components") or {}).items():
        lines.append(f"- {k.replace('_', ' ').title()}: {v}")
    lines += ["", "## Evidence", ""]
    for e in detail.evidence_items:
        lines.append(f"- [{e.validation_status.upper()}] {e.title}: {e.description}")
    if native:
        lines += ["", "## Native inputs and model execution", ""]
        for asset in detail.raster_assets:
            lines.append(f"- {asset.original_name} · {asset.raster_metadata.get('crs')} · SHA-256 {asset.sha256}")
        for execution in detail.model_executions:
            lines.append(f"- {execution.implementation} · {execution.inference_kind} · {execution.version or 'unversioned'}")
    report_text = "\n".join(lines)
    record_audit(db, "mission_report_generated", mission_id=mission_id, details="Exported markdown report.")
    db.commit()
    return {"mission_id": mission_id, "format": "markdown", "content": report_text}


@router.get("/artifacts/{artifact_id}")
def api_get_artifact(artifact_id: str, download: bool = False, db: Session = Depends(get_db)):
    artifact = db.get(OutputArtifact, artifact_id)
    if artifact is None:
        raise HTTPException(404, "Artifact not found.")
    root = UPLOAD_DIRECTORY.resolve()
    target = (root / artifact.storage_key).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(404, "Artifact file is missing.")
    media_type = "application/json" if target.suffix.lower() == ".json" else "application/octet-stream"
    headers = {"Content-Disposition": f'attachment; filename="{artifact.kind}-{artifact.id}{target.suffix}"'} if download else {}
    return FileResponse(target, media_type=media_type, headers=headers)


@router.get("/rasters/assets/{asset_id}/preview")
def api_get_raster_asset_preview(asset_id: str, db: Session = Depends(get_db)):
    asset = db.get(RasterAsset, asset_id)
    if asset is None:
        raise HTTPException(404, "Raster asset not found.")
    if asset.preview_path:
        static_preview = (STATIC_DIR / asset.preview_path).resolve()
        if static_preview.is_relative_to(STATIC_DIR.resolve()) and static_preview.is_file():
            return FileResponse(static_preview, media_type="image/png")
    if not asset.storage_key:
        raise HTTPException(404, "Raster asset has no stored file.")
    root = UPLOAD_DIRECTORY.resolve()
    raw = (root / asset.storage_key).resolve()
    if not raw.is_relative_to(root) or not raw.is_file():
        raise HTTPException(404, "Stored raster file is missing.")
    cached_preview = (root / f"{asset.id}.preview.png").resolve()
    if not cached_preview.is_file():
        write_preview(raw, cached_preview)
    return FileResponse(cached_preview, media_type="image/png")


@router.get("/audit-log", response_model=list[AuditLogOut])
def api_list_audit_log(mission_id: str | None = None, db: Session = Depends(get_db)):
    query = db.query(AuditLogEntry)
    if mission_id is not None:
        query = query.filter(AuditLogEntry.mission_id == mission_id)
    return query.order_by(AuditLogEntry.timestamp.desc()).limit(200).all()
