"""Async inference job submission and status tracking endpoints."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.routes.bitemporal import BitemporalRequest, run_bitemporal
from app.api.routes.optical_sar import OpticalSarRequest, run_fusion
from app.api.routes.single_image import SingleImageRequest, run_single_image
from app.db.models import InferenceJob, Mission
from app.db.session import get_db
from app.orchestration.orchestrator import run_mission_pipeline
from app.schemas.schemas import InferenceJobOut
from app.services.auth import assert_mission_access, get_current_user_optional
from app.services.job_queue import submit_inference_job

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class JobSubmitRequest(BaseModel):
    job_type: Literal["orchestrator", "single_image", "bitemporal", "optical_sar"] = "orchestrator"
    params: dict = {}


@router.post("/missions/{mission_id}", response_model=InferenceJobOut, status_code=202)
def api_submit_job(
    mission_id: str,
    req: JobSubmitRequest,
    db: Session = Depends(get_db),
    user=Depends(get_current_user_optional),
):
    mission = db.get(Mission, mission_id)
    if mission is None:
        raise HTTPException(404, "Mission not found.")
    assert_mission_access(db, mission_id, user)

    def _runner(worker_db: Session, job: InferenceJob) -> dict:
        m = worker_db.get(Mission, mission_id)
        if req.job_type == "orchestrator":
            run_mission_pipeline(worker_db, m)
            return m.result or {"status": m.status}
        if req.job_type == "single_image":
            return run_single_image(mission_id, SingleImageRequest(**req.params), worker_db)
        if req.job_type == "bitemporal":
            return run_bitemporal(mission_id, BitemporalRequest(**req.params), worker_db)
        return run_fusion(mission_id, OpticalSarRequest(**req.params), worker_db)

    return submit_inference_job(db, mission_id=mission_id, job_type=req.job_type, payload=req.params, runner=_runner)


@router.get("/{job_id}", response_model=InferenceJobOut)
def api_get_job(job_id: str, db: Session = Depends(get_db), user=Depends(get_current_user_optional)):
    job = db.get(InferenceJob, job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    assert_mission_access(db, job.mission_id, user)
    return job


@router.get("", response_model=list[InferenceJobOut])
def api_list_jobs(mission_id: str | None = None, db: Session = Depends(get_db)):
    q = select(InferenceJob)
    if mission_id is not None:
        q = q.where(InferenceJob.mission_id == mission_id)
    return db.scalars(q.order_by(InferenceJob.created_at.desc()).limit(100)).all()
