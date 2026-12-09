"""Durable database-backed async inference job queue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from typing import Callable

from sqlalchemy.orm import Session

from app.db.models import InferenceJob
from app.db.session import SessionLocal

_MAX_WORKERS = max(1, int(os.environ.get("SATQUERY_INFERENCE_WORKERS", "2")))
_EXECUTOR = ThreadPoolExecutor(max_workers=_MAX_WORKERS, thread_name_prefix="satquery-worker")


def submit_inference_job(
    db: Session,
    *,
    mission_id: str,
    job_type: str,
    payload: dict,
    runner: Callable[[Session, InferenceJob], dict],
) -> InferenceJob:
    job = InferenceJob(mission_id=mission_id, job_type=job_type, status="queued", payload=payload)
    db.add(job)
    db.commit()
    db.refresh(job)
    job_id = job.id

    def _execute() -> None:
        with SessionLocal() as worker_db:
            worker_job = worker_db.get(InferenceJob, job_id)
            if worker_job is None:
                return
            worker_job.status = "running"
            worker_job.started_at = datetime.now(timezone.utc)
            worker_db.commit()
            try:
                output = runner(worker_db, worker_job)
                worker_job.status = "completed"
                worker_job.result = output
            except Exception as exc:
                worker_db.rollback()
                worker_job = worker_db.get(InferenceJob, job_id)
                if worker_job is not None:
                    worker_job.status = "failed"
                    worker_job.error = str(exc)
            finally:
                if worker_job is not None:
                    worker_job.completed_at = datetime.now(timezone.utc)
                    worker_db.commit()

    _EXECUTOR.submit(_execute)
    return job
