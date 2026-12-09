"""Benchmark evaluation run storage and live system benchmark endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import BenchmarkRun
from app.db.session import get_db
from app.schemas.schemas import BenchmarkRunOut
from app.services.benchmark_store import ingest_existing_reports, run_system_benchmark

router = APIRouter(prefix="/api", tags=["benchmarks"])


@router.get("/benchmarks", response_model=list[BenchmarkRunOut])
def api_list_benchmarks(db: Session = Depends(get_db)):
    runs = db.scalars(select(BenchmarkRun).order_by(BenchmarkRun.benchmark, BenchmarkRun.created_at.desc())).all()
    if not runs:
        ingest_existing_reports(db)
        run_system_benchmark(db)
        runs = db.scalars(select(BenchmarkRun).order_by(BenchmarkRun.benchmark, BenchmarkRun.created_at.desc())).all()
    return runs


@router.post("/benchmarks/sync")
def api_sync_benchmarks(db: Session = Depends(get_db)) -> dict:
    ingested = ingest_existing_reports(db)
    return {"ingested_count": ingested}


@router.post("/benchmarks/run-system", response_model=BenchmarkRunOut)
def api_run_system_benchmark(db: Session = Depends(get_db)):
    return run_system_benchmark(db)
