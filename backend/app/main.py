from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import (
    auth,
    benchmarks,
    bitemporal,
    jobs,
    missions,
    model_registry,
    optical_sar,
    raster_preflight,
    regions,
    single_image,
)
from app.core.config import SATQUERY_ENV, get_cors_origins
from app.db.migrations import migrate_database
from app.db.models import User
from app.db.session import SessionLocal, engine
from app.services.auth import decode_access_token

migrate_database(engine)

app = FastAPI(title="SatQuery AI — Earth Observation Intelligence", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def auth_and_rbac_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in {"/api/health", "/api/auth/login", "/api/auth/register"}:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            try:
                payload = decode_access_token(auth_header.removeprefix("Bearer ").strip())
                with SessionLocal() as db:
                    user = db.get(User, payload["sub"])
                    if user is None or not user.is_active:
                        return JSONResponse({"detail": "User account is inactive or missing."}, status_code=401)
                    if user.role == "viewer" and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                        return JSONResponse({"detail": "Viewer role has read-only access."}, status_code=403)
            except Exception as exc:
                status = getattr(exc, "status_code", 401)
                detail = getattr(exc, "detail", "Invalid authentication credentials.")
                return JSONResponse({"detail": detail}, status_code=status)
        elif os.environ.get("SATQUERY_AUTH_REQUIRED", "false").strip().lower() == "true":
            return JSONResponse({"detail": "Authentication required."}, status_code=401)
    return await call_next(request)


app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(auth.router)
app.include_router(jobs.router)
app.include_router(missions.router)
app.include_router(regions.router)
app.include_router(model_registry.router)
app.include_router(raster_preflight.router)
app.include_router(single_image.router)
app.include_router(bitemporal.router)
app.include_router(optical_sar.router)
app.include_router(benchmarks.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "satquery-ai-backend", "mode": SATQUERY_ENV}
