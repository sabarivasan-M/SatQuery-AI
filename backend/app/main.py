from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import bitemporal, missions, model_registry, optical_sar, raster_preflight, regions, single_image
from app.db.migrations import migrate_database
from app.db.session import engine

migrate_database(engine)

app = FastAPI(title="SatQuery AI — Prototype Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5180", "http://127.0.0.1:5180"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(missions.router)
app.include_router(regions.router)
app.include_router(model_registry.router)
app.include_router(raster_preflight.router)
app.include_router(single_image.router)
app.include_router(bitemporal.router)
app.include_router(optical_sar.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "satquery-ai-backend", "mode": "DEMO / PROTOTYPE"}
