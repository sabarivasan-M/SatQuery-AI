"""Centralized environment-driven configuration for SatQuery AI."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent

SATQUERY_ENV = os.environ.get("SATQUERY_ENV", "production")
SATQUERY_AUTH_REQUIRED = os.environ.get("SATQUERY_AUTH_REQUIRED", "false").strip().lower() == "true"
SATQUERY_SECRET_KEY = os.environ.get("SATQUERY_SECRET_KEY", "satquery-dev-secret-change-in-production")

UPLOAD_DIR = Path(os.environ.get("SATQUERY_UPLOAD_DIR", str(BACKEND_ROOT / "uploads"))).resolve()
DATA_DIR = Path(os.environ.get("SATQUERY_DATA_DIR", str(REPO_ROOT / "data"))).resolve()
CHECKPOINTS_DIR = Path(os.environ.get("SATQUERY_CHECKPOINTS_DIR", str(DATA_DIR / "checkpoints"))).resolve()


def get_cors_origins() -> list[str]:
    raw = os.environ.get("SATQUERY_CORS_ORIGINS", "")
    if raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5180", "http://127.0.0.1:5180"]
