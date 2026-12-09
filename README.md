# SatQuery AI — Agentic Multimodal Geospatial Intelligence Platform

An agentic multimodal geospatial intelligence platform integrating remote-sensing vision-language models, bi-temporal change detection, optical–SAR fusion, and evidence-grounded spatial reasoning.

## Key Capabilities

- **Geospatial Ingestion & Preflight**: Native GeoTIFF/SAFE validation, CRS normalization, antimeridian handling, STAC/metadata provenance extraction, and SAR GRD preprocessing (`sar_preprocessing.py`).
- **Single-Image & Grounded VQA**: RemoteCLIP, RSVQA, Grounding DINO, and multispectral/SAR VQA with NMS bounding-box deduplication and spatial grounding.
- **Bi-Temporal Change Detection**: Tiled optical change detection, directional CDVQA, SAR amplitude/coherence change analysis, and physical area computation in $\text{km}^2$.
- **Optical–SAR Cross-Sensor Fusion**: Gated residual fusion (`optical_sar_fusion.py`), conflict hotspot detection, and cross-modal VQA across optical (Sentinel-2 / Cartosat) and SAR (Sentinel-1 / RISAT) imagery.
- **Agentic Orchestration & Spatial Reasoning**: 9-stage native orchestrator, modality-aware model registry routing, calibrated confidence scoring, CRS-aware geodesic correlation, and persistent knowledge graph generation.
- **Evaluation & Production Readiness**: Automated benchmark suite (CDVQA, ISRO-SAC, RSVQA), JWT/HMAC authentication & RBAC (`admin`, `analyst`, `viewer`), durable async inference job queue, Docker Compose deployment, and GitHub Actions CI.

## Architecture

- **Backend**: FastAPI, SQLAlchemy (SQLite / PostgreSQL + PostGIS), PyTorch, Rasterio (`backend/`)
- **Frontend**: React, TypeScript, Vite, MapLibre GL, D3 Force Knowledge Graph (`frontend/`)
- **Deployment**: `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `frontend/nginx.conf`, and `.github/workflows/ci.yml`

## Quick Start

### Docker Compose

```bash
docker compose up --build
```

### Local Development

**Backend**
```bash
cd backend
pip install -r requirements-ml.txt
uvicorn app.main:app --reload
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

## Verification

- **Backend Unit Tests**: `cd backend && python -m unittest discover -s tests -v` (63 tests passing across Phases 1–10)
- **Frontend Lint & Build**: `cd frontend && npm run lint && npm run build`
