# SatQuery AI — Phase-Wise Implementation TODO

Audit of the `sih2k26` codebase across backend, frontend, scripts, tests, and deployment configuration.

---

## Phase 1 — Native Raster Ingestion & Preflight

### Completed
- [x] Native GeoTIFF metadata inspector & CLI (`inspect_geotiff`, `write_preview`) with file/decoded size limits, band limits, CRS/affine validation, WGS84 corner reprojection, and aspect-preserving RGBA previews ([backend/app/services/raster_ingestion.py](backend/app/services/raster_ingestion.py))
- [x] Pair compatibility validator & bounded aligned-window reader (`validate_rasters`, `read_aligned_window`) enforcing 85% valid-mask overlap, modality rules, strictly increasing timezone-aware timestamps, and nearest-neighbor `WarpedVRT` alignment ([backend/app/services/raster_pairs.py](backend/app/services/raster_pairs.py))
- [x] Multipart preflight endpoint `POST /api/rasters/preflight` ([backend/app/api/routes/raster_preflight.py](backend/app/api/routes/raster_preflight.py)) and UI component ([frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx))
- [x] Manifest- and SHA-256-verified pixel-space benchmark image inspector (`inspect_benchmark_image`) ([backend/app/services/benchmark_images.py](backend/app/services/benchmark_images.py))
- [x] Ingestion unit tests ([backend/tests/test_raster_ingestion.py](backend/tests/test_raster_ingestion.py), [backend/tests/test_raster_pairs.py](backend/tests/test_raster_pairs.py), [backend/tests/test_phase1_completion.py](backend/tests/test_phase1_completion.py))
- [x] Migrated primary upload UI ([frontend/src/features/upload-analysis/UploadAnalysis.tsx](frontend/src/features/upload-analysis/UploadAnalysis.tsx)) to the native GeoTIFF preflight flow (with legacy prototype form collapsed) and updated GeoTIFF uploads in [backend/app/api/routes/missions.py](backend/app/api/routes/missions.py) to record real WGS84 bboxes
- [x] Added automatic GeoTIFF tag & STAC/JSON sidecar provenance parsing (`extract_provenance`, `parse_acquisition_datetime`) in [backend/app/services/raster_ingestion.py](backend/app/services/raster_ingestion.py), [backend/app/services/raster_pairs.py](backend/app/services/raster_pairs.py), and [backend/app/services/native_uploads.py](backend/app/services/native_uploads.py)
- [x] Added generic SAR GRD preprocessing (`preprocess_sar_grd`, `lee_filter`) and gradient-based physical co-registration verification (`verify_coregistration`) in [backend/app/services/sar_preprocessing.py](backend/app/services/sar_preprocessing.py) and `POST /api/rasters/sar-preprocess`
- [x] Exposed pixel-space benchmark image inspection via `GET /api/rasters/benchmark-samples`, `GET /api/rasters/benchmark-inspect/{benchmark}/{sample_id}`, and the Benchmark Pixel-Space Inspector UI in [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)
- [x] Added antimeridian-crossing raster bbox support (`wgs84_bbox`) in [backend/app/services/native_uploads.py](backend/app/services/native_uploads.py)

### Yet to be Completed
- *(All Phase 1 tasks completed)*

---

## Phase 2 — Persistence & Provenance Storage

### Completed
- [x] Relational ORM schema for `Mission`, `Observation`, `UploadedRegion`, `RasterAsset`, `ModelExecution`, `OutputArtifact`, `ModelRegistryEntry`, `Evidence`, `ExecutionStep`, `AuditLogEntry`, and `ExternalObservation` ([backend/app/db/models.py](backend/app/db/models.py))
- [x] Idempotent additive SQLite migration (`SCHEMA_VERSION = 1`) ([backend/app/db/migrations.py](backend/app/db/migrations.py))
- [x] Byte-exact original GeoTIFF archival under `backend/uploads/` and validation manifest persistence via `prepare_native_upload` ([backend/app/services/native_uploads.py](backend/app/services/native_uploads.py))
- [x] Mission detail API returning `model_executions`, `raster_assets`, and `output_artifacts` ([backend/app/api/routes/missions.py](backend/app/api/routes/missions.py))
- [x] Persistence and preparation unit tests ([backend/tests/test_persistence.py](backend/tests/test_persistence.py), [backend/tests/test_native_preparation.py](backend/tests/test_native_preparation.py), [backend/tests/test_phase2_completion.py](backend/tests/test_phase2_completion.py))
- [x] Bridged native `RasterAsset` missions with Workspace, Results & Evidence, Knowledge Graph, and RasterPreflight navigation ([backend/app/services/knowledge_graph.py](backend/app/services/knowledge_graph.py), [frontend/src/features/workspace/Workspace.tsx](frontend/src/features/workspace/Workspace.tsx), [frontend/src/features/results-evidence/ResultsEvidence.tsx](frontend/src/features/results-evidence/ResultsEvidence.tsx), [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx))
- [x] Added `GET /api/artifacts/{artifact_id}` and `GET /api/rasters/assets/{asset_id}/preview` endpoints ([backend/app/api/routes/missions.py](backend/app/api/routes/missions.py)) and frontend download/preview helpers ([frontend/src/api/client.ts](frontend/src/api/client.ts))
- [x] Added `record_audit` ([backend/app/services/audit.py](backend/app/services/audit.py)), wired `AuditLogEntry` recording across upload, pipeline, inference, feedback, and report routes, and exposed `GET /api/audit-log`
- [x] Added environment-configurable DB URL (`SATQUERY_DATABASE_URL` / `DATABASE_URL`) in [backend/app/db/session.py](backend/app/db/session.py), dialect-aware PostgreSQL migration support in [backend/app/db/migrations.py](backend/app/db/migrations.py), and [001_initial_postgres_postgis.sql](backend/app/db/sql/001_initial_postgres_postgis.sql)

### Yet to be Completed
- *(All Phase 2 tasks completed)*

---

## Phase 3 — Domain Adaptation & Model Setup

### Completed
- [x] Checksum-pinned RemoteCLIP ViT-B/32 loader and cosine candidate ranker (`load_remoteclip`, `rank_text`) ([backend/app/services/remoteclip.py](backend/app/services/remoteclip.py))
- [x] Scene-grouped optical image-text manifest builder (`prepare_manifest`) checking split disjointness by `scene_id` and SHA-256 ([backend/app/services/adaptation_manifest.py](backend/app/services/adaptation_manifest.py))
- [x] EuroSAT RGB rank-8 residual adapter training and OpenAI CLIP / RemoteCLIP baseline comparison (`train`, `compare_openai`) ([backend/app/services/eurosat_adaptation.py](backend/app/services/eurosat_adaptation.py))
- [x] Unit tests ([backend/tests/test_remoteclip.py](backend/tests/test_remoteclip.py), [backend/tests/test_adaptation_manifest.py](backend/tests/test_adaptation_manifest.py), [backend/tests/test_phase3_completion.py](backend/tests/test_phase3_completion.py))
- [x] Added full-split EuroSAT training support (`--full-split` / `per_class=None` with mini-batching) in [backend/app/services/eurosat_adaptation.py](backend/app/services/eurosat_adaptation.py) and non-RGB (`sar`, `multispectral`) + VQA + grounding adaptation pipelines in [backend/app/services/domain_adaptation.py](backend/app/services/domain_adaptation.py)
- [x] Replaced hardcoded adapter path and fixed 10-prompt tuple in [backend/app/api/routes/single_image.py](backend/app/api/routes/single_image.py) with registry-driven resolution ([backend/app/services/adapter_registry.py](backend/app/services/adapter_registry.py), [backend/app/demo_data/model_registry_seed.py](backend/app/demo_data/model_registry_seed.py))
- [x] Added geographic/spatial bounding-box overlap checks across splits in [backend/app/services/adaptation_manifest.py](backend/app/services/adaptation_manifest.py)

### Yet to be Completed
- *(All Phase 3 tasks completed)*

---

## Phase 4 — Single-Image Intelligence (VQA, Captioning, Grounding, Flood Mapping)

### Completed
- [x] Native single-image inference endpoint `POST /api/missions/{mission_id}/single-image-inference` supporting 11 tasks (`vqa`, `caption`, `scene_classification`, `grounding`, `object_grounding`, `sar_flood`, `multispectral_flood`, `sar_flood_vqa`, `multispectral_flood_vqa`, `sar_vqa`, `multispectral_vqa`) ([backend/app/api/routes/single_image.py](backend/app/api/routes/single_image.py))
- [x] Local TinyRS (`Qwen2-VL-2B`) VQA & captioning ([backend/app/services/tinyrs.py](backend/app/services/tinyrs.py))
- [x] Coarse 9-window RemoteCLIP region retrieval ([backend/app/services/optical_grounding.py](backend/app/services/optical_grounding.py)) and Grounding DINO Tiny object detection ([backend/app/services/dino_grounding.py](backend/app/services/dino_grounding.py))
- [x] STURM 2-band SAR and 9-band Sentinel-2 flood segmentation CNNs + mask-derived flood VQA ([backend/app/services/sar_flood.py](backend/app/services/sar_flood.py))
- [x] Offline VQA/grounding research & pilot scripts ([backend/scripts/evaluate_rsvqa.py](backend/scripts/evaluate_rsvqa.py), [backend/scripts/prepare_rsvqa_test.py](backend/scripts/prepare_rsvqa_test.py), [backend/scripts/train_rsvqa_head.py](backend/scripts/train_rsvqa_head.py), [backend/scripts/prepare_bigearthnet_sar.py](backend/scripts/prepare_bigearthnet_sar.py), [backend/scripts/train_bigearthnet_sar_head.py](backend/scripts/train_bigearthnet_sar_head.py), [backend/scripts/evaluate_grounding_pilot.py](backend/scripts/evaluate_grounding_pilot.py), [backend/scripts/smoke_single_image.py](backend/scripts/smoke_single_image.py))
- [x] Unit tests ([backend/tests/test_dino_grounding.py](backend/tests/test_dino_grounding.py), [backend/tests/test_flood_questions.py](backend/tests/test_flood_questions.py), [backend/tests/test_phase4_completion.py](backend/tests/test_phase4_completion.py))
- [x] Upgraded [backend/app/services/vqa_grounding.py](backend/app/services/vqa_grounding.py) and [backend/app/orchestration/orchestrator.py](backend/app/orchestration/orchestrator.py) to dispatch to trained TinyRS / Grounding DINO models when checkpoints exist (with deterministic fallback)
- [x] Added general-purpose SAR and multispectral VQA (`answer_multisensor_vqa`) in [backend/app/services/multisensor_vqa.py](backend/app/services/multisensor_vqa.py) and wired `sar_vqa` / `multispectral_vqa` into [backend/app/api/routes/single_image.py](backend/app/api/routes/single_image.py) and [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)
- [x] Added multi-object NMS (`nms_boxes`, `regions`) and optional overlapping 2×2 tiled grounding (`tiled_grounding`) in [backend/app/services/dino_grounding.py](backend/app/services/dino_grounding.py) and multi-box overlay rendering in [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)
- [x] Replaced global blocking `RUN_LOCK` with per-mission `mission_inference_slot` and added `SATQUERY_DEVICE` device resolution (`get_device`) in [backend/app/services/inference_runtime.py](backend/app/services/inference_runtime.py) across `single_image.py`, `bitemporal.py`, and `optical_sar.py`

### Yet to be Completed
- *(All Phase 4 tasks completed)*

---

## Phase 5 — Temporal Intelligence (Bi-Temporal Change & CDVQA)

### Completed
- [x] Native bi-temporal optical change endpoint `POST /api/missions/{mission_id}/bitemporal-inference` ([backend/app/api/routes/bitemporal.py](backend/app/api/routes/bitemporal.py))
- [x] Trained OSCD RGB binary change CNN + regex-based binary change VQA ([backend/app/services/optical_change.py](backend/app/services/optical_change.py), [backend/scripts/train_oscd_change.py](backend/scripts/train_oscd_change.py))
- [x] Offline directional building gain/loss models (pixel CNN & frozen ImageNet ResNet-18) and CDVQA pilot evaluator ([backend/app/services/directional_change.py](backend/app/services/directional_change.py), [backend/scripts/train_directional_change.py](backend/scripts/train_directional_change.py), [backend/scripts/demo_directional_change.py](backend/scripts/demo_directional_change.py), [backend/scripts/evaluate_cdvqa_building.py](backend/scripts/evaluate_cdvqa_building.py))
- [x] Unit tests ([backend/tests/test_optical_change.py](backend/tests/test_optical_change.py), [backend/tests/test_directional_change.py](backend/tests/test_directional_change.py), [backend/tests/test_phase5_completion.py](backend/tests/test_phase5_completion.py))
- [x] Upgraded [backend/app/services/change_analysis.py](backend/app/services/change_analysis.py) to dispatch to trained directional/OSCD checkpoints when available (with deterministic fallback)
- [x] Integrated live GeoTIFF directional building gain/loss (`predict_native_pair` in [backend/app/services/directional_change.py](backend/app/services/directional_change.py)) into [backend/app/api/routes/bitemporal.py](backend/app/api/routes/bitemporal.py) (`mode="directional"`) and [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)
- [x] Added general CDVQA (`answer_general_cdvqa`) in [backend/app/services/cdvqa.py](backend/app/services/cdvqa.py) supporting semantic land-cover shifts, building gain/loss direction, location, and area questions (`mode="cdvqa"`)
- [x] Added native CRS pixel-area quantification (`changed_area_ha`, `changed_area_km2`, `valid_area_ha`) and lifted the `1024 × 1024` grid cap via tiled inference in [backend/app/services/optical_change.py](backend/app/services/optical_change.py)
- [x] Added bi-temporal SAR log-ratio change (`predict_sar_change`) and cross-sensor structural change (`predict_cross_sensor_change`) in [backend/app/services/sar_change.py](backend/app/services/sar_change.py), wired into [bitemporal.py](backend/app/api/routes/bitemporal.py), [optical_sar.py](backend/app/api/routes/optical_sar.py), and [RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)

### Yet to be Completed
- *(All Phase 5 tasks completed)*

---

## Phase 6 — Optical–SAR Fusion & Cross-Modal Analysis

### Completed
- [x] Native optical–SAR flood fusion endpoint `POST /api/missions/{mission_id}/optical-sar-inference` recording fused + both unimodal `ModelExecution` steps ([backend/app/api/routes/optical_sar.py](backend/app/api/routes/optical_sar.py))
- [x] Early-feature Sentinel-2 (9-band) + Sentinel-1 (2-band) fusion CNN, alignment helper, and 4-way sensor comparison counts ([backend/app/services/optical_sar_fusion.py](backend/app/services/optical_sar_fusion.py), [backend/scripts/train_sturm_fusion.py](backend/scripts/train_sturm_fusion.py))
- [x] Frontend fusion button and 4-way sensor comparison breakdown ([frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx))
- [x] End-to-end API + multipart upload test ([backend/tests/test_optical_sar_fusion.py](backend/tests/test_optical_sar_fusion.py), [backend/tests/test_phase6_completion.py](backend/tests/test_phase6_completion.py))
- [x] Upgraded [backend/app/services/cross_modal_analysis.py](backend/app/services/cross_modal_analysis.py) with native GeoTIFF optical–SAR dispatch and adaptive Otsu thresholding
- [x] Added confidence-gated residual fusion (`gated_residual_model`, version `"2"`) and cloud-obscured ablation (`evaluate_cloud_ablation`) in [backend/app/services/optical_sar_fusion.py](backend/app/services/optical_sar_fusion.py) & [backend/scripts/train_sturm_fusion.py](backend/scripts/train_sturm_fusion.py), improving fused test IoU from `0.331` to `0.426` (and `0.335` vs `0.324` optical-only under 40% cloud occlusion) in `data/checkpoints/sturm-fusion-gated-seed42/`
- [x] Added non-STURM general optical–SAR fusion (`predict_general_optical_sar`) for `flood_mapping`, `builtup_mapping`, Sentinel, and Cartosat-2S / RISAT sensor profiles ([backend/app/services/general_optical_sar.py](backend/app/services/general_optical_sar.py))
- [x] Added spatial conflict hotspot extraction (`extract_conflict_hotspots`) and cross-modal VQA (`answer_cross_modal_question`) in [optical_sar_fusion.py](backend/app/services/optical_sar_fusion.py), wired into [optical_sar.py](backend/app/api/routes/optical_sar.py) and [RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)

### Yet to be Completed
- *(All Phase 6 tasks completed)*

---

## Phase 7 — Agentic Orchestration & Model Registry

### Completed
- [x] 9-stage `run_mission_pipeline` orchestrator (`_StepLogger`) ([backend/app/orchestration/orchestrator.py](backend/app/orchestration/orchestrator.py))
- [x] Rule-based query understanding (`understand_query`) ([backend/app/services/query_understanding.py](backend/app/services/query_understanding.py)) and registry-backed planner (`classify_tasks`, `select_services`) ([backend/app/orchestration/workflow_planner.py](backend/app/orchestration/workflow_planner.py))
- [x] Model registry API ([backend/app/api/routes/model_registry.py](backend/app/api/routes/model_registry.py)) and UI ([frontend/src/features/model-registry/ModelRegistryScreen.tsx](frontend/src/features/model-registry/ModelRegistryScreen.tsx))
- [x] Connected trained ML services into `_run_native_pipeline` in [backend/app/orchestration/orchestrator.py](backend/app/orchestration/orchestrator.py) with `ModelExecution(inference_kind="trained")` and `OutputArtifact` persistence
- [x] Updated [backend/app/demo_data/model_registry_seed.py](backend/app/demo_data/model_registry_seed.py) with trained models, checkpoint hashes, modality constraints, and JSON dispatch metadata parsed by `select_services`
- [x] Added modality-aware query-driven routing in [backend/app/orchestration/workflow_planner.py](backend/app/orchestration/workflow_planner.py), `POST /api/missions/{mission_id}/run-orchestrator` in [backend/app/api/routes/missions.py](backend/app/api/routes/missions.py), and the **Run Automatic Agentic Workflow** trigger in [frontend/src/features/upload-analysis/RasterPreflight.tsx](frontend/src/features/upload-analysis/RasterPreflight.tsx)
- [x] Populated `query_understanding`, `workflow`, `validation` (`input_checks`/`geo_checks`), all 9 `ExecutionStep` stages, `Evidence`, and `confidence` on native missions, verified by [backend/tests/test_phase7_completion.py](backend/tests/test_phase7_completion.py)

### Yet to be Completed
- *(All Phase 7 tasks completed)*

---

## Phase 8 — Evidence Aggregation, Confidence Calibration, Knowledge Graph & Reporting

### Completed
- [x] Heuristic evidence builder/validator ([backend/app/services/evidence.py](backend/app/services/evidence.py)), weighted confidence estimator ([backend/app/services/confidence.py](backend/app/services/confidence.py)), cross-domain correlation ([backend/app/services/correlation.py](backend/app/services/correlation.py)), and Knowledge Graph builder ([backend/app/services/knowledge_graph.py](backend/app/services/knowledge_graph.py))
- [x] Markdown report export `POST /api/report/{mission_id}` including native `RasterAsset` and `ModelExecution` provenance blocks ([backend/app/api/routes/missions.py](backend/app/api/routes/missions.py))
- [x] Frontend screens: [ResultsEvidence.tsx](frontend/src/features/results-evidence/ResultsEvidence.tsx), [Workspace.tsx](frontend/src/features/workspace/Workspace.tsx), [KnowledgeGraphScreen.tsx](frontend/src/features/knowledge-graph/KnowledgeGraphScreen.tsx), and [Correlation.tsx](frontend/src/features/correlation/Correlation.tsx)
- [x] Added `build_evidence_trained` ([backend/app/services/evidence.py](backend/app/services/evidence.py)) and wired `Evidence` persistence + `validate_evidence` into [single_image.py](backend/app/api/routes/single_image.py), [bitemporal.py](backend/app/api/routes/bitemporal.py), [optical_sar.py](backend/app/api/routes/optical_sar.py), and [orchestrator.py](backend/app/orchestration/orchestrator.py)
- [x] Implemented `calibrate_model_confidence` and calibrated `estimate_confidence` ([backend/app/services/confidence.py](backend/app/services/confidence.py)), removing `"confidence": None` from trained inference endpoints
- [x] Enhanced Knowledge Graph ([backend/app/services/knowledge_graph.py](backend/app/services/knowledge_graph.py)) with `model_execution` and `output_artifact` provenance nodes, and surfaced `ModelExecutions` in [Workspace.tsx](frontend/src/features/workspace/Workspace.tsx) and [ResultsEvidence.tsx](frontend/src/features/results-evidence/ResultsEvidence.tsx)
- [x] Replaced pixel-space proximity in [backend/app/services/correlation.py](backend/app/services/correlation.py) with CRS-aware WGS84 geodesic correlation (`_haversine_km`, `_extract_lonlat`, `proximity_km`) wired into [regions.py](backend/app/api/routes/regions.py), verified by [backend/tests/test_phase8_completion.py](backend/tests/test_phase8_completion.py)

### Yet to be Completed
- *(All Phase 8 tasks completed)*

---

## Phase 9 — Benchmarking & Evaluation

### Completed
- [x] Local benchmark datasets provisioned under `data/benchmarks/` (`bigearthnet-txt`, `cdvqa`, `eurosat-rgb`, `oscd-rgb`, `rsvqa-lr-2k`, `rsvqa-lr-official`, `second-directional`, `sturm-sar-subset`, `vrsbench`)
- [x] Pilot evaluation scripts ([backend/scripts/evaluate_rsvqa.py](backend/scripts/evaluate_rsvqa.py), [backend/scripts/prepare_rsvqa_test.py](backend/scripts/prepare_rsvqa_test.py), [backend/scripts/evaluate_grounding_pilot.py](backend/scripts/evaluate_grounding_pilot.py), [backend/scripts/evaluate_cdvqa_building.py](backend/scripts/evaluate_cdvqa_building.py)) and split metrics in checkpoint `metrics.json` files
- [x] Benchmark UI shell ([frontend/src/features/benchmark/Benchmark.tsx](frontend/src/features/benchmark/Benchmark.tsx))
- [x] Added unified full-split evaluation CLI ([backend/scripts/evaluate_benchmarks.py](backend/scripts/evaluate_benchmarks.py)) covering RSVQA-LR (10,004-question official test index), VRSBench, CDVQA, ISRO/SAC Cartosat-2S + RISAT, and System benchmarks
- [x] Added `BenchmarkRun` ORM model ([backend/app/db/models.py](backend/app/db/models.py)), schema migration ([backend/app/db/migrations.py](backend/app/db/migrations.py)), `benchmark_store.py` (`ingest_existing_reports`, `run_system_benchmark`) ([backend/app/services/benchmark_store.py](backend/app/services/benchmark_store.py)), and `/api/benchmarks` endpoints ([backend/app/api/routes/benchmarks.py](backend/app/api/routes/benchmarks.py))
- [x] Wired [frontend/src/features/benchmark/Benchmark.tsx](frontend/src/features/benchmark/Benchmark.tsx) to live `/api/benchmarks` metrics with **Run System Benchmark** and **Sync Local Reports** controls, verified by [backend/tests/test_phase9_completion.py](backend/tests/test_phase9_completion.py)

### Yet to be Completed
- *(All Phase 9 tasks completed)*

---

## Phase 10 — Production Readiness, Auth, Deployment & CI/CD

### Completed
- [x] FastAPI entrypoint with localhost CORS and `/api/health` ([backend/app/main.py](backend/app/main.py))
- [x] React + Vite + TypeScript frontend ([frontend/package.json](frontend/package.json), [frontend/src/App.tsx](frontend/src/App.tsx))
- [x] Initial backend deployment manifest ([railway.json](railway.json))
- [x] Implement authentication, RBAC, and per-user resource authorization across all `/api/*` endpoints ([backend/app/services/auth.py](backend/app/services/auth.py), [backend/app/api/routes/auth.py](backend/app/api/routes/auth.py), [backend/app/main.py](backend/app/main.py))
- [x] Replace synchronous request-scoped inference and `RUN_LOCK` with a durable async worker queue and job status tracking ([backend/app/services/job_queue.py](backend/app/services/job_queue.py), [backend/app/api/routes/jobs.py](backend/app/api/routes/jobs.py))
- [x] Cache loaded ML weights in [remoteclip.py](backend/app/services/remoteclip.py), [sar_flood.py](backend/app/services/sar_flood.py), [optical_change.py](backend/app/services/optical_change.py), and [optical_sar_fusion.py](backend/app/services/optical_sar_fusion.py), and package ML dependencies ([backend/requirements-ml.txt](backend/requirements-ml.txt)) + checkpoint provisioning for deployment ([railway.json](railway.json))
- [x] Externalize CORS origins, DB URL, upload storage, and checkpoint paths via environment variables and replace `"DEMO / PROTOTYPE"` UI/health labels ([backend/app/core/config.py](backend/app/core/config.py), [backend/app/main.py](backend/app/main.py), [frontend/src/layout/AppShell.tsx](frontend/src/layout/AppShell.tsx), [frontend/src/features/settings/Settings.tsx](frontend/src/features/settings/Settings.tsx))
- [x] Add frontend production serving/reverse proxy, Docker/Compose containers, and CI/CD workflows running backend unit tests, frontend `tsc -b && vite build` / `eslint`, and frontend E2E tests ([Dockerfile.backend](Dockerfile.backend), [Dockerfile.frontend](Dockerfile.frontend), [frontend/nginx.conf](frontend/nginx.conf), [docker-compose.yml](docker-compose.yml), [.github/workflows/ci.yml](.github/workflows/ci.yml))

### Yet to be Completed
*(All Phase 10 tasks completed)*
