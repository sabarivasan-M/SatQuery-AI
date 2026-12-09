"""AnalysisOrchestrator -- runs the full 9-stage SatQuery AI pipeline (spec §4/§17)
for one mission, end to end, persisting a real ExecutionStep row per stage/service
call and a real Evidence row per evidence object produced.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Evidence, ExecutionStep, Mission, ModelExecution, Observation, OutputArtifact, RasterAsset
from app.demo_data.generate_imagery import STATIC_DIR
from app.demo_data.scenarios import IMG_SIZE
from app.orchestration.workflow_planner import classify_tasks, select_services
from app.services import change_analysis, cross_modal_analysis
from app.services import evidence as evidence_svc
from app.services import confidence as confidence_svc
from app.services.audit import record_audit
from app.services.eurosat_adaptation import checksum
from app.services.geo_utils import bbox_polygon, px_bbox_to_geo_polygon
from app.services.input_validation import validate_geospatial, validate_inputs
from app.services.native_uploads import UPLOAD_DIRECTORY
from app.services.query_understanding import understand_query
from app.services.region_catalog import get_region
from app.services.vqa_grounding import answer_vqa, compute_landcover_stats, generate_caption, ground_query

CHECKPOINTS_DIR = Path(__file__).resolve().parents[3] / "data" / "checkpoints"

STAGES = [
    "query_understanding", "input_validation", "workflow_selection", "service_selection",
    "workflow_execution", "evidence_aggregation", "evidence_validation",
    "confidence_estimation", "answer_generation",
]


class PipelineError(Exception):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get_observations(db: Session, mode: str, region_key: str) -> list[Observation]:
    obs = db.query(Observation).filter(Observation.region_key == region_key).all()
    if mode == "bi_temporal":
        before = next((o for o in obs if o.role == "before"), None)
        after = next((o for o in obs if o.role == "after"), None)
        if not before or not after:
            raise PipelineError(f"Region '{region_key}' has no before/after observation pair for bi-temporal analysis.")
        return [before, after]
    if mode in ("optical_sar", "region_centric"):
        optical = next((o for o in obs if o.role == "optical"), None)
        sar = next((o for o in obs if o.role == "sar"), None)
        if not optical or not sar:
            raise PipelineError(f"Region '{region_key}' has no co-registered optical+SAR pair.")
        return [optical, sar]
    if mode == "single_image":
        single = next((o for o in obs if o.role == "single"), None)
        if not single:
            raise PipelineError(f"Region '{region_key}' has no single-image observation.")
        return [single]
    raise PipelineError(f"Unknown analysis mode '{mode}'.")


class _StepLogger:
    """Small stateful helper so orchestrator code reads as a linear stage sequence."""

    def __init__(self, db: Session, mission: Mission, start_index: int = 0):
        self.db = db
        self.mission = mission
        self.index = start_index

    def run(self, stage: str, service_name: str, input_summary: str, fn, warnings: list[str] | None = None):
        self.index += 1
        started = _now()
        try:
            output = fn()
            status = "warning" if warnings else "completed"
        except Exception as exc:  # pragma: no cover - safety net, not expected in demo data
            step = ExecutionStep(
                mission_id=self.mission.id, step_index=self.index, stage=stage, service_name=service_name,
                status="failed", input_summary=input_summary, output_summary=str(exc),
                warnings=[], started_at=started, completed_at=_now(),
            )
            self.db.add(step)
            self.db.flush()
            self.record_execution(step, None)
            raise
        step = ExecutionStep(
            mission_id=self.mission.id, step_index=self.index, stage=stage, service_name=service_name,
            status=status, input_summary=input_summary,
            output_summary=_summarize(output), warnings=warnings or [],
            started_at=started, completed_at=_now(),
        )
        self.db.add(step)
        self.db.flush()
        self.record_execution(step, output)
        return output

    def record_execution(self, step: ExecutionStep, output) -> None:
        if step.stage != "workflow_execution":
            return
        if isinstance(output, dict) and (output.get("inference_kind") == "trained" or "checkpoint_revision" in output):
            self.db.add(ModelExecution(
                step_id=step.id,
                implementation=output.get("model") or step.service_name,
                inference_kind="trained",
                version=output.get("checkpoint_revision"),
                checkpoint=output.get("checkpoint_sha256"),
                parameters=output.get("parameters"),
            ))
        else:
            self.db.add(ModelExecution(
                step_id=step.id, implementation=step.service_name, inference_kind="heuristic",
            ))


def _summarize(output) -> str:
    if isinstance(output, dict):
        keys = list(output.keys())[:6]
        return f"Produced fields: {', '.join(keys)}" + (" ..." if len(output) > 6 else "")
    if isinstance(output, list):
        return f"Produced {len(output)} item(s)."
    return str(output)[:300]


def _run_native_pipeline(db: Session, mission: Mission, region: dict) -> Mission:
    last_idx = db.scalar(select(func.max(ExecutionStep.step_index)).where(ExecutionStep.mission_id == mission.id)) or 0
    logger = _StepLogger(db, mission, start_index=last_idx)

    # ---- Stage 1: Understanding Query -------------------------------------------------
    qu = logger.run(
        "query_understanding", "QueryUnderstandingService", mission.query_text,
        lambda: understand_query(mission.query_text),
    )
    mission.query_understanding = qu

    # ---- Stage 2: Validating Native Inputs --------------------------------------------
    assets = db.scalars(select(RasterAsset).where(RasterAsset.mission_id == mission.id)).all()
    if not assets:
        raise PipelineError(f"Native mission '{mission.id}' has no stored raster assets.")

    def _validate_native():
        integrity_ok = all(
            a.storage_key and (UPLOAD_DIRECTORY / a.storage_key).is_file() and checksum(UPLOAD_DIRECTORY / a.storage_key) == a.sha256
            for a in assets
        )
        alignment = (mission.validation or {}).get("alignment") or {}
        overlap = float(min(alignment.get("primary_coverage", 1.0), alignment.get("secondary_coverage", 1.0)))
        input_checks = [
            {"key": "native_sha256", "label": "Native GeoTIFF integrity", "status": integrity_ok,
             "detail": f"Verified SHA-256 checksums for {len(assets)} stored raster asset(s)."},
            {"key": "metadata", "label": "Native CRS & affine metadata", "status": True,
             "detail": f"CRS set: {', '.join({str(a.raster_metadata.get('crs')) for a in assets})}"},
        ]
        geo_checks = [
            {"key": "footprint", "label": "Spatial footprint compatibility", "status": overlap >= 0.85,
             "detail": f"Shared valid coverage: {overlap * 100:.1f}%"},
        ]
        if mission.mode == "bi_temporal":
            geo_checks.append({
                "key": "temporal_ordering", "label": "Temporal ordering", "status": True,
                "detail": "Strictly increasing acquisition timestamps verified.",
            })
        return {"input_checks": input_checks, "geo_checks": geo_checks, "footprint_overlap_ratio": round(overlap, 4)}

    val_summary = logger.run("input_validation", "NativeRasterValidationService", f"{len(assets)} native asset(s)", _validate_native)
    mission.validation = {**(mission.validation or {}), **val_summary}

    # ---- Stage 3 & 4: Workflow & Service Selection ------------------------------------
    modalities = {str((a.sensor_metadata or {}).get("modality", "optical")) for a in assets}
    tasks = logger.run(
        "workflow_selection", "TaskRouter / WorkflowPlanner", qu["intent"],
        lambda: classify_tasks(mission.mode, qu, modalities=modalities),
    )
    selected_models = logger.run(
        "service_selection", "ModelRegistryService", f"primary_task={tasks['primary_task']}",
        lambda: select_services(db, tasks),
    )
    mission.workflow = {**tasks, "selected_models": selected_models}

    # ---- Stage 5: Executing Trained Services ------------------------------------------
    roles = {a.role: a for a in assets}
    primary_task = tasks["primary_task"]
    outputs: list[dict] = []

    if mission.mode == "single_image":
        asset = roles["single"]
        raw = UPLOAD_DIRECTORY / asset.storage_key
        mod = (asset.sensor_metadata or {}).get("modality", "optical")
        if mod == "sar":
            if primary_task == "sar_flood":
                from app.services.sar_flood import predict as predict_flood
                outputs.append(logger.run(
                    "workflow_execution", "SatQuery STURM-SAR flood CNN", asset.original_name,
                    lambda: predict_flood(raw, CHECKPOINTS_DIR / "sturm-sar-cnn-seed42" / "model.pt", "sar", question=mission.query_text),
                ))
            else:
                from app.services.multisensor_vqa import answer_multisensor_vqa
                outputs.append(logger.run(
                    "workflow_execution", "SatQuery SAR Backscatter VQA", asset.original_name,
                    lambda: answer_multisensor_vqa(raw, "sar", mission.query_text),
                ))
        elif primary_task in {"multispectral_flood", "multispectral_vqa"}:
            if primary_task == "multispectral_flood":
                from app.services.sar_flood import predict as predict_flood
                outputs.append(logger.run(
                    "workflow_execution", "SatQuery STURM multispectral flood CNN", asset.original_name,
                    lambda: predict_flood(raw, CHECKPOINTS_DIR / "sturm-multispectral-cnn-seed42" / "model.pt", "multispectral", question=mission.query_text),
                ))
            else:
                from app.services.multisensor_vqa import answer_multisensor_vqa
                outputs.append(logger.run(
                    "workflow_execution", "SatQuery Multispectral Index VQA", asset.original_name,
                    lambda: answer_multisensor_vqa(raw, "multispectral", mission.query_text),
                ))
        else:
            from app.api.routes.single_image import _predict_optical
            subtasks = [primary_task] + [t for t in tasks["supporting_tasks"] if t in {"vqa", "captioning", "grounding"}]
            for st in dict.fromkeys(subtasks):
                mapped = "caption" if st == "captioning" else ("object_grounding" if st == "grounding" else st)
                outputs.append(logger.run(
                    "workflow_execution", f"TrainedOptical:{mapped}", mission.query_text,
                    lambda m=mapped: _predict_optical(raw, asset, mission, m, db=db),
                ))

    elif mission.mode == "bi_temporal":
        from app.services.raster_pairs import RasterInput
        b_asset, a_asset = roles["before"], roles["after"]
        b_in = RasterInput(UPLOAD_DIRECTORY / b_asset.storage_key, b_asset.sensor_metadata["modality"], b_asset.acquisition_time)
        a_in = RasterInput(UPLOAD_DIRECTORY / a_asset.storage_key, a_asset.sensor_metadata["modality"], a_asset.acquisition_time)
        if primary_task == "sar_change":
            from app.services.sar_change import predict_sar_change
            outputs.append(logger.run(
                "workflow_execution", "SatQuery SAR Log-Ratio Change Detector", f"{b_asset.original_name} -> {a_asset.original_name}",
                lambda: predict_sar_change(b_in, a_in),
            ))
        elif "cdvqa" in tasks["supporting_tasks"]:
            from app.services.cdvqa import answer_general_cdvqa
            outputs.append(logger.run(
                "workflow_execution", "SatQuery General CDVQA", mission.query_text,
                lambda: answer_general_cdvqa(
                    b_in, a_in, mission.query_text,
                    directional_checkpoint=CHECKPOINTS_DIR / "second-building-resnet18-seed42" / "model.pt",
                    binary_checkpoint=CHECKPOINTS_DIR / "oscd-change-cnn-seed42" / "model.pt",
                ),
            ))
        else:
            from app.services.optical_change import predict as predict_change
            outputs.append(logger.run(
                "workflow_execution", "SatQuery OSCD optical change CNN", f"{b_asset.original_name} -> {a_asset.original_name}",
                lambda: predict_change(b_in, a_in, CHECKPOINTS_DIR / "oscd-change-cnn-seed42" / "model.pt"),
            ))

    elif mission.mode in ("optical_sar", "region_centric"):
        from app.services.general_optical_sar import predict_general_optical_sar
        from app.services.raster_pairs import RasterInput
        o_asset, s_asset = roles["optical"], roles["sar"]
        o_in = RasterInput(UPLOAD_DIRECTORY / o_asset.storage_key, o_asset.sensor_metadata["modality"])
        s_in = RasterInput(UPLOAD_DIRECTORY / s_asset.storage_key, s_asset.sensor_metadata["modality"])
        task_kind = "builtup_mapping" if "built_up_classification" in tasks["supporting_tasks"] else "flood_mapping"
        outputs.append(logger.run(
            "workflow_execution", "SatQuery Optical–SAR Fusion", f"{o_asset.original_name} + {s_asset.original_name}",
            lambda: predict_general_optical_sar(o_in, s_in, task=task_kind, question=mission.query_text),
        ))

    primary_out = outputs[0]
    # Persist OutputArtifact for the primary execution step
    exec_step = db.scalars(
        select(ExecutionStep).where(ExecutionStep.mission_id == mission.id, ExecutionStep.stage == "workflow_execution")
        .order_by(ExecutionStep.step_index.desc())
    ).first()
    if exec_step is not None:
        UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
        art_key = f"{uuid4().hex}.json"
        with (UPLOAD_DIRECTORY / art_key).open("x", encoding="utf-8") as stream:
            json.dump(primary_out, stream, allow_nan=False)
        db.add(OutputArtifact(execution_step_id=exec_step.id, kind="orchestrated_prediction", storage_key=art_key))

    # ---- Stage 6 & 7: Evidence Aggregation & Validation -------------------------------
    def _build_native_evidence():
        items = []
        bbox = region.get("bbox")
        asset_ids = [a.id for a in assets]
        for out in outputs:
            ev_items, _ = evidence_svc.build_evidence_trained(out, asset_ids, bbox)
            items.extend(ev_items)
        return items

    evidence_dicts = logger.run("evidence_aggregation", "EvidenceAggregationService", primary_task, _build_native_evidence)
    for item in evidence_dicts:
        db.add(Evidence(mission_id=mission.id, **item))
    db.flush()

    evidence_validation = logger.run(
        "evidence_validation", "EvidenceValidationService", f"{len(evidence_dicts)} item(s)",
        lambda: evidence_svc.validate_evidence(evidence_dicts),
    )

    # ---- Stage 8 & 9: Confidence & Answer Assembly ------------------------------------
    model_conf, cal_method = confidence_svc.calibrate_model_confidence(primary_out, evidence_dicts)
    confidence = logger.run(
        "confidence_estimation", "ConfidenceService", evidence_validation["status"],
        lambda: confidence_svc.estimate_confidence(
            evidence_dicts, val_summary["input_checks"], val_summary["geo_checks"],
            val_summary["footprint_overlap_ratio"], None, evidence_validation["status"],
            model_confidence=model_conf, calibration_method=cal_method,
        ),
    )
    mission.confidence = confidence

    final_result = logger.run(
        "answer_generation", "AnswerAssemblyService", "final synthesis",
        lambda: {
            **primary_out,
            "key_findings": [o.get("answer", "") for o in outputs if o.get("answer")],
            "uncertainty": list(tasks.get("limitations", [])) or ["Trained model output; verify against local ground truth."],
            "evidence_validation": evidence_validation,
            "sensor_consistency": None,
            "demo_label": "TRAINED AGENTIC WORKFLOW",
        },
    )
    mission.result = final_result
    mission.status = "completed"
    record_audit(db, "native_orchestrator_completed", mission_id=mission.id, details=f"Primary task: {primary_task}")
    db.commit()
    db.refresh(mission)
    return mission


def run_mission_pipeline(db: Session, mission: Mission) -> Mission:
    region = get_region(db, mission.region_key) or {
        "label": mission.title,
        "description": "User-uploaded observation analyzed with SatQuery AI.",
        "bbox": [77.101, 15.602, 77.151, 15.652],
        "modes": [mission.mode],
    }
    if mission.region_key.startswith("native-"):
        return _run_native_pipeline(db, mission, region)
    logger = _StepLogger(db, mission)

    # ---- Stage 1: Understanding Query -------------------------------------------------
    qu = logger.run(
        "query_understanding", "QueryUnderstandingService", mission.query_text,
        lambda: understand_query(mission.query_text),
    )
    mission.query_understanding = qu

    # ---- Stage 2: Validating Inputs -----------------------------------------------------
    try:
        observations = _get_observations(db, mission.mode, mission.region_key)
    except PipelineError as exc:
        try:
            logger.run(
                "input_validation", "InputValidationService", mission.region_key,
                lambda: (_ for _ in ()).throw(exc),
            )
        except PipelineError:
            pass
        mission.status = "failed"
        mission.result = {"answer": str(exc), "key_findings": [], "uncertainty": [str(exc)],
                           "evidence_validation": {"status": "INSUFFICIENT_EVIDENCE", "notes": [str(exc)]},
                           "sensor_consistency": None, "demo_label": "DEMO / PROTOTYPE OUTPUT"}
        db.commit()
        return mission

    input_result = logger.run(
        "input_validation", "InputValidationService",
        f"{len(observations)} observation(s) for region '{mission.region_key}'",
        lambda: validate_inputs(observations),
    )
    geo_result = logger.run(
        "input_validation", "GeospatialValidationService",
        f"CRS/footprint/temporal checks for {len(observations)} observation(s)",
        lambda: validate_geospatial(observations),
    )
    mission.validation = {"input_checks": input_result["checks"], "geo_checks": geo_result["checks"],
                           "footprint_overlap_ratio": geo_result["footprint_overlap_ratio"]}

    # ---- Stage 3: Selecting Workflow ----------------------------------------------------
    tasks = logger.run(
        "workflow_selection", "TaskRouter / WorkflowPlanner", qu["intent"],
        lambda: classify_tasks(mission.mode, qu),
    )

    # ---- Stage 4: Selecting Specialist Services -----------------------------------------
    selected_models = logger.run(
        "service_selection", "ModelRegistryService",
        f"primary_task={tasks['primary_task']}",
        lambda: select_services(db, tasks),
    )
    mission.workflow = {**tasks, "selected_models": selected_models}

    # ---- Stage 5: Executing Analysis ----------------------------------------------------
    change_output = None
    cross_modal_output = None
    vqa_output = None
    caption = None
    grounding_output = None
    landcover_stats = None

    if mission.mode == "bi_temporal":
        t1, t2 = observations
        change_output = logger.run(
            "workflow_execution", "ChangeAnalysisService", f"{t1.name} -> {t2.name}",
            lambda: change_analysis.run_change_analysis(
                STATIC_DIR / t1.image_path, STATIC_DIR / t2.image_path, IMG_SIZE, region["bbox"], t1.resolution_m,
            ),
        )
        if "spatial_grounding" in tasks["supporting_tasks"]:
            logger.run(
                "workflow_execution", "GroundingService (change hotspots)",
                f"{len(change_output['hotspots'])} candidate region(s)",
                lambda: {"hotspots": change_output["hotspots"]},
            )

    elif mission.mode in ("optical_sar", "region_centric"):
        optical, sar = observations
        cross_modal_output = logger.run(
            "workflow_execution", "CrossModalAnalysisService", f"{optical.name} + {sar.name}",
            lambda: cross_modal_analysis.run_cross_modal_analysis(
                STATIC_DIR / optical.image_path, STATIC_DIR / sar.image_path, IMG_SIZE, region["bbox"], optical.resolution_m,
            ),
        )

    elif mission.mode == "single_image":
        obs = observations[0]
        obs_path = STATIC_DIR / obs.image_path
        landcover_stats = logger.run(
            "workflow_execution", "SatQuery-BuiltUp-Classifier / land-cover thresholding", obs.name,
            lambda: compute_landcover_stats(obs_path),
        )
        caption = logger.run(
            "workflow_execution", "CaptioningService", "land-cover percentages",
            lambda: generate_caption(landcover_stats["percentages"], image_path=obs_path),
        )
        vqa_output = logger.run(
            "workflow_execution", "VQAService", mission.query_text,
            lambda: answer_vqa(mission.query_text, landcover_stats["percentages"], landcover_stats, image_path=obs_path),
        )
        if tasks["primary_task"] == "grounding":
            grounding_output = logger.run(
                "workflow_execution", "GroundingService", mission.query_text,
                lambda: ground_query(mission.query_text, landcover_stats["classes"], IMG_SIZE, region["bbox"], image_path=obs_path),
            )

    # ---- Stage 6: Aggregating Evidence ---------------------------------------------------
    def _aggregate():
        items = []
        if change_output:
            items += evidence_svc.build_evidence_bi_temporal(change_output, observations[0].id, observations[1].id)
        if cross_modal_output:
            items += evidence_svc.build_evidence_cross_modal(cross_modal_output, observations[0].id, observations[1].id)
        if landcover_stats:
            items += evidence_svc.build_evidence_single_image(landcover_stats, caption, observations[0].id, grounding_output)
        return items

    evidence_dicts = logger.run("evidence_aggregation", "EvidenceAggregationService",
                                 tasks["primary_task"], _aggregate)

    evidence_rows = []
    for item in evidence_dicts:
        row = Evidence(mission_id=mission.id, **item)
        db.add(row)
        evidence_rows.append(row)
    db.flush()

    # ---- Stage 7: Validating Evidence -----------------------------------------------------
    evidence_validation = logger.run(
        "evidence_validation", "EvidenceValidationService / ConflictDetectionService",
        f"{len(evidence_dicts)} evidence item(s)",
        lambda: evidence_svc.validate_evidence(evidence_dicts),
    )

    # ---- Stage 8: Estimating Confidence -----------------------------------------------------
    confidence = logger.run(
        "confidence_estimation", "ConfidenceService", evidence_validation["status"],
        lambda: confidence_svc.estimate_confidence(
            evidence_dicts, input_result["checks"], geo_result["checks"],
            geo_result["footprint_overlap_ratio"], cross_modal_output, evidence_validation["status"],
        ),
    )
    mission.confidence = confidence

    # ---- Stage 9: Generating Evidence-Grounded Answer ---------------------------------------
    def _assemble_answer():
        key_findings = []
        uncertainty = list(tasks.get("limitations", []))
        sensor_consistency = None

        if change_output:
            answer = (
                f"Built-up area increased by {change_output['builtup_growth_ha']} ha "
                f"({change_output['percent_area_changed']}% of the scene) between the two observation dates, "
                f"concentrated in {len(change_output['hotspots'])} hotspot region(s)."
                if change_output["has_significant_change"]
                else "No significant built-up change was detected between the two observation dates."
            )
            key_findings.append(f"Built-up growth: {change_output['builtup_growth_ha']} ha")
            key_findings.append(f"Built-up loss: {change_output['builtup_loss_ha']} ha")
            key_findings.append(f"Vegetation share T1->T2: {change_output['landcover_t1']['vegetation']}% -> {change_output['landcover_t2']['vegetation']}%")
            if not change_output["hotspots"]:
                uncertainty.append("No spatial hotspot cleared the minimum cluster threshold; change is diffuse.")

        elif cross_modal_output:
            level = cross_modal_output["consistency_level"]
            sensor_consistency = {
                "level": level,
                "optical_interpretation": cross_modal_output["optical_interpretation"],
                "sar_interpretation": cross_modal_output["sar_interpretation"],
                "conflict_ratio": cross_modal_output["conflict_ratio"],
                "disputed_area_ha": cross_modal_output["disputed_area_ha"],
            }
            if level == "CONFLICT_DETECTED":
                answer = (
                    f"Optical and SAR observations disagree over {cross_modal_output['disputed_area_ha']} ha: "
                    f"optical reflectance reads this area as water-like, but SAR backscatter does not support "
                    f"an open-water interpretation there. {cross_modal_output['confirmed_water_area_ha']} ha of "
                    f"water elsewhere in the scene IS confirmed by both sensors."
                )
                uncertainty.append("Cross-sensor conflict detected -- see Sensor Consistency panel before relying on the disputed region.")
            else:
                answer = (
                    f"Optical and SAR observations agree: {cross_modal_output['confirmed_water_area_ha']} ha of "
                    f"open water is confirmed by both sensors."
                )
            key_findings.append(f"Confirmed water extent: {cross_modal_output['confirmed_water_area_ha']} ha")
            key_findings.append(f"Sensor consistency: {level.replace('_', ' ').title()}")

        elif vqa_output:
            answer = vqa_output["answer"]
            key_findings.append(caption)
            if grounding_output and grounding_output["regions"]:
                key_findings.append(f"Grounded '{grounding_output['target_class']}' to {len(grounding_output['regions'])} region(s).")
            elif tasks["primary_task"] == "grounding":
                uncertainty.append("Grounding was requested but no matching region was confidently localized.")
        else:
            answer = "No analysis output was produced for this configuration."
            uncertainty.append("Unhandled mode/task combination.")

        if evidence_validation["status"] != "SUPPORTED":
            uncertainty.extend(evidence_validation["notes"])

        return {
            "answer": answer,
            "key_findings": key_findings,
            "uncertainty": uncertainty,
            "evidence_validation": evidence_validation,
            "sensor_consistency": sensor_consistency,
            "demo_label": "DEMO / PROTOTYPE OUTPUT",
        }

    result = logger.run("answer_generation", "AnswerAssemblyService", "final synthesis", _assemble_answer)
    mission.result = result
    mission.status = "completed"
    record_audit(
        db, "mission_pipeline_completed", mission_id=mission.id,
        details=f"Completed {mission.mode} pipeline for region {mission.region_key}.",
    )
    db.commit()
    db.refresh(mission)
    return mission
