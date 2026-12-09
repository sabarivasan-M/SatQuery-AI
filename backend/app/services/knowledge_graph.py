"""KnowledgeGraphService -- builds the interactive graph (Innovation 4) from the
actual mission record: real observations, real evidence, real computed metrics.
Nothing here is a decorative static diagram.
"""

from __future__ import annotations

from app.db.models import Evidence, Mission, ModelExecution, Observation, OutputArtifact, RasterAsset
from app.db.session import SessionLocal
from app.demo_data.scenarios import EXTERNAL_SIGNAL, OPTICAL_SAR
from app.services.correlation import correlate_external_signal


def build_knowledge_graph(
    mission: Mission, observations: list[Observation], evidence_items: list[Evidence], region: dict | None,
    raster_assets: list[RasterAsset] | None = None, model_executions: list[ModelExecution] | None = None,
    output_artifacts: list[OutputArtifact] | None = None,
) -> dict:
    region = region or {
        "label": mission.title,
        "description": "User-uploaded observation analyzed with SatQuery AI.",
        "bbox": [77.101, 15.602, 77.151, 15.652],
    }
    nodes = []
    edges = []

    region_node_id = f"region:{mission.region_key}"
    nodes.append({
        "id": region_node_id, "type": "region", "label": region["label"],
        "detail": {"description": region["description"], "bbox": region["bbox"]},
    })

    source_node_ids: list[str] = []
    for obs in observations:
        node_id = f"observation:{obs.id}"
        source_node_ids.append(node_id)
        nodes.append({
            "id": node_id, "type": "observation",
            "label": f"{obs.sensor_type.upper()} · {obs.acquisition_time.date()}",
            "detail": {
                "name": obs.name, "sensor_type": obs.sensor_type, "modality": obs.modality,
                "acquisition_time": obs.acquisition_time.isoformat(), "role": obs.role,
                "resolution_m": obs.resolution_m, "model_or_tool": "Data & Metadata Store (catalog)",
            },
        })
        edges.append({
            "source": region_node_id, "target": node_id, "relationship": "has_observation",
            "detail": {"spatial_relationship": "within region footprint"},
        })

    if not observations and raster_assets:
        for asset in raster_assets:
            node_id = f"raster:{asset.id}"
            source_node_ids.append(node_id)
            modality = (asset.sensor_metadata or {}).get("modality", "raster")
            acq = asset.acquisition_time.date().isoformat() if asset.acquisition_time else "undated"
            nodes.append({
                "id": node_id, "type": "observation",
                "label": f"{str(modality).upper()} · {acq}",
                "detail": {
                    "name": asset.original_name,
                    "role": asset.role,
                    "modality": modality,
                    "crs": (asset.raster_metadata or {}).get("crs"),
                    "dimensions": f"{(asset.raster_metadata or {}).get('width')}×{(asset.raster_metadata or {}).get('height')}",
                    "sha256": asset.sha256,
                    "acquisition_time": asset.acquisition_time.isoformat() if asset.acquisition_time else None,
                    "model_or_tool": "Native GeoTIFF Store",
                },
            })
            edges.append({
                "source": region_node_id, "target": node_id, "relationship": "has_observation",
                "detail": {"spatial_relationship": "native GeoTIFF footprint"},
            })

    result_node_id = f"result:{mission.id}"
    result = mission.result or {}
    workflow = mission.workflow or {}
    result_label = {
        "change_detection": "Detected Change", "cross_modal": "Cross-Modal Result",
        "vqa": "Scene Analysis", "captioning": "Scene Analysis", "grounding": "Grounded Region",
    }.get(workflow.get("primary_task"), result.get("task", "Analysis Result").replace("_", " ").title())

    trained_models = [e.implementation for e in (model_executions or []) if e.inference_kind == "trained"]
    produced_by = (
        ", ".join(trained_models)
        or ", ".join(m["name"] for m in workflow.get("selected_models", []))
        or "n/a"
    )
    nodes.append({
        "id": result_node_id, "type": "result", "label": result_label,
        "detail": {
            "produced_by": produced_by,
            "primary_task": workflow.get("primary_task") or result.get("task"),
            "confidence": (mission.confidence or {}).get("overall_percent"),
            "answer": result.get("answer"),
        },
    })
    for source_id in source_node_ids:
        edges.append({
            "source": source_id, "target": result_node_id, "relationship": "produced_result",
            "detail": {"model_or_tool": produced_by},
        })

    feature_keys = {"vegetation": "Vegetation", "water": "Water", "builtup": "Built-Up", "fallow_or_bare": "Fallow / Bare Soil"}
    seen_feature_nodes: set[str] = set()
    for ev in evidence_items:
        node_id = f"evidence:{ev.id}"
        nodes.append({
            "id": node_id, "type": "evidence", "label": ev.title,
            "detail": {
                "description": ev.description, "source_service": ev.source_service,
                "validation_status": ev.validation_status, "strength": ev.strength, "metrics": ev.metrics,
            },
        })
        edges.append({
            "source": result_node_id, "target": node_id, "relationship": "supported_by",
            "detail": {"evidence_type": ev.type, "validation_status": ev.validation_status},
        })

        metrics = ev.metrics or {}
        flat_values = {}
        for v in metrics.values():
            if isinstance(v, dict):
                flat_values.update(v)
        for key, label in feature_keys.items():
            if key in metrics or key in flat_values:
                fnode_id = f"feature:{key}"
                if fnode_id not in seen_feature_nodes:
                    nodes.append({"id": fnode_id, "type": "feature", "label": label, "detail": {}})
                    seen_feature_nodes.add(fnode_id)
                edges.append({
                    "source": node_id, "target": fnode_id, "relationship": "quantifies",
                    "detail": {"value": metrics.get(key, flat_values.get(key))},
                })

    for idx, ex in enumerate(model_executions or []):
        ex_id = f"execution:{ex.step_id}"
        nodes.append({
            "id": ex_id, "type": "model_execution",
            "label": ex.implementation,
            "detail": {
                "inference_kind": ex.inference_kind,
                "version": ex.version,
                "checkpoint": ex.checkpoint,
                "parameters": ex.parameters,
            },
        })
        edges.append({
            "source": ex_id, "target": result_node_id, "relationship": "executed_for",
            "detail": {"step_index": idx + 1, "inference_kind": ex.inference_kind},
        })

    for art in (output_artifacts or []):
        art_id = f"artifact:{art.id}"
        nodes.append({
            "id": art_id, "type": "output_artifact",
            "label": art.kind.replace("_", " ").title(),
            "detail": {"artifact_id": art.id, "kind": art.kind, "execution_step_id": art.execution_step_id},
        })
        edges.append({
            "source": f"execution:{art.execution_step_id}", "target": art_id, "relationship": "persisted_artifact",
            "detail": {"kind": art.kind},
        })

    # Innovation 2 tie-in: for the coastal wetland region, surface the external
    # observation + possible-association nodes automatically.
    if mission.region_key == OPTICAL_SAR["region_key"]:
        db = SessionLocal()
        try:
            from app.db.models import ExternalObservation
            ext_points = db.query(ExternalObservation).filter_by(region_key=mission.region_key).all()
            ambiguous = OPTICAL_SAR["layout"]["ambiguous_patch"]
            corr = correlate_external_signal(ext_points, (ambiguous["cx"], ambiguous["cy"]), region_bbox=region.get("bbox"))
        finally:
            db.close()

        ext_node_id = "external:wading_bird_occurrence"
        nodes.append({
            "id": ext_node_id, "type": "external_signal", "label": "External Observation",
            "detail": {"source": EXTERNAL_SIGNAL["source"], "signal_type": EXTERNAL_SIGNAL["signal_type"]},
        })
        assoc_node_id = "association:wetland_signal"
        nodes.append({
            "id": assoc_node_id, "type": "association", "label": "Possible Association",
            "detail": {
                "support_level": corr["support_level"], "strength": corr["strength"],
                "narrative": corr["narrative"], "disclaimer": corr["disclaimer"],
            },
        })
        edges.append({
            "source": result_node_id, "target": ext_node_id, "relationship": "temporally_nearby",
            "detail": {"note": "Independent environmental signal, same region and time window."},
        })
        edges.append({
            "source": ext_node_id, "target": assoc_node_id, "relationship": "correlated_with",
            "detail": {"type": "correlation, not verified evidence", "strength": corr["strength"]},
        })
        edges.append({
            "source": result_node_id, "target": assoc_node_id, "relationship": "possible_association",
            "detail": {"type": "correlation, not verified evidence"},
        })

    return {"mission_id": mission.id, "nodes": nodes, "edges": edges}
