"""Store validated originals for native analysis workflows."""
from datetime import timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import rasterio
from sqlalchemy.orm import Session

from app.core.config import UPLOAD_DIR
from app.db.models import ExecutionStep, Mission, ModelExecution, OutputArtifact, RasterAsset, UploadedRegion
from app.services.audit import record_audit
from app.services.raster_ingestion import parse_acquisition_datetime
from app.services.raster_pairs import RasterInput

UPLOAD_DIRECTORY = UPLOAD_DIR


def wgs84_bbox(corners: list[tuple[float, float]]) -> tuple[list[float], bool]:
    """Compute [west, south, east, north] supporting antimeridian-crossing scenes (RFC 7946)."""
    longitude, latitude = zip(*corners)
    south, north = float(min(latitude)), float(max(latitude))
    if max(longitude) - min(longitude) <= 180:
        return [float(min(longitude)), south, float(max(longitude)), north], False
    shifted = [lon + 360.0 if lon < 0 else lon for lon in longitude]
    west = ((min(shifted) + 180.0) % 360.0) - 180.0
    east = ((max(shifted) + 180.0) % 360.0) - 180.0
    return [float(west), south, float(east), north], True


def prepare_native_upload(
    db: Session, result: dict, inputs: list[tuple[RasterInput, str]], query: str,
) -> str:
    mode = result["mode"]
    primary = result["assets"][0]
    bbox, crosses_antimeridian = wgs84_bbox(primary["wgs84_corners"])
    region_key = f"native-{uuid4().hex}"
    db.add(UploadedRegion(
        key=region_key, label=inputs[0][1], description="Native GeoTIFF upload",
        bbox=bbox,
        modes=[mode], metadata_source="native_geotiff",
    ))
    mission = Mission(
        title=inputs[0][1], query_text=query, mode=mode, region_key=region_key,
        status="pending", is_demo=False,
        validation={**{key: result[key] for key in ("mode", "alignment")}, "crosses_antimeridian": crosses_antimeridian},
    )
    db.add(mission)
    roles = {"single_image": ["single"], "bi_temporal": ["before", "after"], "optical_sar": ["optical", "sar"]}

    created = []
    try:
        db.flush()
        mission_id = mission.id
        step = ExecutionStep(
            mission_id=mission_id, step_index=1, stage="input_validation",
            service_name="Native raster validation", status="completed",
            input_summary=f"{mode}: {len(inputs)} native GeoTIFF input(s)",
            output_summary="Input metadata and compatibility checks passed.",
        )
        db.add(step)
        db.flush()
        execution = ModelExecution(
            step_id=step.id, implementation="Rasterio/GDAL", inference_kind="preprocessing",
            version=f"Rasterio {rasterio.__version__}, GDAL {rasterio.__gdal_version__}",
            parameters={"alignment": result["alignment"], "mode": mode},
        )
        db.add(execution)
        db.flush()
        UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
        for (item, name), metadata, role in zip(inputs, result["assets"], roles[mode]):
            storage_key = f"{uuid4().hex}.tif"
            target = UPLOAD_DIRECTORY / storage_key
            digest = sha256()
            with item.path.open("rb") as source, target.open("xb") as destination:
                created.append(target)
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    destination.write(chunk)
            acquired_at = (
                item.acquired_at.astimezone(timezone.utc)
                if item.acquired_at
                else parse_acquisition_datetime(metadata.get("acquired_at"))
            )
            provenance = metadata.get("provenance") or {}
            db.add(RasterAsset(
                mission_id=mission_id, region_key=region_key, role=role, original_name=name,
                storage_key=storage_key, sha256=digest.hexdigest(), acquisition_time=acquired_at,
                raster_metadata={key: value for key, value in metadata.items() if key != "preview_png_base64"},
                sensor_metadata={
                    "modality": metadata["modality"],
                    "modality_source": metadata["modality_source"],
                    "acquisition_source": metadata["acquisition_source"],
                    "sensor": provenance.get("sensor"),
                    "platform": provenance.get("platform"),
                    "sidecar": provenance.get("sidecar"),
                },
            ))
        artifact_key = f"{uuid4().hex}.json"
        artifact_path = UPLOAD_DIRECTORY / artifact_key
        with artifact_path.open("x", encoding="utf-8") as output:
            created.append(artifact_path)
            json.dump({
                **mission.validation,
                "assets": [
                    {key: value for key, value in metadata.items() if key != "preview_png_base64"}
                    for metadata in result["assets"]
                ],
            }, output, allow_nan=False)
        db.add(OutputArtifact(
            execution_step_id=step.id, kind="raster_validation_manifest", storage_key=artifact_key,
        ))
        record_audit(
            db, "native_upload_prepared", mission_id=mission_id,
            details=f"Prepared {mode} mission with {len(inputs)} native GeoTIFF asset(s).",
        )
        db.commit()
    except Exception:
        db.rollback()
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return mission_id
