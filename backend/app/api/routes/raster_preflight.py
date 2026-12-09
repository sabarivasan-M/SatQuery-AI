from base64 import b64encode
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from rasterio.errors import RasterioError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.benchmark_images import BENCHMARKS, inspect_benchmark_image
from app.services.native_uploads import prepare_native_upload
from app.services.raster_ingestion import write_preview
from app.services.raster_pairs import Modality, RasterInput, validate_rasters
from app.services.sar_preprocessing import preprocess_sar_grd

router = APIRouter(prefix="/api", tags=["raster ingestion"])
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_SIDECAR_BYTES = 1024 * 1024
BENCHMARK_ROOT = Path(__file__).resolve().parents[4] / "data" / "benchmarks"


def _stage(upload: UploadFile, path: Path) -> None:
    if Path(upload.filename or "").suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(415, "Raster preflight accepts TIFF files.")
    total = 0
    with path.open("xb") as output:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Raster exceeds the 32 MiB preflight upload limit.")
            output.write(chunk)


def _stage_sidecar(upload: UploadFile, path: Path) -> None:
    if Path(upload.filename or "").suffix.lower() != ".json":
        raise HTTPException(415, "Sidecar metadata must be a JSON file.")
    data = upload.file.read(MAX_SIDECAR_BYTES + 1)
    if len(data) > MAX_SIDECAR_BYTES:
        raise HTTPException(413, "Sidecar metadata exceeds the 1 MiB limit.")
    path.write_bytes(data)


@router.post("/rasters/preflight")
def raster_preflight(
    primary: UploadFile = File(...),
    mode: Literal["single_image", "bi_temporal", "optical_sar"] = Form(...),
    primary_modality: Modality | None = Form(None),
    secondary: UploadFile | None = File(None),
    secondary_modality: Modality | None = Form(None),
    primary_acquired_at: datetime | None = Form(None),
    secondary_acquired_at: datetime | None = Form(None),
    primary_sidecar: UploadFile | None = File(None),
    secondary_sidecar: UploadFile | None = File(None),
    prepare_query: str | None = Form(None, min_length=1, max_length=2000),
    db: Session = Depends(get_db),
) -> dict:
    if (mode == "single_image") != (secondary is None):
        raise HTTPException(422, "Single-image mode requires one file and pair modes require two.")
    if secondary is None and (secondary_modality is not None or secondary_acquired_at is not None or secondary_sidecar is not None):
        raise HTTPException(422, "Secondary metadata requires a secondary raster.")
    with TemporaryDirectory(prefix="satquery-preflight-") as directory:
        root = Path(directory)
        primary_path = root / "primary.tif"
        _stage(primary, primary_path)
        if primary_sidecar is not None:
            _stage_sidecar(primary_sidecar, root / "primary.json")
        second = None
        if secondary is not None:
            secondary_path = root / "secondary.tif"
            _stage(secondary, secondary_path)
            if secondary_sidecar is not None:
                _stage_sidecar(secondary_sidecar, root / "secondary.json")
            second = RasterInput(secondary_path, secondary_modality, secondary_acquired_at)
        try:
            first = RasterInput(primary_path, primary_modality, primary_acquired_at)
            result = validate_rasters(mode, first, second)
            paths = [primary_path] if second is None else [primary_path, second.path]
            for index, (asset, path) in enumerate(zip(result["assets"], paths)):
                preview = root / f"preview-{index}.png"
                write_preview(path, preview)
                asset["preview_png_base64"] = b64encode(preview.read_bytes()).decode("ascii")
            if prepare_query is not None:
                if not prepare_query.strip():
                    raise ValueError("Enter a nonempty query to prepare a mission.")
                inputs = [(first, primary.filename or "Primary raster")]
                if second is not None and secondary is not None:
                    inputs.append((second, secondary.filename or "Secondary raster"))
                result["mission_id"] = prepare_native_upload(db, result, inputs, prepare_query.strip())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RasterioError as exc:
            raise HTTPException(422, "A raster could not be read or reprojected as a GeoTIFF.") from exc
    return result


@router.post("/rasters/sar-preprocess")
def sar_preprocess(file: UploadFile = File(...), window_size: int = Form(5)) -> dict:
    with TemporaryDirectory(prefix="satquery-sar-") as directory:
        root = Path(directory)
        source = root / "sar.tif"
        _stage(file, source)
        preprocessed = root / "sar_db.tif"
        try:
            summary = preprocess_sar_grd(source, destination=preprocessed, window_size=window_size)
            preview = root / "preview.png"
            write_preview(preprocessed, preview)
            summary["preview_png_base64"] = b64encode(preview.read_bytes()).decode("ascii")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RasterioError as exc:
            raise HTTPException(422, "The SAR file could not be read as a GeoTIFF.") from exc
    return summary


@router.get("/rasters/benchmark-samples")
def list_benchmark_samples() -> dict[str, list[str]]:
    available: dict[str, list[str]] = {}
    for name in sorted(BENCHMARKS):
        manifest = BENCHMARK_ROOT / name / "images.json"
        if manifest.is_file():
            try:
                entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
                if isinstance(entries, dict):
                    available[name] = sorted(entries.keys())[:50]
            except (OSError, ValueError):
                continue
    return available


@router.get("/rasters/benchmark-inspect/{benchmark}/{sample_id}")
def benchmark_inspect(benchmark: str, sample_id: str) -> dict:
    try:
        metadata = inspect_benchmark_image(BENCHMARK_ROOT, benchmark, sample_id)
        manifest = json.loads((BENCHMARK_ROOT / benchmark / "images.json").read_text(encoding="utf-8-sig"))
        image_path = (BENCHMARK_ROOT / benchmark / manifest[sample_id]["image"]).resolve()
        metadata["preview_png_base64"] = b64encode(image_path.read_bytes()).decode("ascii")
        return metadata
    except (OSError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
