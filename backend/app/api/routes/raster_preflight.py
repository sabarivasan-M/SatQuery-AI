from base64 import b64encode
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from rasterio.errors import RasterioError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.native_uploads import prepare_native_upload
from app.services.raster_ingestion import write_preview
from app.services.raster_pairs import Modality, RasterInput, validate_rasters

router = APIRouter(prefix="/api", tags=["raster ingestion"])
MAX_UPLOAD_BYTES = 32 * 1024 * 1024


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


@router.post("/rasters/preflight")
def raster_preflight(
    primary: UploadFile = File(...),
    mode: Literal["single_image", "bi_temporal", "optical_sar"] = Form(...),
    primary_modality: Modality = Form(...),
    secondary: UploadFile | None = File(None),
    secondary_modality: Modality | None = Form(None),
    primary_acquired_at: datetime | None = Form(None),
    secondary_acquired_at: datetime | None = Form(None),
    prepare_query: str | None = Form(None, min_length=1, max_length=2000),
    db: Session = Depends(get_db),
) -> dict:
    if (mode == "single_image") != (secondary is None):
        raise HTTPException(422, "Single-image mode requires one file and pair modes require two.")
    if secondary is not None and secondary_modality is None:
        raise HTTPException(422, "Specify the modality of the secondary raster.")
    if secondary is None and (secondary_modality is not None or secondary_acquired_at is not None):
        raise HTTPException(422, "Secondary metadata requires a secondary raster.")
    with TemporaryDirectory(prefix="satquery-preflight-") as directory:
        root = Path(directory)
        primary_path = root / "primary.tif"
        _stage(primary, primary_path)
        second = None
        if secondary is not None and secondary_modality is not None:
            secondary_path = root / "secondary.tif"
            _stage(secondary, secondary_path)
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
