from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import raster_preflight
from app.db.migrations import migrate_database
from app.db.models import Mission, UploadedRegion
from app.services.native_uploads import prepare_native_upload, wgs84_bbox
from app.services.raster_ingestion import inspect_geotiff
from app.services.raster_pairs import RasterInput, validate_rasters
from app.services.sar_preprocessing import preprocess_sar_grd, verify_coregistration


class Phase1CompletionTests(unittest.TestCase):
    def test_auto_provenance_from_geotiff_tags_and_stac_sidecar(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sar_path = root / "s1_grd.tif"
            with rasterio.open(
                sar_path, "w", driver="GTiff", width=32, height=32, count=2,
                dtype="float32", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(np.full((2, 32, 32), 0.1, dtype=np.float32))
                dst.set_band_description(1, "VV")
                dst.set_band_description(2, "VH")
                dst.update_tags(TIFFTAG_DATETIME="2025:02:10 06:30:00", SENSOR="Sentinel-1")

            meta = inspect_geotiff(sar_path)
            self.assertEqual(meta["provenance"]["modality"], "sar")
            self.assertEqual(meta["provenance"]["modality_source"], "geotiff_tags")
            self.assertEqual(meta["provenance"]["acquisition_source"], "geotiff_tags")
            self.assertEqual(meta["provenance"]["acquired_at"], "2025-02-10T06:30:00+00:00")

            opt_path = root / "opt.tif"
            with rasterio.open(
                opt_path, "w", driver="GTiff", width=32, height=32, count=3,
                dtype="uint8", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(np.full((3, 32, 32), 120, dtype=np.uint8))
            (root / "opt.json").write_text(json.dumps({
                "properties": {
                    "datetime": "2025-02-09T05:00:00Z",
                    "platform": "Sentinel-2A",
                    "instruments": ["MSI"],
                }
            }), encoding="utf-8")

            validation = validate_rasters("optical_sar", RasterInput(opt_path), RasterInput(sar_path))
            self.assertEqual(validation["assets"][0]["modality"], "optical")
            self.assertEqual(validation["assets"][0]["acquisition_source"], "stac_sidecar")
            self.assertEqual(validation["assets"][1]["modality"], "sar")
            self.assertEqual(validation["assets"][1]["acquisition_source"], "geotiff_tags")

    def test_generic_sar_grd_preprocessing_and_coregistration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            sar_path = root / "raw_grd.tif"
            out_path = root / "preprocessed_grd.tif"
            opt_path = root / "opt.tif"

            grid = np.zeros((64, 64), dtype=np.float32)
            grid[16:48, 16:48] = 1.0
            sar_intensity = np.clip(0.05 + grid * 0.4 + rng.normal(0, 0.03, (64, 64)), 0.001, 2.0).astype(np.float32)
            with rasterio.open(
                sar_path, "w", driver="GTiff", width=64, height=64, count=1,
                dtype="float32", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(sar_intensity, 1)
                dst.set_band_description(1, "VV")

            summary = preprocess_sar_grd(sar_path, destination=out_path, window_size=5)
            self.assertEqual(summary["pipeline"], "generic_sar_grd")
            self.assertTrue(out_path.is_file())
            self.assertLess(summary["bands"][0]["db_min"], 0.0)

            with rasterio.open(
                opt_path, "w", driver="GTiff", width=64, height=64, count=3,
                dtype="uint8", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                opt_band = (50 + grid * 150).astype(np.uint8)
                dst.write(np.stack([opt_band, opt_band, opt_band]))

            coreg = verify_coregistration(opt_path, sar_path)
            self.assertEqual(coreg["status"], "aligned")
            self.assertEqual(coreg["estimated_shift_px"], [0, 0])

    def test_antimeridian_crossing_raster_preparation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "antimeridian.tif"
            # 4 pixels wide starting at 179.0 deg E with 0.5 deg/pixel -> spans 179.0 to 181.0 (-179.0)
            with rasterio.open(
                path, "w", driver="GTiff", width=4, height=4, count=3,
                dtype="uint8", crs="EPSG:4326", transform=from_origin(179.0, 10.0, 0.5, 0.5),
            ) as dst:
                dst.write(np.full((3, 4, 4), 100, dtype=np.uint8))

            validation = validate_rasters("single_image", RasterInput(path, "optical"), None)
            bbox, crosses = wgs84_bbox(validation["assets"][0]["wgs84_corners"])
            self.assertTrue(crosses)
            self.assertGreater(bbox[0], bbox[2])  # RFC 7946: west > east across antimeridian

            engine = create_engine("sqlite://")
            migrate_database(engine)
            with Session(engine) as db, patch("app.services.native_uploads.UPLOAD_DIRECTORY", root / "uploads"):
                mission_id = prepare_native_upload(db, validation, [(RasterInput(path, "optical"), path.name)], "Inspect island")
                mission = db.get(Mission, mission_id)
                region = db.get(UploadedRegion, mission.region_key)
                self.assertTrue(mission.validation["crosses_antimeridian"])
                self.assertGreater(region.bbox[0], region.bbox[2])
            engine.dispose()

    def test_benchmark_inspect_endpoint(self):
        with TemporaryDirectory() as tmp:
            bench_root = Path(tmp)
            vrs_dir = bench_root / "vrsbench"
            vrs_dir.mkdir()
            img_path = vrs_dir / "sample.png"
            Image.new("RGB", (12, 8)).save(img_path)
            (vrs_dir / "images.json").write_text(json.dumps({
                "s1": {"image": "sample.png", "sha256": sha256(img_path.read_bytes()).hexdigest()}
            }), encoding="utf-8")

            with patch.object(raster_preflight, "BENCHMARK_ROOT", bench_root):
                samples = raster_preflight.list_benchmark_samples()
                self.assertEqual(samples, {"vrsbench": ["s1"]})
                inspected = raster_preflight.benchmark_inspect("vrsbench", "s1")
                self.assertEqual(inspected["pixel_extent"], [0, 0, 12, 8])
                self.assertIsNone(inspected["crs"])
                self.assertTrue(inspected["preview_png_base64"])
