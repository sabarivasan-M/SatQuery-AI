from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from fastapi import HTTPException
import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.migrations import migrate_database
from app.api.routes.missions import api_get_mission
from app.api.routes.single_image import SingleImageRequest, run_single_image
from app.db.models import Mission, OutputArtifact, RasterAsset, UploadedRegion
from app.services.benchmark_images import inspect_benchmark_image
from app.services.native_uploads import prepare_native_upload
from app.services.raster_pairs import RasterInput, validate_rasters
from app.services.sar_flood import read_sar, read_sturm_tile
from test_raster_pairs import make_raster


class NativePreparationTests(unittest.TestCase):
    def test_native_pair_preparation_retains_originals_with_pending_status(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            optical = directory / "optical.tif"
            sar = directory / "radar.tif"
            make_raster(optical)
            make_raster(sar)
            inputs = [(RasterInput(optical, "optical"), optical.name), (RasterInput(sar, "sar"), sar.name)]
            validation = validate_rasters("optical_sar", inputs[0][0], inputs[1][0])
            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = directory / "originals"
            with Session(engine) as db, patch("app.services.native_uploads.UPLOAD_DIRECTORY", store):
                identifier = prepare_native_upload(db, validation, inputs, "What land cover is visible?")
            with Session(engine) as db:
                mission = db.get(Mission, identifier)
                self.assertEqual(mission.status, "pending")
                self.assertIsNone(mission.result)
                self.assertEqual(db.get(UploadedRegion, mission.region_key).metadata_source, "native_geotiff")
                detail = api_get_mission(identifier, db)
                execution, = detail.model_executions
                artifact, = detail.output_artifacts
                self.assertEqual(execution.inference_kind, "preprocessing")
                self.assertEqual(artifact.execution_step_id, execution.step_id)
                manifest_path = store / db.get(OutputArtifact, artifact.id).storage_key
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["mode"], "optical_sar")
                assets = db.scalars(select(RasterAsset).where(RasterAsset.mission_id == identifier)).all()
                self.assertEqual({asset.role for asset in assets}, {"optical", "sar"})
                for asset in assets:
                    self.assertEqual((store / asset.storage_key).read_bytes(), (directory / asset.original_name).read_bytes())
                    self.assertIsNone(asset.acquisition_time)
                    self.assertEqual(asset.raster_metadata["crs"], "EPSG:32643")
            engine.dispose()

    def test_benchmark_metadata_is_pixel_only_and_requires_manifest_membership(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "vrsbench"
            directory.mkdir()
            image = directory / "sample.png"
            Image.new("RGB", (17, 9)).save(image)
            manifest = {"test-1": {"image": image.name, "sha256": sha256(image.read_bytes()).hexdigest()}}
            (directory / "images.json").write_text(json.dumps(manifest), encoding="utf-8")
            metadata = inspect_benchmark_image(directory.parent, "vrsbench", "test-1")
            self.assertEqual(metadata["pixel_extent"], [0, 0, 17, 9])
            self.assertIsNone(metadata["crs"])
            self.assertIsNone(metadata["pixel_size_in_crs_units"])
            with self.assertRaisesRegex(ValueError, "missing from the configured benchmark"):
                inspect_benchmark_image(directory.parent, "vrsbench", "unknown")
            Image.new("RGB", (20, 10)).save(image)
            with self.assertRaisesRegex(ValueError, "manifest checksum"):
                inspect_benchmark_image(directory.parent, "vrsbench", "test-1")

    def test_rgb_inference_rejects_native_sar_before_loading_a_model(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "sar.tif"
            make_raster(source)
            raster = RasterInput(source, "sar")
            validation = validate_rasters("single_image", raster, None)
            engine = create_engine("sqlite://")
            migrate_database(engine)
            with Session(engine) as db, patch("app.services.native_uploads.UPLOAD_DIRECTORY", directory / "raw"):
                identifier = prepare_native_upload(db, validation, [(raster, source.name)], "What is visible?")
                with self.assertRaises(HTTPException) as error:
                    run_single_image(identifier, SingleImageRequest(task="vqa"), db)
                self.assertEqual(error.exception.status_code, 422)
                self.assertEqual(api_get_mission(identifier, db).status, "pending")
            engine.dispose()

    def test_sar_model_rejects_incompatible_product_before_prediction(self):
        with TemporaryDirectory() as temporary:
            raster = Path(temporary) / "generic-sar.tif"
            make_raster(raster)
            with self.assertRaisesRegex(ValueError, "STURM-preprocessed"):
                read_sar(raster)

    def test_multispectral_loader_preserves_all_nine_bands(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "s2.tif"
            values = np.broadcast_to(np.arange(9, dtype=np.float64)[:, None, None], (9, 128, 128))
            with rasterio.open(
                path, "w", driver="GTiff", width=128, height=128, count=9, dtype="float64",
                crs="EPSG:32630", transform=from_origin(600000, 4600000, 10, 10),
            ) as image:
                image.write(values)
                image.update_tags(pipeline="s2_preprocessing", steps="remove_nana")
            pixels, valid, _ = read_sturm_tile(path, "multispectral")
            self.assertEqual(pixels.dtype, np.dtype("float32"))
            np.testing.assert_array_equal(pixels[:, 64, 64], np.arange(9))
            self.assertTrue(valid.all())
            with self.assertRaisesRegex(ValueError, "Sentinel-1 VV/VH"):
                read_sturm_tile(path, "sar")
