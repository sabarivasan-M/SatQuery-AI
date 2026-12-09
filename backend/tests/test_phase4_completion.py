import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import single_image
from app.api.routes.single_image import SingleImageRequest, run_single_image
from app.db.migrations import migrate_database
from app.services.dino_grounding import nms_boxes
from app.services.inference_runtime import get_device, mission_inference_slot
from app.services.native_uploads import prepare_native_upload
from app.services.raster_pairs import RasterInput, validate_rasters
from app.services.vqa_grounding import answer_vqa


class Phase4CompletionTests(unittest.TestCase):
    def test_device_config_and_per_mission_concurrency_slot(self):
        with patch.dict(os.environ, {"SATQUERY_DEVICE": "cpu"}):
            self.assertEqual(get_device(), "cpu")
        with mission_inference_slot("mission-a"):
            # Different mission is not blocked
            with mission_inference_slot("mission-b"):
                pass
            # Same mission is rejected while active
            with self.assertRaises(BlockingIOError):
                with mission_inference_slot("mission-a"):
                    pass

    def test_general_sar_and_multispectral_vqa_endpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sar_tif = root / "generic_sar.tif"
            ms_tif = root / "generic_ms.tif"
            with rasterio.open(
                sar_tif, "w", driver="GTiff", width=32, height=32, count=2,
                dtype="float32", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                arr = np.full((2, 32, 32), 0.2, dtype=np.float32)
                arr[:, :16, :16] = 0.005
                dst.write(arr)
                dst.set_band_description(1, "VV")
                dst.set_band_description(2, "VH")

            with rasterio.open(
                ms_tif, "w", driver="GTiff", width=32, height=32, count=4,
                dtype="uint16", crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                ms = np.full((4, 32, 32), 100, dtype=np.uint16)
                ms[3, :, :] = 400  # High NIR -> vegetation
                dst.write(ms)
                for idx, name in enumerate(("Blue", "Green", "Red", "NIR"), start=1):
                    dst.set_band_description(idx, name)

            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = root / "uploads"
            with Session(engine) as db, \
                 patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                 patch.object(single_image, "UPLOAD_DIRECTORY", store):
                sar_val = validate_rasters("single_image", RasterInput(sar_tif, "sar"), None)
                sar_mid = prepare_native_upload(db, sar_val, [(RasterInput(sar_tif, "sar"), sar_tif.name)], "Where is water?")
                sar_res = run_single_image(sar_mid, SingleImageRequest(task="sar_vqa"), db)
                self.assertEqual(sar_res["task"], "sar_vqa")
                self.assertIn("backscatter", sar_res["answer"].lower())

                ms_val = validate_rasters("single_image", RasterInput(ms_tif, "multispectral"), None)
                ms_mid = prepare_native_upload(db, ms_val, [(RasterInput(ms_tif, "multispectral"), ms_tif.name)], "How much vegetation?")
                ms_res = run_single_image(ms_mid, SingleImageRequest(task="multispectral_vqa"), db)
                self.assertEqual(ms_res["task"], "multispectral_vqa")
                self.assertIn("ndvi", ms_res["answer"].lower())

                # Mismatched modality is rejected
                with self.assertRaises(HTTPException) as err:
                    run_single_image(sar_mid, SingleImageRequest(task="multispectral_vqa"), db)
                self.assertEqual(err.exception.status_code, 422)
            engine.dispose()

    def test_nms_boxes_deduplicates_overlapping_multi_object_detections(self):
        candidates = [
            (0.9, [0.1, 0.1, 0.3, 0.3]),
            (0.8, [0.11, 0.11, 0.31, 0.31]),  # overlaps strongly with 0.9 box
            (0.7, [0.6, 0.6, 0.8, 0.8]),      # distinct second object
        ]
        kept = nms_boxes(candidates, iou_threshold=0.5, max_boxes=5)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0][0], 0.9)
        self.assertEqual(kept[1][0], 0.7)

    def test_vqa_grounding_fallback_when_checkpoints_missing(self):
        with TemporaryDirectory() as tmp:
            with patch("app.services.vqa_grounding.CHECKPOINTS_DIR", Path(tmp)):
                res = answer_vqa("Is there water?", {"water": 12.5, "vegetation": 87.5}, {})
                self.assertIn("12.5%", res["answer"])
