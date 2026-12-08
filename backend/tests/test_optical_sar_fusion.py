from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import missions, optical_sar, raster_preflight
from app.db.migrations import migrate_database
from app.db.session import get_db
from app.services.optical_sar_fusion import sensor_comparison


class FusionTests(unittest.TestCase):
    def test_sensor_comparison_partitions_valid_pixels_symmetrically(self):
        optical = np.array([True, True, True, False, False, True])
        sar = np.array([True, False, False, True, False, True])
        valid = np.array([True, True, True, True, True, False])
        direct = sensor_comparison(optical, sar, valid)
        self.assertEqual(list(direct.values()), [1, 2, 1, 1])
        swapped = sensor_comparison(sar, optical, valid)
        self.assertEqual(swapped["optical_only_predicted_flood"], direct["sar_only_predicted_flood"])
        self.assertEqual(swapped["sar_only_predicted_flood"], direct["optical_only_predicted_flood"])

    def test_real_held_out_pair_upload_inference_and_persistence(self):
        dataset = optical_sar.CHECKPOINTS.parent / "benchmarks" / "sturm-sar-subset"
        manifest = dataset / "multispectral-manifest.json"
        models = ("sturm-fusion-cnn-seed42", "sturm-multispectral-cnn-seed42", "sturm-sar-cnn-seed42")
        if not manifest.is_file() or any(not (optical_sar.CHECKPOINTS / name / "model.pt").is_file()
                                         for name in models):
            self.skipTest("Install the STURM subset and the three trained checkpoints.")
        row = next(item for item in json.loads(manifest.read_text(encoding="utf-8"))["rows"]
                   if item["split"] == "test")
        with TemporaryDirectory() as temporary:
            store = Path(temporary) / "originals"
            engine = create_engine(f"sqlite:///{Path(temporary) / 'test.sqlite'}")
            self.addCleanup(engine.dispose)
            migrate_database(engine)

            def test_db():
                with Session(engine) as session:
                    yield session

            app = FastAPI()
            for routes in (raster_preflight, optical_sar, missions):
                app.include_router(routes.router)
            app.dependency_overrides[get_db] = test_db
            with TestClient(app) as client, patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                    patch.object(optical_sar, "UPLOAD_DIRECTORY", store):
                prepared = client.post("/api/rasters/preflight", data={
                    "mode": "optical_sar", "primary_modality": "multispectral",
                    "secondary_modality": "sar", "prepare_query": "Map possible flooding.",
                }, files={
                    field: (row[key], (dataset / row[key]).read_bytes(), "image/tiff")
                    for field, key in (("primary", "multispectral"), ("secondary", "sar"))
                })
                self.assertEqual(prepared.status_code, 200, prepared.text)
                path = "/api/missions/" + prepared.json()["mission_id"]
                predicted = client.post(path + "/optical-sar-inference")
                self.assertEqual(predicted.status_code, 200, predicted.text)
                result = predicted.json()
                mask = Image.open(BytesIO(b64decode(result["mask_png_base64"])))
                self.assertEqual(sum(result["sensor_comparison"].values()), result["valid_pixel_count"])
                self.assertEqual(np.count_nonzero(np.asarray(mask)[..., 3]), result["flood_pixel_count"])
                detail = client.get(path).json()
                self.assertEqual(sum(row["inference_kind"] == "trained" for row in detail["model_executions"]), 3)
                self.assertTrue(any(item["kind"] == "optical_sar_flood_prediction"
                                    for item in detail["output_artifacts"]))
            engine.dispose()
