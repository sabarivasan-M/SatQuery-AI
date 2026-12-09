from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import missions, single_image
from app.api.routes.single_image import SingleImageRequest, run_single_image
from app.db.migrations import migrate_database
from app.db.models import ExternalObservation
from app.services.confidence import calibrate_model_confidence
from app.services.correlation import correlate_external_signal
from app.services.evidence import build_evidence_trained, validate_evidence
from app.services.native_uploads import prepare_native_upload
from app.services.raster_pairs import RasterInput, validate_rasters


class Phase8CompletionTests(unittest.TestCase):
    def test_calibrated_confidence_and_trained_evidence(self):
        ranking_res = {
            "model": "RemoteCLIP",
            "answer": "forest",
            "ranking": [{"text": "forest", "score": 0.32}, {"text": "urban", "score": 0.21}],
        }
        items, findings = build_evidence_trained(ranking_res, ["asset-1"], [77.0, 15.0, 77.1, 15.1])
        self.assertTrue(items)
        self.assertEqual(findings, ["forest"])
        self.assertEqual(validate_evidence(items)["status"], "SUPPORTED")

        conf, method = calibrate_model_confidence(ranking_res, items)
        self.assertEqual(method, "cosine_margin_logistic")
        self.assertGreater(conf, 0.9)

    def test_trained_endpoint_persists_evidence_confidence_and_kg_nodes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sar_tif = root / "sar.tif"
            with rasterio.open(
                sar_tif, "w", driver="GTiff", width=32, height=32, count=2, dtype="float32",
                crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                arr = np.full((2, 32, 32), 0.15, dtype=np.float32)
                arr[:, :12, :12] = 0.004
                dst.write(arr)
                dst.set_band_description(1, "VV")
                dst.set_band_description(2, "VH")

            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = root / "uploads"
            with Session(engine) as db, \
                 patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                 patch.object(single_image, "UPLOAD_DIRECTORY", store):
                val = validate_rasters("single_image", RasterInput(sar_tif, "sar"), None)
                mid = prepare_native_upload(db, val, [(RasterInput(sar_tif, "sar"), sar_tif.name)], "Where is water?")
                res = run_single_image(mid, SingleImageRequest(task="sar_vqa"), db)
                self.assertIsNotNone(res["confidence"])
                self.assertNotEqual(res["evidence_validation"]["status"], "INSUFFICIENT_EVIDENCE")
                self.assertTrue(res["key_findings"])

                detail = missions.api_get_mission(mid, db)
                self.assertTrue(detail.evidence_items)
                self.assertEqual(detail.confidence["label"], "CALIBRATED CONFIDENCE ESTIMATION")

                kg = missions.api_knowledge_graph(mid, db)
                kg_types = {n["type"] for n in kg["nodes"]}
                self.assertIn("model_execution", kg_types)
                self.assertIn("output_artifact", kg_types)
            engine.dispose()

    def test_crs_aware_geodesic_correlation(self):
        t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
        near_pts = [
            ExternalObservation(
                region_key="r1", source="Gauge", signal_type="level",
                observed_at=t0 + timedelta(days=i * 5),
                geometry={"type": "Point", "coordinates": [77.105, 15.605]},
                value=float(10 + i * 3), unit="m",
            )
            for i in range(4)
        ]
        near = correlate_external_signal(near_pts, feature_geo=(77.108, 15.608), proximity_km=2.0)
        self.assertTrue(near["spatial_overlap"])
        self.assertEqual(near["support_level"], "POSSIBLE_ASSOCIATION")

        far = correlate_external_signal(near_pts, feature_geo=(78.5, 17.5), proximity_km=2.0)
        self.assertFalse(far["spatial_overlap"])
