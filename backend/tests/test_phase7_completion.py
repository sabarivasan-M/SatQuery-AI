import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import missions
from app.db.migrations import migrate_database
from app.db.models import ModelRegistryEntry
from app.demo_data.model_registry_seed import MODEL_REGISTRY_SEED
from app.orchestration.orchestrator import STAGES
from app.orchestration.workflow_planner import classify_tasks, select_services
from app.services.native_uploads import prepare_native_upload
from app.services.query_understanding import understand_query
from app.services.raster_pairs import RasterInput, validate_rasters


class Phase7CompletionTests(unittest.TestCase):
    def test_trained_model_registry_and_modality_aware_routing(self):
        engine = create_engine("sqlite://")
        migrate_database(engine)
        with Session(engine) as db:
            for item in MODEL_REGISTRY_SEED:
                db.add(ModelRegistryEntry(status="available", **item))
            db.commit()

            qu_sar = understand_query("Where is water in this SAR image?")
            tasks_sar = classify_tasks("single_image", qu_sar, modalities={"sar"})
            self.assertEqual(tasks_sar["primary_task"], "sar_vqa")
            selected = select_services(db, tasks_sar)
            self.assertTrue(selected)
            self.assertEqual(selected[0]["dispatch"], "sar_flood.predict")

            qu_bt = understand_query("How much change occurred?")
            tasks_bt = classify_tasks("bi_temporal", qu_bt, modalities={"sar"})
            self.assertEqual(tasks_bt["primary_task"], "sar_change")
        engine.dispose()

    def test_native_orchestrator_populates_all_nine_stages_and_provenance(self):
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
                 patch("app.orchestration.orchestrator.UPLOAD_DIRECTORY", store):
                for item in MODEL_REGISTRY_SEED:
                    db.add(ModelRegistryEntry(status="available", **item))
                db.commit()

                val = validate_rasters("single_image", RasterInput(sar_tif, "sar"), None)
                mid = prepare_native_upload(db, val, [(RasterInput(sar_tif, "sar"), sar_tif.name)], "Where is water?")
                detail = missions.api_run_orchestrator(mid, db)

                self.assertEqual(detail.status, "completed")
                self.assertIsNotNone(detail.query_understanding)
                self.assertIsNotNone(detail.workflow)
                self.assertIn("input_checks", detail.validation)
                self.assertIn("geo_checks", detail.validation)
                self.assertEqual(detail.workflow["primary_task"], "sar_vqa")
                executed_stages = {step.stage for step in detail.execution_steps}
                self.assertEqual(executed_stages, set(STAGES))
                self.assertTrue(any(e.inference_kind == "trained" for e in detail.model_executions))
                self.assertTrue(any(a.kind == "orchestrated_prediction" for a in detail.output_artifacts))
                self.assertTrue(detail.evidence_items)
                self.assertIsNotNone(detail.confidence)
                self.assertEqual(detail.result["demo_label"], "TRAINED AGENTIC WORKFLOW")
            engine.dispose()
