import asyncio
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
import numpy as np
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from app.api.routes import missions, regions
from app.db.migrations import migrate_database
from app.db.models import Mission, UploadedRegion


class PersistenceTests(unittest.TestCase):
    def test_migration_preserves_legacy_mission_and_is_repeatable(self):
        with TemporaryDirectory() as directory:
            engine = create_engine(f"sqlite:///{Path(directory) / 'legacy.db'}")
            Mission.__table__.create(engine)
            with Session(engine) as db:
                db.add(Mission(id="legacy", title="Existing", query_text="Test",
                               mode="single_image", region_key="existing"))
                db.commit()

            migrate_database(engine)
            migrate_database(engine)
            self.assertIn("raster_assets", inspect(engine).get_table_names())
            with Session(engine) as db:
                self.assertEqual(db.get(Mission, "legacy").title, "Existing")
            engine.dispose()

    def test_upload_and_execution_records_survive_reopening_database(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database_url = f"sqlite:///{root / 'upload.db'}"
            engine = create_engine(database_url)
            migrate_database(engine)
            with MemoryFile() as content:
                with content.open(driver="GTiff", width=18, height=10, count=1, dtype="uint8",
                                  crs="EPSG:32643", transform=from_origin(500000, 1600000, 20, 30)) as dataset:
                    dataset.write(np.full((1, 10, 18), 60, dtype=np.uint8))
                original_bytes = content.read()
            with Session(engine) as db, patch.object(missions, "ORIGINAL_UPLOAD_DIR", root / "raw"), \
                 patch.object(missions, "STATIC_DIR", root / "static"), \
                 patch("app.orchestration.orchestrator.STATIC_DIR", root / "static"):
                mission = asyncio.run(missions.api_upload_and_analyze(
                    file=UploadFile(BytesIO(original_bytes), filename="field.tif"),
                    query_text="Describe this scene.", title="Test field", mode="single_image",
                    file_after=None, db=db,
                ))
            engine.dispose()

            engine = create_engine(database_url)
            with Session(engine) as reopened:
                region = regions.api_get_region(mission.region_key, reopened)
                self.assertEqual(region.label, "Test field")
                self.assertEqual(region.metadata_source, "legacy_prototype")
                detail = missions.api_get_mission(mission.id, reopened)
                self.assertEqual(detail.status, "completed")
                asset, = detail.raster_assets
                self.assertEqual(asset.raster_metadata["width"], 18)
                self.assertEqual(asset.raster_metadata["crs"], "EPSG:32643")
                self.assertEqual(asset.raster_metadata["pixel_size_in_crs_units"], [20, 30])
                self.assertIsNone(asset.acquisition_time)
                self.assertEqual(asset.sensor_metadata["provenance"], "unverified")
                self.assertTrue(detail.model_executions)
                self.assertTrue(all(row.inference_kind == "heuristic" for row in detail.model_executions))
                original, = (root / "raw").glob("*.tif")
                self.assertEqual(original.read_bytes(), original_bytes)
            engine.dispose()

    def test_invalid_second_file_creates_no_region_or_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = create_engine("sqlite://")
            migrate_database(engine)
            content = BytesIO()
            Image.new("RGB", (8, 8)).save(content, format="PNG")
            content.seek(0)
            with Session(engine) as db, patch.object(missions, "ORIGINAL_UPLOAD_DIR", root / "raw"), \
                 patch.object(missions, "STATIC_DIR", root / "static"):
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(missions.api_upload_and_analyze(
                        file=UploadFile(content, filename="before.png"),
                        query_text="What changed?", title=None, mode="bi_temporal",
                        file_after=UploadFile(BytesIO(b"bad"), filename="after.png"), db=db,
                    ))
                self.assertEqual(error.exception.status_code, 400)
                self.assertEqual(db.query(UploadedRegion).count(), 0)
                self.assertEqual(db.query(Mission).count(), 0)
                self.assertEqual(list(root.iterdir()), [])
            engine.dispose()
