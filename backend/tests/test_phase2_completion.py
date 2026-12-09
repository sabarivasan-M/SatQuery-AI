import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.routes import missions
from app.db.migrations import SCHEMA_VERSION, migrate_database
from app.db.models import AuditLogEntry, RasterAsset
from app.schemas.schemas import FeedbackRequest
from app.services.native_uploads import prepare_native_upload
from app.services.raster_pairs import RasterInput, validate_rasters
from test_raster_pairs import make_raster


class Phase2CompletionTests(unittest.TestCase):
    def test_native_mission_knowledge_graph_artifacts_preview_and_audit_log(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "scene.tif"
            make_raster(tif)
            validation = validate_rasters("single_image", RasterInput(tif, "optical"), None)
            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = root / "uploads"

            with Session(engine) as db, \
                 patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                 patch.object(missions, "UPLOAD_DIRECTORY", store):
                mission_id = prepare_native_upload(db, validation, [(RasterInput(tif, "optical"), tif.name)], "Inspect scene")

                # 1. Knowledge graph includes native raster node even with zero Observation rows
                kg = missions.api_knowledge_graph(mission_id, db)
                node_types = {n["type"] for n in kg["nodes"]}
                self.assertIn("observation", node_types)
                self.assertTrue(any(n["id"].startswith("raster:") for n in kg["nodes"]))

                # 2. Artifact retrieval returns persisted JSON manifest
                detail = missions.api_get_mission(mission_id, db)
                artifact = detail.output_artifacts[0]
                resp = missions.api_get_artifact(artifact.id, download=True, db=db)
                self.assertEqual(resp.media_type, "application/json")
                payload = json.loads(Path(resp.path).read_text(encoding="utf-8"))
                self.assertEqual(payload["mode"], "single_image")

                # 3. Raster asset preview endpoint generates and caches a valid PNG
                asset = db.query(RasterAsset).filter(RasterAsset.mission_id == mission_id).one()
                preview_resp = missions.api_get_raster_asset_preview(asset.id, db=db)
                self.assertEqual(preview_resp.media_type, "image/png")
                with Image.open(preview_resp.path) as img:
                    self.assertEqual(img.format, "PNG")

                # 4. Audit log captures upload preparation, feedback, and report generation
                missions.api_update_feedback(mission_id, FeedbackRequest(saved=True), db)
                missions.api_generate_report(mission_id, db)
                logs = missions.api_list_audit_log(mission_id=mission_id, db=db)
                actions = {entry.action for entry in logs}
                self.assertEqual(
                    actions,
                    {"native_upload_prepared", "mission_feedback_updated", "mission_report_generated"},
                )
            engine.dispose()

    def test_postgres_postgis_sql_migration_present(self):
        sql_file = Path(__file__).resolve().parents[1] / "app" / "db" / "sql" / "001_initial_postgres_postgis.sql"
        self.assertTrue(sql_file.is_file())
        content = sql_file.read_text(encoding="utf-8")
        self.assertIn("CREATE EXTENSION IF NOT EXISTS postgis", content)
        self.assertIn("CREATE TABLE IF NOT EXISTS raster_assets", content)
        self.assertIn("CREATE TABLE IF NOT EXISTS audit_log", content)
        self.assertEqual(SCHEMA_VERSION, 1)
