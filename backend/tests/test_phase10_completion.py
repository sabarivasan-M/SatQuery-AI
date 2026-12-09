from __future__ import annotations

import os
from pathlib import Path
import time
import unittest
import uuid
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.config import get_cors_origins
from app.db.models import InferenceJob, MissionOwnership, User
from app.db.session import SessionLocal
from app.main import app
from app.services.auth import assert_mission_access, create_access_token, hash_password
from app.services.job_queue import submit_inference_job


REPO_ROOT = Path(__file__).resolve().parents[2]


class Phase10CompletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.created_user_ids: list[str] = []
        self.created_ownership_mission_ids: list[str] = []
        self.created_job_ids: list[str] = []

    def tearDown(self) -> None:
        with SessionLocal() as db:
            for job_id in self.created_job_ids:
                row = db.get(InferenceJob, job_id)
                if row is not None:
                    db.delete(row)
            for mission_id in self.created_ownership_mission_ids:
                row = db.get(MissionOwnership, mission_id)
                if row is not None:
                    db.delete(row)
            for user_id in self.created_user_ids:
                row = db.get(User, user_id)
                if row is not None:
                    db.delete(row)
            db.commit()

    def test_health_and_auth_rbac_enforcement(self) -> None:
        health_res = self.client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        health_body = health_res.json()
        self.assertEqual(health_body.get("status"), "ok")
        self.assertNotEqual(health_body.get("mode"), "DEMO / PROTOTYPE")

        username = f"viewer_{uuid.uuid4().hex[:8]}"
        reg_res = self.client.post(
            "/api/auth/register",
            json={"username": username, "password": "strong-password-123", "role": "viewer"},
        )
        self.assertEqual(reg_res.status_code, 200)
        reg_body = reg_res.json()
        self.created_user_ids.append(reg_body["id"])

        with patch.dict(os.environ, {"SATQUERY_AUTH_REQUIRED": "true"}):
            unauth_res = self.client.get("/api/jobs")
            self.assertEqual(unauth_res.status_code, 401)
            public_health = self.client.get("/api/health")
            self.assertEqual(public_health.status_code, 200)

        login_res = self.client.post(
            "/api/auth/login",
            json={"username": username, "password": "strong-password-123"},
        )
        self.assertEqual(login_res.status_code, 200)
        login_body = login_res.json()
        self.assertEqual(login_body["user"]["role"], "viewer")
        token = login_body["access_token"]

        viewer_write = self.client.post(
            "/api/jobs/missions/nonexistent-mission",
            json={"job_type": "optical_change", "params": {}},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(viewer_write.status_code, 403)

    def test_mission_ownership_isolation(self) -> None:
        with SessionLocal() as db:
            owner = User(
                username=f"owner_{uuid.uuid4().hex[:8]}",
                password_hash=hash_password("pw-1"),
                role="analyst",
            )
            other = User(
                username=f"other_{uuid.uuid4().hex[:8]}",
                password_hash=hash_password("pw-2"),
                role="analyst",
            )
            db.add_all([owner, other])
            db.commit()
            db.refresh(owner)
            db.refresh(other)
            self.created_user_ids.extend([owner.id, other.id])

            mission_id = f"mission-{uuid.uuid4().hex[:8]}"
            ownership = MissionOwnership(mission_id=mission_id, owner_id=owner.id)
            db.add(ownership)
            db.commit()
            db.refresh(ownership)
            self.created_ownership_mission_ids.append(ownership.mission_id)

            # Owner passes
            assert_mission_access(db, mission_id, owner)
            # Another analyst is rejected
            with self.assertRaises(HTTPException) as ctx:
                assert_mission_access(db, mission_id, other)
            self.assertEqual(ctx.exception.status_code, 403)

            # Token roundtrip works for owner
            token = create_access_token(owner)
            self.assertIn(".", token)

    def test_async_inference_job_queue_lifecycle(self) -> None:
        mission_id = f"job-mission-{uuid.uuid4().hex[:8]}"
        with SessionLocal() as db:
            job = submit_inference_job(
                db,
                mission_id=mission_id,
                job_type="unit_test_job",
                payload={"sample": True},
                runner=lambda _worker_db, _job: {"ok": True, "score": 1.0},
            )
            self.created_job_ids.append(job.id)
            job_id = job.id

        deadline = time.monotonic() + 5.0
        final_status = None
        final_result = None
        while time.monotonic() < deadline:
            res = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            final_status = body["status"]
            final_result = body.get("result")
            if final_status in {"completed", "failed"}:
                break
            time.sleep(0.05)

        self.assertEqual(final_status, "completed")
        self.assertEqual(final_result, {"ok": True, "score": 1.0})

    def test_deployment_files_and_env_cors_config(self) -> None:
        required_files = [
            "Dockerfile.backend",
            "Dockerfile.frontend",
            "frontend/nginx.conf",
            "docker-compose.yml",
            ".github/workflows/ci.yml",
            "railway.json",
        ]
        for rel in required_files:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing deployment file: {rel}")

        with patch.dict(os.environ, {"SATQUERY_CORS_ORIGINS": "https://app.example.com, https://ops.example.com"}):
            self.assertEqual(
                get_cors_origins(),
                ["https://app.example.com", "https://ops.example.com"],
            )


if __name__ == "__main__":
    unittest.main()
