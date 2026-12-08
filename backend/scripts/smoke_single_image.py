import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI
import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.api.routes import missions, raster_preflight, single_image
from app.db.migrations import migrate_database
from app.db.session import get_db

async def main():
    root = Path("../data/samples")
    source = root / "sentinel-temporal/S2A_30TXM_20240502_0_L2A.tif"
    outputs = {}
    with TemporaryDirectory() as temporary:
        workspace = Path(temporary)
        engine = create_engine(f"sqlite:///{workspace / 'smoke.db'}", connect_args={"check_same_thread": False})
        migrate_database(engine)
        app = FastAPI()
        for api in (raster_preflight, single_image, missions):
            app.include_router(api.router)

        def session():
            with Session(engine) as db:
                yield db

        app.dependency_overrides[get_db] = session
        originals = workspace / "originals"
        with patch("app.services.native_uploads.UPLOAD_DIRECTORY", originals), patch.object(single_image, "UPLOAD_DIRECTORY", originals):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                with source.open("rb") as primary:
                    preflight = await client.post("/api/rasters/preflight", data={
                        "mode": "single_image", "primary_modality": "optical",
                        "prepare_query": "Does the satellite image show agricultural fields?",
                    }, files={"primary": (source.name, primary, "image/tiff")})
                preflight.raise_for_status()
                mission = preflight.json()["mission_id"]
                for task in ("vqa", "caption"):
                    answer = await client.post(f"/api/missions/{mission}/single-image-inference", json={"task": task})
                    if not answer.is_success:
                        print(answer.status_code, answer.text, flush=True)
                    answer.raise_for_status()
                    outputs[task] = answer.json()
                    print(task, outputs[task]["answer"], flush=True)
                detail = (await client.get(f"/api/missions/{mission}")).json()
                assert [run["inference_kind"] for run in detail["model_executions"]] == ["preprocessing", "trained", "trained"]
                assert [artifact["kind"] for artifact in detail["output_artifacts"]].count("single_image_prediction") == 2
                (root / "tinyrs-phase4-smoke.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
        engine.dispose()

if __name__ == "__main__":
    asyncio.run(main())
