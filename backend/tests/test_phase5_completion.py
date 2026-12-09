from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
import torch

from app.api.routes import bitemporal, optical_sar
from app.api.routes.bitemporal import BitemporalRequest, run_bitemporal
from app.api.routes.optical_sar import OpticalSarRequest, run_fusion
from app.db.migrations import migrate_database
from app.services.cdvqa import answer_general_cdvqa
from app.services.directional_change import model as dir_model
from app.services.native_uploads import prepare_native_upload
from app.services.optical_change import MODEL_VERSION, model as oscd_model, predict as predict_optical_change
from app.services.raster_pairs import RasterInput, validate_rasters


def _write_rgb_tif(path: Path, arr: np.ndarray, res: float = 10.0) -> None:
    _, h, w = arr.shape
    with rasterio.open(
        path, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8",
        crs="EPSG:32643", transform=from_origin(500000, 1600000, res, res),
    ) as dst:
        dst.write(arr)
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


class Phase5CompletionTests(unittest.TestCase):
    def test_tiled_optical_change_above_1024_and_physical_area(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1, t2 = root / "t1.tif", root / "t2.tif"
            ckpt = root / "oscd.pt"
            base = np.full((3, 1100, 1100), 50, dtype=np.uint8)
            after = base.copy()
            after[:, 100:200, 100:200] = 220
            _write_rgb_tif(t1, base, res=10.0)
            _write_rgb_tif(t2, after, res=10.0)

            net = oscd_model()
            torch.save({"state_dict": net.state_dict(), "threshold": 0.5, "version": MODEL_VERSION}, ckpt)

            dt1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
            dt2 = datetime(2025, 1, 1, tzinfo=timezone.utc)
            res = predict_optical_change(RasterInput(t1, "optical", dt1), RasterInput(t2, "optical", dt2), ckpt)
            self.assertEqual(res["valid_pixel_count"], 1100 * 1100)
            self.assertAlmostEqual(res["valid_area_ha"], 12100.0, places=2)
            self.assertIsNotNone(res["changed_area_km2"])

    def test_directional_cdvqa_sar_change_and_cross_sensor_change_routes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_root = root / "checkpoints"
            (ckpt_root / "second-building-resnet18-seed42").mkdir(parents=True)
            (ckpt_root / "oscd-change-cnn-seed42").mkdir(parents=True)

            d_net = dir_model()
            torch.save({
                "state_dict": d_net.state_dict(),
                "threshold": 0.3,
                "architecture": "pixel_cnn",
                "class_names": {1: "building_gain", 2: "building_loss"},
            }, ckpt_root / "second-building-resnet18-seed42" / "model.pt")
            o_net = oscd_model()
            torch.save({"state_dict": o_net.state_dict(), "threshold": 0.5, "version": MODEL_VERSION},
                       ckpt_root / "oscd-change-cnn-seed42" / "model.pt")

            opt1, opt2 = root / "opt1.tif", root / "opt2.tif"
            sar1, sar2 = root / "sar1.tif", root / "sar2.tif"
            arr1 = np.full((3, 32, 32), 60, dtype=np.uint8)
            arr2 = arr1.copy()
            arr2[:, 8:24, 8:24] = 200
            _write_rgb_tif(opt1, arr1)
            _write_rgb_tif(opt2, arr2)

            with rasterio.open(
                sar1, "w", driver="GTiff", width=32, height=32, count=1, dtype="float32",
                crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(np.full((1, 32, 32), 0.1, dtype=np.float32))
            with rasterio.open(
                sar2, "w", driver="GTiff", width=32, height=32, count=1, dtype="float32",
                crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                s2 = np.full((1, 32, 32), 0.1, dtype=np.float32)
                s2[0, 8:24, 8:24] = 0.01  # -10 dB drop
                dst.write(s2)

            dt1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
            dt2 = datetime(2025, 1, 1, tzinfo=timezone.utc)

            # General CDVQA handles semantic questions & rejects forecasts
            cdvqa_res = answer_general_cdvqa(
                RasterInput(opt1, "optical", dt1), RasterInput(opt2, "optical", dt2),
                "What changed in land cover?",
                directional_checkpoint=ckpt_root / "second-building-resnet18-seed42" / "model.pt",
            )
            self.assertEqual(cdvqa_res["task"], "cdvqa")
            self.assertIn("land-cover shifts", cdvqa_res["answer"].lower())
            with self.assertRaises(ValueError):
                answer_general_cdvqa(RasterInput(opt1, "optical", dt1), RasterInput(opt2, "optical", dt2), "Will it flood tomorrow?")

            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = root / "uploads"
            with Session(engine) as db, \
                 patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                 patch.object(bitemporal, "UPLOAD_DIRECTORY", store), \
                 patch.object(bitemporal, "CHECKPOINTS", ckpt_root), \
                 patch.object(optical_sar, "UPLOAD_DIRECTORY", store):
                opt_val = validate_rasters("bi_temporal", RasterInput(opt1, "optical", dt1), RasterInput(opt2, "optical", dt2))
                opt_mid = prepare_native_upload(
                    db, opt_val,
                    [(RasterInput(opt1, "optical", dt1), opt1.name), (RasterInput(opt2, "optical", dt2), opt2.name)],
                    "Did building cover increase?",
                )
                dir_out = run_bitemporal(opt_mid, BitemporalRequest(answer_question=True, mode="directional"), db)
                self.assertEqual(dir_out["task"], "directional_building_change")

                cdvqa_out = run_bitemporal(opt_mid, BitemporalRequest(answer_question=True, mode="cdvqa"), db)
                self.assertEqual(cdvqa_out["task"], "cdvqa")

                sar_val = validate_rasters("bi_temporal", RasterInput(sar1, "sar", dt1), RasterInput(sar2, "sar", dt2))
                sar_mid = prepare_native_upload(
                    db, sar_val,
                    [(RasterInput(sar1, "sar", dt1), sar1.name), (RasterInput(sar2, "sar", dt2), sar2.name)],
                    "Where did SAR backscatter change?",
                )
                sar_out = run_bitemporal(sar_mid, BitemporalRequest(mode="sar_change"), db)
                self.assertEqual(sar_out["task"], "sar_change")
                self.assertGreater(sar_out["decrease_pixel_count"], 0)

                cs_val = validate_rasters("optical_sar", RasterInput(opt1, "optical"), RasterInput(sar2, "sar"))
                cs_mid = prepare_native_upload(
                    db, cs_val,
                    [(RasterInput(opt1, "optical"), opt1.name), (RasterInput(sar2, "sar"), sar2.name)],
                    "Compare optical and SAR structure",
                )
                cs_out = run_fusion(cs_mid, OpticalSarRequest(mode="cross_sensor_change"), db)
                self.assertEqual(cs_out["task"], "cross_sensor_change")
            engine.dispose()
