from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
import torch

from app.api.routes import optical_sar
from app.api.routes.optical_sar import OpticalSarRequest, run_fusion
from app.db.migrations import migrate_database
from app.services.cross_modal_analysis import run_cross_modal_analysis
from app.services.general_optical_sar import predict_general_optical_sar
from app.services.native_uploads import prepare_native_upload
from app.services.optical_sar_fusion import (
    answer_cross_modal_question,
    extract_conflict_hotspots,
    gated_residual_model,
)
from app.services.raster_pairs import RasterInput, validate_rasters


class Phase6CompletionTests(unittest.TestCase):
    def test_conflict_hotspots_and_cross_modal_vqa(self):
        opt = np.zeros((32, 32), dtype=bool)
        sar = np.zeros((32, 32), dtype=bool)
        valid = np.ones((32, 32), dtype=bool)
        opt[:16, :16] = True
        sar[16:32, 16:32] = True  # Disjoint -> 100% conflict
        fused = opt | sar

        hotspots = extract_conflict_hotspots(opt, sar, valid, block=16, top_n=2)
        self.assertEqual(len(hotspots), 2)
        self.assertEqual(hotspots[0]["conflict_pixels"], 256)

        ans = answer_cross_modal_question("Where do optical and SAR disagree?", fused, opt, sar, valid)
        self.assertIn("disagree on 512 pixels", ans)

    def test_gated_residual_model_forward_shape(self):
        net = gated_residual_model().eval()
        opt = torch.zeros((1, 9, 32, 32))
        sar = torch.zeros((1, 2, 32, 32))
        opt_l = torch.ones((1, 1, 32, 32)) * 2.0
        sar_l = torch.ones((1, 1, 32, 32)) * -2.0
        out = net(opt, sar, opt_l, sar_l)
        self.assertEqual(tuple(out.shape), (1, 1, 32, 32))

    def test_general_optical_sar_builtup_cartosat_risat_and_routes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            opt_tif = root / "cartosat.tif"
            sar_tif = root / "risat.tif"

            opt_arr = np.full((4, 32, 32), 50, dtype=np.uint16)
            opt_arr[:3, 8:24, 8:24] = 220  # Bright low-saturation built-up block
            opt_arr[3, :8, :8] = 400       # Vegetation outside
            with rasterio.open(
                opt_tif, "w", driver="GTiff", width=32, height=32, count=4, dtype="uint16",
                crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(opt_arr)
                for idx, name in enumerate(("Blue", "Green", "Red", "NIR"), start=1):
                    dst.set_band_description(idx, name)
                dst.update_tags(SENSOR="Cartosat-2S")

            sar_arr = np.full((1, 32, 32), 0.05, dtype=np.float32)
            sar_arr[0, 8:24, 8:24] = 0.8   # High double-bounce backscatter
            with rasterio.open(
                sar_tif, "w", driver="GTiff", width=32, height=32, count=1, dtype="float32",
                crs="EPSG:32643", transform=from_origin(500000, 1600000, 10, 10),
            ) as dst:
                dst.write(sar_arr)
                dst.set_band_description(1, "HH")
                dst.update_tags(SENSOR="RISAT-1")

            gen = predict_general_optical_sar(
                RasterInput(opt_tif, "multispectral"),
                RasterInput(sar_tif, "sar"),
                task="builtup_mapping",
            )
            self.assertEqual(gen["sensor_profile"], "cartosat_risat")
            self.assertGreater(gen["builtup_pixel_count"], 0)
            self.assertIsNotNone(gen["area_ha"])

            # Cross-modal analysis service supports native GeoTIFFs directly
            cm = run_cross_modal_analysis(opt_tif, sar_tif, 32, [77.0, 15.0, 77.1, 15.1], 10.0)
            self.assertIn(cm["consistency_level"], {"HIGH_AGREEMENT", "PARTIAL_AGREEMENT", "CONFLICT_DETECTED"})

            engine = create_engine("sqlite://")
            migrate_database(engine)
            store = root / "uploads"
            with Session(engine) as db, \
                 patch("app.services.native_uploads.UPLOAD_DIRECTORY", store), \
                 patch.object(optical_sar, "UPLOAD_DIRECTORY", store):
                val = validate_rasters("optical_sar", RasterInput(opt_tif, "multispectral"), RasterInput(sar_tif, "sar"))
                mid = prepare_native_upload(
                    db, val,
                    [(RasterInput(opt_tif, "multispectral"), opt_tif.name), (RasterInput(sar_tif, "sar"), sar_tif.name)],
                    "Do optical and SAR agree on flooding?",
                )
                builtup_res = run_fusion(mid, OpticalSarRequest(mode="builtup_fusion"), db)
                self.assertEqual(builtup_res["task"], "paired_builtup_mapping")

                gen_flood = run_fusion(mid, OpticalSarRequest(mode="general_flood_fusion"), db)
                self.assertEqual(gen_flood["task"], "general_flood_fusion")

                vqa_res = run_fusion(mid, OpticalSarRequest(mode="cross_modal_vqa"), db)
                self.assertEqual(vqa_res["task"], "cross_modal_vqa")
            engine.dispose()
