from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from app.services.raster_pairs import RasterInput, read_aligned_window, validate_rasters


def make_raster(path, *, west=500000, size=10, pixels=20):
    with rasterio.open(
        path, "w", driver="GTiff", width=pixels, height=pixels, count=1,
        dtype="uint16", crs="EPSG:32643", transform=from_origin(west, 1600000, size, size),
    ) as raster:
        raster.write(np.ones((1, pixels, pixels), dtype=np.uint16))


class RasterPairTests(unittest.TestCase):
    def test_differing_pixel_sizes_report_shared_coverage(self):
        with TemporaryDirectory() as directory:
            optical = Path(directory) / "optical.tif"
            radar = Path(directory) / "radar.tif"
            make_raster(optical)
            make_raster(radar, size=20, pixels=10)
            original = radar.read_bytes()
            result = validate_rasters("optical_sar", RasterInput(optical, "optical"), RasterInput(radar, "sar"))
            self.assertFalse(result["alignment"]["same_native_grid"])
            self.assertAlmostEqual(result["alignment"]["primary_coverage"], 1.0)
            self.assertAlmostEqual(result["alignment"]["secondary_coverage"], 1.0)
            self.assertIsNone(result["assets"][1]["acquired_at"])
            first, second = read_aligned_window(
                "optical_sar", RasterInput(optical, "optical"), RasterInput(radar, "sar"),
                Window(2, 3, 7, 8),
            )
            self.assertEqual(second.shape, (1, 8, 7))
            self.assertEqual(second.dtype, np.dtype("uint16"))
            self.assertFalse(np.ma.getmaskarray(second).any())
            np.testing.assert_array_equal(first, second)
            self.assertEqual(radar.read_bytes(), original)

    def test_disjoint_pairs_are_rejected(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("optical.tif", "sar.tif"))
            make_raster(first)
            make_raster(second, west=530000)
            with self.assertRaisesRegex(ValueError, "insufficient shared valid coverage"):
                validate_rasters("optical_sar", RasterInput(first, "optical"), RasterInput(second, "sar"))

    def test_modalities_and_temporal_order_are_checked(self):
        earlier = datetime(2024, 5, 1, tzinfo=timezone.utc)
        later = datetime(2024, 6, 1, tzinfo=timezone.utc)
        first = RasterInput(Path("first.tif"), "optical", later)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_rasters("bi_temporal", first, RasterInput(Path("second.tif"), "optical", earlier))
        with self.assertRaisesRegex(ValueError, "SAR second"):
            validate_rasters("optical_sar", first, RasterInput(Path("second.tif"), "optical"))
