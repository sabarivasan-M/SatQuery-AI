from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from app.services.raster_ingestion import inspect_geotiff, write_preview


class GeotiffInspectionTests(unittest.TestCase):
    def test_preview_preserves_aspect_ratio_and_source(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "native.tif"
            preview = Path(temporary) / "preview.png"
            with rasterio.open(
                path, "w", driver="GTiff", width=2048, height=1024, count=1,
                dtype="uint16", crs="EPSG:32643",
                transform=from_origin(500000, 1600000, 20, 30), nodata=0,
            ) as dataset:
                data = np.full((1, 1024, 2048), 300, dtype=np.uint16)
                data[:, :, :1024] = 0
                dataset.write(data)
            original_bytes = path.read_bytes()
            write_preview(path, preview)
            self.assertEqual(path.read_bytes(), original_bytes)
            with Image.open(preview) as display:
                self.assertEqual(display.size, (1024, 512))
                self.assertEqual(display.mode, "RGBA")
                self.assertEqual(display.getchannel("A").getextrema(), (0, 255))
            with self.assertRaises(FileExistsError):
                write_preview(path, preview)

    def test_preserves_native_metadata_in_inspection(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "observation.tif"
            with rasterio.open(
                path, "w", driver="GTiff", width=19, height=9, count=2,
                dtype="uint16", crs="EPSG:32643",
                transform=from_origin(500000, 1600000, 20, 30), nodata=0,
            ) as dataset:
                dataset.write(np.ones((2, 9, 19), dtype=np.uint16))
                dataset.set_band_description(2, "VH")
            metadata = inspect_geotiff(path)
        self.assertEqual(metadata["crs"], "EPSG:32643")
        self.assertEqual((metadata["width"], metadata["height"]), (19, 9))
        self.assertEqual(metadata["pixel_size_in_crs_units"], (20, 30))
        self.assertEqual(metadata["bands"][1], {
            "index": 2, "dtype": "uint16", "description": "VH", "nodata": 0,
        })
        self.assertEqual(metadata["wgs84_corners"][0], metadata["wgs84_corners"][-1])

    def test_rejects_missing_georeferencing(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "unreferenced.tiff"
            with rasterio.open(
                path, "w", driver="GTiff", width=2, height=2, count=1,
                dtype="uint8", transform=from_origin(10, 20, 1, 1),
            ) as dataset:
                dataset.write(np.ones((1, 2, 2), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "Expected a CRS"):
                inspect_geotiff(path)

    def test_rejects_renamed_non_tiff(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.tif"
            path.write_bytes(b"This is not a TIFF.")
            with self.assertRaises(rasterio.errors.RasterioError):
                inspect_geotiff(path)
