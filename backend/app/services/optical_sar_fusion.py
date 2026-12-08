"""Early-feature optical and radar fusion for STURM flood segmentation."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import reproject

from app.services.eurosat_adaptation import checksum
from app.services.sar_flood import MODEL_VERSION as SINGLE_VERSION, PRODUCTS, _model, read_sturm_tile

MODEL_NAME = "SatQuery STURM optical–SAR flood fusion"
MODEL_VERSION = "1"


def align_pair(optical: Path, radar: Path) -> tuple:
    optical_pixels, optical_valid, optical_grid = read_sturm_tile(optical, "multispectral")
    radar_pixels, radar_valid, radar_grid = read_sturm_tile(radar, "sar")
    if radar_grid != optical_grid:
        source = np.where(radar_valid[None], radar_pixels, np.nan)
        radar_pixels = np.full((2, *optical_valid.shape), np.nan, dtype=np.float32)
        reproject(
            source, radar_pixels, src_crs=radar_grid[0], src_transform=radar_grid[1],
            dst_crs=optical_grid[0], dst_transform=optical_grid[1],
            src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest,
        )
        radar_valid = np.isfinite(radar_pixels).all(axis=0)
    valid = optical_valid & radar_valid
    if np.count_nonzero(valid) < 0.85 * valid.size:
        raise ValueError("Optical–SAR fusion requires at least 85% shared valid coverage on the optical grid.")
    return np.where(valid[None], optical_pixels, 0), np.where(valid[None], radar_pixels, 0), valid, optical_grid


def model():
    import torch
    from torch import nn

    class FusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.optical = nn.Sequential(nn.Conv2d(9, 12, 3, padding=1), nn.ReLU())
            self.radar = nn.Sequential(nn.Conv2d(2, 12, 3, padding=1), nn.ReLU())
            self.fused = nn.Sequential(
                nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.ReLU(),
                nn.Conv2d(24, 16, 3, padding=4, dilation=4), nn.ReLU(),
                nn.Conv2d(16, 1, 1),
            )

        def forward(self, optical, radar):
            return self.fused(torch.cat((self.optical(optical), self.radar(radar)), dim=1))

    return FusionModel()


def load_single(checkpoint: Path, modality: str):
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("modality", "sar") != modality or state.get("version") != SINGLE_VERSION:
        raise ValueError("The single-sensor comparison checkpoint does not match the sensor.")
    network = _model(PRODUCTS[modality][0]).eval()
    network.load_state_dict(state["state_dict"], strict=True)
    return network, state["threshold"]


def sensor_comparison(optical: np.ndarray, radar: np.ndarray, valid: np.ndarray) -> dict:
    return {
        "both_predicted_flood": int((optical & radar & valid).sum()),
        "optical_only_predicted_flood": int((optical & ~radar & valid).sum()),
        "sar_only_predicted_flood": int((~optical & radar & valid).sum()),
        "neither_predicted_flood": int((~optical & ~radar & valid).sum()),
    }


def predict(optical: Path, radar: Path, checkpoint: Path, optical_checkpoint: Path, radar_checkpoint: Path) -> dict:
    import torch

    optical_pixels, radar_pixels, valid, _ = align_pair(optical, radar)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("version") != MODEL_VERSION or not 0 < state["threshold"] < 1:
        raise ValueError("The optical–SAR fusion checkpoint is incompatible.")
    network = model().eval()
    network.load_state_dict(state["state_dict"], strict=True)
    optical_network, optical_cutoff = load_single(optical_checkpoint, "multispectral")
    radar_network, radar_cutoff = load_single(radar_checkpoint, "sar")
    first = torch.from_numpy(optical_pixels)[None]
    second = torch.from_numpy(radar_pixels)[None]
    with torch.inference_mode():
        fused = (network(first, second).sigmoid()[0, 0].numpy() >= state["threshold"]) & valid
        optical_mask = optical_network(first).sigmoid()[0, 0].numpy() >= optical_cutoff
        radar_mask = radar_network(second).sigmoid()[0, 0].numpy() >= radar_cutoff
    comparison = sensor_comparison(optical_mask, radar_mask, valid)
    flood_pixels, total = int(fused.sum()), int(valid.sum())
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[fused] = [0, 200, 255, 150]
    output = BytesIO()
    Image.fromarray(rgba).save(output, format="PNG")
    return {
        "model": MODEL_NAME, "checkpoint_revision": MODEL_VERSION, "checkpoint_sha256": checksum(checkpoint),
        "answer": f"The fused model marked {flood_pixels:,} of {total:,} shared valid pixels "
                  f"({flood_pixels / total:.1%}) as possible flooding.",
        "flood_pixel_count": flood_pixels, "valid_pixel_count": total, "sensor_comparison": comparison,
        "coordinate_space": "optical_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"device": "cpu", "threshold": state["threshold"], "optical_bands": 9, "sar_bands": 2,
                       "optical_checkpoint_sha256": checksum(optical_checkpoint),
                       "sar_checkpoint_sha256": checksum(radar_checkpoint),
                       "optical_threshold": optical_cutoff, "sar_threshold": radar_cutoff},
        "confidence": None,
    }
