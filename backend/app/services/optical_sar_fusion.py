"""Early-feature optical and radar fusion for STURM flood segmentation."""
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import reproject

from app.services.eurosat_adaptation import checksum
from app.services.sar_flood import MODEL_VERSION as SINGLE_VERSION, PRODUCTS, _model, read_sturm_tile

MODEL_NAME = "SatQuery STURM optical–SAR flood fusion"
MODEL_VERSION = "1"
GATED_MODEL_VERSION = "2"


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


def gated_residual_model():
    """Confidence-gated residual fusion that combines unimodal logits with early cross-sensor features."""
    import torch
    from torch import nn

    class GatedFusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.optical = nn.Sequential(nn.Conv2d(9, 12, 3, padding=1), nn.ReLU())
            self.radar = nn.Sequential(nn.Conv2d(2, 12, 3, padding=1), nn.ReLU())
            self.gate = nn.Sequential(
                nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 1, 1), nn.Sigmoid(),
            )
            self.residual = nn.Sequential(
                nn.Conv2d(24, 16, 3, padding=2, dilation=2), nn.ReLU(),
                nn.Conv2d(16, 1, 1),
            )
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

        def forward(self, optical, radar, opt_logits, sar_logits):
            feats = torch.cat((self.optical(optical), self.radar(radar)), dim=1)
            alpha = self.gate(feats)
            blended = alpha * opt_logits + (1.0 - alpha) * sar_logits
            return blended + 0.25 * self.residual(feats)

    return GatedFusionModel()


def extract_conflict_hotspots(optical: np.ndarray, radar: np.ndarray, valid: np.ndarray, block: int = 16, top_n: int = 3) -> list[dict]:
    """Identify top pixel-grid clusters where optical and SAR predictions disagree."""
    conflict = (optical ^ radar) & valid
    if not conflict.any():
        return []
    h, w = conflict.shape
    hotspots = []
    for y0 in range(0, h, block):
        for x0 in range(0, w, block):
            y1, x1 = min(h, y0 + block), min(w, x0 + block)
            tile = conflict[y0:y1, x0:x1]
            count = int(tile.sum())
            if count > 0:
                opt_only = int((optical[y0:y1, x0:x1] & ~radar[y0:y1, x0:x1] & valid[y0:y1, x0:x1]).sum())
                sar_only = int((~optical[y0:y1, x0:x1] & radar[y0:y1, x0:x1] & valid[y0:y1, x0:x1]).sum())
                hotspots.append({
                    "pixel_box": [x0, y0, x1, y1],
                    "conflict_pixels": count,
                    "optical_only_pixels": opt_only,
                    "sar_only_pixels": sar_only,
                })
    hotspots.sort(key=lambda item: item["conflict_pixels"], reverse=True)
    return hotspots[:top_n]


def _sector_names(mask: np.ndarray, valid: np.ndarray) -> list[str]:
    if not (mask & valid).any():
        return []
    y_n, x_n = ("upper", "middle", "lower"), ("left", "center", "right")
    counts = [
        (int(t.sum()), f"{y_n[y]} {x_n[x]}")
        for y, r in enumerate(np.array_split(mask & valid, 3, axis=0))
        for x, t in enumerate(np.array_split(r, 3, axis=1))
    ]
    peak = max(c for c, _ in counts)
    return [name for c, name in counts if c == peak and c > 0]


def answer_cross_modal_question(
    question: str, fused: np.ndarray, optical: np.ndarray, radar: np.ndarray, valid: np.ndarray,
) -> str:
    """Answer cross-modal VQA questions from fused and unimodal optical/SAR prediction masks."""
    q = (question or "").casefold().strip()
    comp = sensor_comparison(optical, radar, valid)
    total = int(valid.sum())
    fused_px = int((fused & valid).sum())
    conflict_px = comp["optical_only_predicted_flood"] + comp["sar_only_predicted_flood"]
    wants_loc = bool(re.search(r"\b(where|location|sector)\b", q))

    if any(tok in q for tok in ("disagree", "conflict", "agree", "consistent", "differ", "only sar", "only optical")):
        ratio = conflict_px / max(total, 1)
        ans = (
            f"Optical and SAR agree on {comp['both_predicted_flood']:,} flooded and "
            f"{comp['neither_predicted_flood']:,} non-flooded pixels, and disagree on {conflict_px:,} pixels "
            f"({ratio:.1%} of valid pixels: {comp['optical_only_predicted_flood']:,} optical-only, "
            f"{comp['sar_only_predicted_flood']:,} SAR-only)."
        )
        if wants_loc:
            sectors = _sector_names(optical ^ radar, valid)
            if sectors:
                ans += f" Peak disagreement in: {', '.join(sectors)}."
        return ans

    ans = f"Fused optical–SAR prediction flagged {fused_px:,} of {total:,} valid pixels ({fused_px / max(total, 1):.1%})."
    if wants_loc:
        sectors = _sector_names(fused, valid)
        if sectors:
            ans += f" Highest concentration in: {', '.join(sectors)}."
    return ans


@lru_cache(maxsize=4)
def load_single(checkpoint: Path, modality: str):
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("modality", "sar") != modality or state.get("version") != SINGLE_VERSION:
        raise ValueError("The single-sensor comparison checkpoint does not match the sensor.")
    network = _model(PRODUCTS[modality][0]).eval()
    network.load_state_dict(state["state_dict"], strict=True)
    return network, state["threshold"]


@lru_cache(maxsize=2)
def _load_fusion_model(checkpoint: Path):
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    version = state.get("version")
    if version not in {MODEL_VERSION, GATED_MODEL_VERSION} or not 0 < state["threshold"] < 1:
        raise ValueError("The optical–SAR fusion checkpoint is incompatible.")
    network = (gated_residual_model() if version == GATED_MODEL_VERSION else model()).eval()
    network.load_state_dict(state["state_dict"], strict=True)
    return network, version, state["threshold"]


def sensor_comparison(optical: np.ndarray, radar: np.ndarray, valid: np.ndarray) -> dict:
    return {
        "both_predicted_flood": int((optical & radar & valid).sum()),
        "optical_only_predicted_flood": int((optical & ~radar & valid).sum()),
        "sar_only_predicted_flood": int((~optical & radar & valid).sum()),
        "neither_predicted_flood": int((~optical & ~radar & valid).sum()),
    }


def predict(
    optical: Path, radar: Path, checkpoint: Path, optical_checkpoint: Path, radar_checkpoint: Path,
    question: str | None = None,
) -> dict:
    import torch

    optical_pixels, radar_pixels, valid, _ = align_pair(optical, radar)
    network, version, threshold = _load_fusion_model(checkpoint.resolve())
    optical_network, optical_cutoff = load_single(optical_checkpoint.resolve(), "multispectral")
    radar_network, radar_cutoff = load_single(radar_checkpoint.resolve(), "sar")
    first = torch.from_numpy(optical_pixels)[None]
    second = torch.from_numpy(radar_pixels)[None]
    with torch.inference_mode():
        opt_logits = optical_network(first)
        sar_logits = radar_network(second)
        fused_logits = (
            network(first, second, opt_logits, sar_logits)
            if version == GATED_MODEL_VERSION
            else network(first, second)
        )
        fused = (fused_logits.sigmoid()[0, 0].numpy() >= threshold) & valid
        optical_mask = opt_logits.sigmoid()[0, 0].numpy() >= optical_cutoff
        radar_mask = sar_logits.sigmoid()[0, 0].numpy() >= radar_cutoff
    comparison = sensor_comparison(optical_mask, radar_mask, valid)
    hotspots = extract_conflict_hotspots(optical_mask, radar_mask, valid)
    flood_pixels, total = int(fused.sum()), int(valid.sum())
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[fused] = [0, 200, 255, 150]
    output = BytesIO()
    Image.fromarray(rgba).save(output, format="PNG")
    answer = (
        answer_cross_modal_question(question, fused, optical_mask, radar_mask, valid)
        if question is not None
        else f"The fused model marked {flood_pixels:,} of {total:,} shared valid pixels ({flood_pixels / total:.1%}) as possible flooding."
    )
    return {
        "model": MODEL_NAME, "checkpoint_revision": version, "checkpoint_sha256": checksum(checkpoint),
        "answer": answer,
        "flood_pixel_count": flood_pixels, "valid_pixel_count": total, "sensor_comparison": comparison,
        "conflict_hotspots": hotspots,
        "coordinate_space": "optical_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"device": "cpu", "threshold": threshold, "optical_bands": 9, "sar_bands": 2,
                       "architecture": "gated_residual" if version == GATED_MODEL_VERSION else "early_concat",
                       "optical_checkpoint_sha256": checksum(optical_checkpoint),
                       "sar_checkpoint_sha256": checksum(radar_checkpoint),
                       "optical_threshold": optical_cutoff, "sar_threshold": radar_cutoff},
        "confidence": None,
    }
