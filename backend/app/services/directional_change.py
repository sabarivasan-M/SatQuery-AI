"""Pixel-space directional building transition features and summaries."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.services.eurosat_adaptation import checksum
from app.services.optical_change import pair_features

BUILDING_LABEL = 5
GAIN = 1
LOSS = 2
IGNORED = 255
RESNET18_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def building_targets(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    if before.shape != after.shape or not np.isin(before, range(7)).all() or not np.isin(after, range(7)).all():
        raise ValueError("Expected matching SECOND semantic label grids with values 0–6.")
    result = np.zeros(before.shape, dtype=np.uint8)
    changed = (before != 0) & (after != 0)
    result[changed & (before != BUILDING_LABEL) & (after == BUILDING_LABEL)] = GAIN
    result[changed & (before == BUILDING_LABEL) & (after != BUILDING_LABEL)] = LOSS
    result[(before == 0) != (after == 0)] = IGNORED
    return result


def ordered_features(before: np.ndarray, after: np.ndarray, valid: np.ndarray) -> np.ndarray:
    result = pair_features(before, after, valid)
    result[:3, valid] *= np.sign(after[:, valid].astype(np.float32) - before[:, valid])
    return result


def summarize_directions(prediction: np.ndarray, valid: np.ndarray) -> dict:
    if prediction.shape != valid.shape or not valid.any() or not np.isin(prediction[valid], (0, GAIN, LOSS)).all():
        raise ValueError("Expected valid predictions on a nonempty shared pixel grid.")
    gained = int(np.count_nonzero((prediction == GAIN) & valid))
    lost = int(np.count_nonzero((prediction == LOSS) & valid))
    return {
        "gain_pixels": gained, "loss_pixels": lost, "net_building_pixels": gained - lost,
        "valid_pixels": int(valid.sum()),
    }


def model():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 24, 3, padding=2, dilation=2), nn.ReLU(),
        nn.Conv2d(24, 16, 3, padding=4, dilation=4), nn.ReLU(),
        nn.Conv2d(16, 3, 1),
    )


def pretrained_model(weights: Path | None = None):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models import resnet18

    class DirectionalResNet(nn.Module):
        def __init__(self):
            super().__init__()
            encoder = resnet18(weights=None)
            if weights is not None:
                if checksum(weights) != RESNET18_SHA256:
                    raise ValueError("ResNet-18 checkpoint differs from the pinned ImageNet release.")
                encoder.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
            self.encoder = nn.Sequential(
                encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool, encoder.layer1, encoder.layer2,
            ).requires_grad_(False).eval()
            self.decoder = nn.Sequential(
                nn.Conv2d(256, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(), nn.Conv2d(32, 3, 1),
            )
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def encode(self, pixels):
            delta, average = pixels[:, :3], pixels[:, 3:]
            before, after = average - delta * 0.5, average + delta * 0.5
            self.encoder.eval()
            with torch.no_grad():
                first = self.encoder((before - self.mean) / self.std)
                second = self.encoder((after - self.mean) / self.std)
            return torch.cat((second - first, (first + second) * 0.5), dim=1)

        def decode(self, features, size):
            return F.interpolate(self.decoder(features), size=size, mode="bilinear", align_corners=False)

        def forward(self, pixels):
            return self.decode(self.encode(pixels), pixels.shape[-2:])

    return DirectionalResNet()


@lru_cache(maxsize=1)
def _load(checkpoint: Path):
    import torch

    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("class_names") != {GAIN: "building_gain", LOSS: "building_loss"} or not 0 < saved["threshold"] < 1:
        raise ValueError("The directional change checkpoint is incompatible.")
    architecture = saved.get("architecture", "pixel_cnn")
    if architecture not in {"pixel_cnn", "imagenet_resnet18"}:
        raise ValueError("Unknown directional checkpoint architecture.")
    network = (pretrained_model() if architecture == "imagenet_resnet18" else model()).eval()
    network.load_state_dict(saved["state_dict"], strict=True)
    return network, saved["threshold"]


def predict_building_transition(before: np.ndarray, after: np.ndarray, checkpoint: Path) -> tuple:
    import torch

    if before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError("The before and after RGB images must have the same extent.")
    valid = np.any(before != 0, axis=2) & np.any(after != 0, axis=2)
    features = ordered_features(before.transpose(2, 0, 1), after.transpose(2, 0, 1), valid)
    network, threshold = _load(checkpoint.resolve())
    with torch.inference_mode():
        probabilities = network(torch.from_numpy(features)[None]).softmax(1)[0].numpy()
    prediction = probabilities.argmax(axis=0)
    prediction[(probabilities.max(axis=0) < threshold) | ~valid] = 0
    return prediction, valid


def predict_native_pair(before, after, checkpoint: Path, question: str | None = None) -> dict:
    """Run directional building gain/loss segmentation on a native bi-temporal optical GeoTIFF pair."""
    from base64 import b64encode
    from io import BytesIO
    from PIL import Image
    from rasterio.windows import Window
    from app.services.optical_change import _pixel_area_m2, rgb_indices
    from app.services.raster_pairs import read_aligned_window, validate_rasters

    validation = validate_rasters("bi_temporal", before, after)
    primary = validation["assets"][0]
    if before.modality not in {"optical", "multispectral"}:
        raise ValueError("Directional building change requires optical RGB inputs.")
    width, height = primary["width"], primary["height"]
    before_idx = rgb_indices(before.path)
    after_idx = rgb_indices(after.path)

    prediction = np.zeros((height, width), dtype=np.uint8)
    valid = np.zeros((height, width), dtype=bool)
    tile_size = 1024
    for row_off in range(0, height, tile_size):
        tile_h = min(tile_size, height - row_off)
        for col_off in range(0, width, tile_size):
            tile_w = min(tile_size, width - col_off)
            first_all, second_all = read_aligned_window(
                "bi_temporal", before, after, Window(col_off, row_off, tile_w, tile_h),
            )
            first = np.transpose(first_all[before_idx].data, (1, 2, 0))
            second = np.transpose(second_all[after_idx].data, (1, 2, 0))
            tile_valid = (
                ~np.ma.getmaskarray(first_all[before_idx]).any(axis=0)
                & ~np.ma.getmaskarray(second_all[after_idx]).any(axis=0)
                & np.isfinite(first).all(axis=2) & np.isfinite(second).all(axis=2)
            )
            if not tile_valid.any():
                continue
            tile_pred, _ = predict_building_transition(first, second, checkpoint)
            tile_pred[~tile_valid] = 0
            prediction[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_pred
            valid[row_off : row_off + tile_h, col_off : col_off + tile_w] = tile_valid

    summary = summarize_directions(prediction, valid)
    px_area_m2 = _pixel_area_m2(before.path)
    gain_ha = round(summary["gain_pixels"] * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None
    loss_ha = round(summary["loss_pixels"] * px_area_m2 / 10_000.0, 4) if px_area_m2 is not None else None

    visual = np.zeros((height, width, 4), dtype=np.uint8)
    visual[prediction == GAIN] = [0, 212, 130, 170]
    visual[prediction == LOSS] = [230, 68, 76, 170]
    preview_img = Image.fromarray(visual)
    if max(width, height) > 1024:
        scale = 1024 / max(width, height)
        preview_img = preview_img.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST)
    output = BytesIO()
    preview_img.save(output, format="PNG")

    answer = (
        f"Predicted {summary['gain_pixels']:,} building-gain pixels and {summary['loss_pixels']:,} building-loss pixels "
        f"(net {summary['net_building_pixels']:+,} pixels across {summary['valid_pixels']:,} shared valid pixels)."
    )
    if gain_ha is not None and loss_ha is not None:
        answer += f" Estimated area: +{gain_ha:.2f} ha gain, -{loss_ha:.2f} ha loss."

    return {
        "model": "SatQuery Directional Building Change",
        "checkpoint_revision": "1",
        "checkpoint_sha256": checksum(checkpoint),
        "answer": answer,
        "gain_pixels": summary["gain_pixels"],
        "loss_pixels": summary["loss_pixels"],
        "net_building_pixels": summary["net_building_pixels"],
        "valid_pixel_count": summary["valid_pixels"],
        "gain_area_ha": gain_ha,
        "loss_area_ha": loss_ha,
        "coordinate_space": "primary_raster_pixel",
        "mask_png_base64": b64encode(output.getvalue()).decode("ascii"),
        "parameters": {"device": "cpu", "alignment": validation["alignment"]},
        "confidence": None,
        "_prediction": prediction,
        "_valid": valid,
    }
