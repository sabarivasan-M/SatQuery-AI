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
