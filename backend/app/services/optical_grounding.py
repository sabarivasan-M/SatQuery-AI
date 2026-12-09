"""Retrieve the optical image window most similar to a referring expression."""
from functools import lru_cache
from pathlib import Path

from PIL import Image

from app.services.remoteclip import ARCHITECTURE, CHECKPOINT_REVISION, CHECKPOINT_SHA256, load_remoteclip


@lru_cache(maxsize=2)
def _load(checkpoint: Path, device: str = "cpu"):
    return load_remoteclip(checkpoint, device)


def retrieve_region(
    image_path: Path, checkpoint: Path, query: str, native_size: tuple[int, int], device: str = "cpu",
) -> dict:
    import torch

    if not query.strip():
        raise ValueError("Enter a referring expression.")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    if min(width, height) < 8:
        raise ValueError("Image is too small for window retrieval.")

    # Half-width and half-height tiles with a quarter-image stride.
    windows = [
        (width * x // 4, height * y // 4, width * (x + 2) // 4, height * (y + 2) // 4)
        for y in range(3) for x in range(3)
    ]
    model, preprocess, tokenize = _load(checkpoint.resolve(), device)
    pixels = torch.stack([preprocess(image.crop(window)) for window in windows]).to(device)
    with torch.inference_mode():
        imagery = model.encode_image(pixels, normalize=True)
        text = model.encode_text(tokenize([query.strip()]).to(device), normalize=True)
        scores = (imagery @ text.T).flatten()
    best = int(scores.argmax().item())
    left, top, right, bottom = windows[best]
    native_width, native_height = native_size
    fractional = [left / width, top / height, right / width, bottom / height]
    scale = [native_width, native_height, native_width, native_height]
    return {
        "model": f"RemoteCLIP {ARCHITECTURE}",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "answer": "The highlighted window has the highest image–text similarity among the nine scanned windows.",
        "parameters": {"device": device, "window_count": len(windows), "score_type": "cosine_similarity"},
        "region": {
            "coordinate_space": "source_pixel",
            "pixel_box": [round(value * size) for value, size in zip(fractional, scale)],
            "fractional_box": fractional,
            "score": float(scores[best].item()),
        },
        "confidence": None,
    }
