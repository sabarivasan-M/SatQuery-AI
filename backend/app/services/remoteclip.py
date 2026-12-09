"""Rank candidate text for an explicitly identified optical RGB scene."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

CHECKPOINT_REVISION = "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
CHECKPOINT_SHA256 = "60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4"
ARCHITECTURE = "ViT-B-32"


@lru_cache(maxsize=2)
def load_remoteclip(checkpoint: Path, device: str):
    if not checkpoint.is_file():
        raise ValueError("The official RemoteCLIP checkpoint is missing.")
    with checkpoint.open("rb") as source:
        digest = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("The checkpoint does not match the pinned RemoteCLIP weights.")

    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(ARCHITECTURE, device="cpu")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    del weights
    model = model.eval().to(device)
    return model, preprocess, open_clip.get_tokenizer(ARCHITECTURE)


def rank_text(
    image_path: Path, checkpoint: Path, candidates: list[str], device: str = "cpu",
    adapter_path: Path | None = None,
) -> dict:
    if not 2 <= len(candidates) <= 32 or any(not text.strip() for text in candidates):
        raise ValueError("Provide between two and 32 nonempty candidate descriptions.")
    if len({text.strip().casefold() for text in candidates}) != len(candidates):
        raise ValueError("Candidate descriptions must be distinct.")

    model, preprocess, tokenizer = load_remoteclip(checkpoint.resolve(), device)
    import torch

    with Image.open(image_path) as image:
        if image.mode not in {"RGB", "RGBA"}:
            raise ValueError("Use an optical RGB image or RGBA browser preview.")
        if image.mode == "RGBA":
            display = Image.new("RGB", image.size)
            display.paste(image, mask=image.getchannel("A"))
        else:
            display = image
        pixels = preprocess(display).unsqueeze(0).to(device)
    tokens = tokenizer(candidates).to(device)
    with torch.inference_mode():
        image_features = model.encode_image(pixels, normalize=True)
        text_features = model.encode_text(tokens, normalize=True)
        if adapter_path is not None:
            from torch.nn import functional as F

            saved = torch.load(adapter_path, map_location=device, weights_only=True)
            if saved.get("backbone_sha256") != CHECKPOINT_SHA256:
                raise ValueError("Adapter was trained for a different backbone checkpoint.")
            if tuple(candidates) != tuple(saved["prompts"]):
                raise ValueError("The adapter requires the same candidate vocabulary and order used in training.")
            down = saved["state_dict"]["0.weight"]
            up = saved["state_dict"]["1.weight"]
            image_features = F.normalize(image_features + F.linear(F.linear(image_features, down), up), dim=-1)
        scores = (image_features @ text_features.T).squeeze(0).cpu().tolist()

    return {
        "model": f"RemoteCLIP {ARCHITECTURE}",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "input_modality": "optical_rgb",
        "device": device,
        "score_type": "cosine_similarity",
        "adapter": adapter_path.name if adapter_path is not None else None,
        "ranking": [
            {"text": text, "score": score}
            for text, score in sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--modality", required=True, choices=["optical_rgb"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    try:
        result = rank_text(args.image, args.checkpoint, args.candidate, args.device, args.adapter)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"RemoteCLIP inference failed: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
