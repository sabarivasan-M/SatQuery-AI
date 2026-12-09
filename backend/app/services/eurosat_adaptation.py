"""Fit a low-rank RGB RemoteCLIP adapter on published EuroSAT splits."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from app.services.remoteclip import CHECKPOINT_SHA256, load_remoteclip

DATASET_REVISION = "da02b77448e750b3b034e0b5da008167b9706571"
OPENAI_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
SPLITS = ("train", "validation", "test")
SPLIT_HASHES = {
    "train": "ae8a233b3d5ffd2c8197ebe1f6841b3ff10e44c25300af9c34bb6c3bf20b40cb",
    "validation": "bb898a617ffd0b7319f5f7769854d6aaa959488a186cc0a90656ac6a160512a7",
    "test": "6e4eb099d29a06026da2272c209afc5d82af287880199dbc4a78fece7c5939d3",
}
PROMPTS = (
    "a satellite image of annual crop fields", "a satellite image of forest",
    "a satellite image of herbaceous vegetation", "a satellite image of a highway",
    "a satellite image of an industrial area", "a satellite image of pasture",
    "a satellite image of permanent crop fields", "a satellite image of a residential area",
    "a satellite image of a river", "a satellite image of a lake or sea",
)


def checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_examples(root: Path, per_class: int | None, seed: int) -> dict:
    import pyarrow.parquet as pq
    from random import Random

    selected = {}
    seen = {}
    for split in SPLITS:
        path = root / f"{split}.parquet"
        if checksum(path) != SPLIT_HASHES[split]:
            raise ValueError(f"The {split} file does not match the pinned EuroSAT split.")
        table = pq.read_table(path, columns=["image", "label"])
        labels = table["label"].to_pylist()
        if set(labels) != set(range(len(PROMPTS))):
            raise ValueError(f"Unexpected label vocabulary in {split}.")
        groups = [[] for _ in PROMPTS]
        for index, label in enumerate(labels):
            groups[label].append(index)
        rng = Random(seed)
        examples = []
        for label, group in enumerate(groups):
            chosen = group if per_class is None else sorted(rng.sample(group, per_class))
            for index in chosen:
                data = table["image"][index].as_py()["bytes"]
                digest = sha256(data).hexdigest()
                if digest in seen and seen[digest] != split:
                    raise ValueError("Identical image bytes appear across selected splits.")
                seen[digest] = split
                examples.append((data, label, index, digest))
        selected[split] = examples
    return selected


def encode_images(model, preprocess, rows, device: str):
    import torch

    encoded = []
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            batch = []
            for raw, *_ in rows[start:start + 8]:
                with Image.open(BytesIO(raw)) as image:
                    batch.append(preprocess(image.convert("RGB")))
            encoded.append(model.encode_image(torch.stack(batch).to(device), normalize=True))
    return torch.cat(encoded)


def compare_openai(checkpoint: Path, rows, device: str) -> float:
    import open_clip
    from open_clip.openai import load_openai_model
    from open_clip.transform import image_transform
    import torch

    if checksum(checkpoint) != OPENAI_SHA256:
        raise ValueError("The comparison checkpoint does not match official OpenAI CLIP ViT-B/32.")
    model = load_openai_model(str(checkpoint), precision="fp32", device=device).eval()
    preprocess = image_transform(model.visual.image_size, is_train=False)
    with torch.no_grad():
        text = model.encode_text(open_clip.get_tokenizer("ViT-B-32")(list(PROMPTS)).to(device), normalize=True)
        features = encode_images(model, preprocess, rows, device)
        targets = torch.tensor([row[1] for row in rows], device=device)
        return ((features @ text.T).argmax(dim=1) == targets).float().mean().item()


def train(
    root: Path, checkpoint: Path, output: Path, per_class: int | None, epochs: int, seed: int,
    device: str, openai_checkpoint: Path | None = None, batch_size: int = 256,
) -> dict:
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    examples = load_examples(root, per_class, seed)
    model, preprocess, tokenizer = load_remoteclip(checkpoint, device)
    features = {}
    with torch.no_grad():
        text = model.encode_text(tokenizer(list(PROMPTS)).to(device), normalize=True)
        for split, rows in examples.items():
            features[split] = (
                encode_images(model, preprocess, rows, device),
                torch.tensor([row[1] for row in rows], device=device),
            )
    del model

    rank = 8
    dimensions = text.shape[-1]
    adapter = nn.Sequential(nn.Linear(dimensions, rank, bias=False), nn.Linear(rank, dimensions, bias=False)).to(device)
    nn.init.zeros_(adapter[-1].weight)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)

    def logits(images, adapted):
        emb = F.normalize(images + adapter(images), dim=-1) if adapted else images
        return 20 * emb @ text.T

    def accuracy(split, adapted):
        x, y = features[split]
        with torch.no_grad():
            return (logits(x, adapted).argmax(dim=1) == y).float().mean().item()

    best_validation = -1.0
    training_log = []
    x, y = features["train"]
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(x), device=device)
        epoch_loss = 0.0
        batches = 0
        for batch in perm.split(batch_size):
            optimizer.zero_grad()
            loss = F.cross_entropy(logits(x[batch], True), y[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batches += 1
        validation = accuracy("validation", True)
        training_log.append({"epoch": epoch, "training_loss": epoch_loss / max(batches, 1), "validation_accuracy": validation})
        if validation > best_validation:
            best_validation = validation
            best = {name: tensor.detach().cpu().clone() for name, tensor in adapter.state_dict().items()}
            best_epoch = epoch
    adapter.load_state_dict(best)

    result = {
        "task": "closed_set_optical_rgb_scene_classification",
        "dataset": "mteb/eurosat-rgb",
        "dataset_revision": DATASET_REVISION,
        "backbone_checkpoint_sha256": CHECKPOINT_SHA256,
        "seed": seed,
        "rank": rank,
        "device": device,
        "samples_per_split": {key: len(rows) for key, rows in examples.items()},
        "remoteclip_test_top1_accuracy": accuracy("test", False),
        "adapted_test_top1_accuracy": accuracy("test", True),
        "best_epoch": best_epoch,
        "training_log": training_log,
    }
    if openai_checkpoint is not None:
        result["openai_clip_test_top1_accuracy"] = compare_openai(openai_checkpoint, examples["test"], device)
        result["openai_checkpoint_sha256"] = OPENAI_SHA256
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": best, "prompts": PROMPTS, "rank": rank,
                "backbone_sha256": CHECKPOINT_SHA256}, output / "adapter.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    splits = {
        split: [{"label": label, "row": index, "sha256": digest} for _, label, index, digest in rows]
        for split, rows in examples.items()
    }
    (output / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=6, help="Samples per class, or 0 for the full split.")
    parser.add_argument("--full-split", action="store_true", help="Train and evaluate on all split examples.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--openai-checkpoint", type=Path)
    args = parser.parse_args()
    per_class = None if (args.full_split or args.per_class == 0) else args.per_class
    if (per_class is not None and per_class < 1) or args.epochs < 1:
        parser.error("per-class (unless --full-split / 0) and epochs must be positive")
    result = train(
        args.dataset, args.checkpoint, args.output, per_class, args.epochs, args.seed, args.device,
        args.openai_checkpoint,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "training_log"}, indent=2))


if __name__ == "__main__":
    main()
