"""Train optical–SAR fusion and evaluate same-pixel unimodal ablations."""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from app.services.eurosat_adaptation import checksum
from app.services.optical_sar_fusion import (
    GATED_MODEL_VERSION,
    MODEL_NAME,
    MODEL_VERSION,
    align_pair,
    gated_residual_model,
    load_single,
    model,
)

SEED = 42
SPLITS = ("train", "validation", "test")


def load_examples(root: Path, manifest: Path) -> dict:
    import torch

    rows = json.loads(manifest.read_bytes())["rows"]
    events = {}
    splits = {split: [] for split in SPLITS}
    for row in rows:
        split, event = row["split"], row["ems_code"]
        if events.setdefault(event, split) != split:
            raise ValueError("A flood event appears in multiple splits.")
        optical, radar, valid, grid = align_pair(root / Path(row["multispectral"]).name, root / Path(row["sar"]).name)
        with rasterio.open(root / Path(row["mask"]).name, driver="GTiff") as source:
            with WarpedVRT(
                source, crs=grid[0], transform=grid[1], width=128, height=128,
                nodata=99, resampling=Resampling.nearest,
            ) as aligned:
                label = aligned.read(1, masked=True)
        valid &= ~np.ma.getmaskarray(label) & np.isin(label.data, (0, 1))
        splits[split].append((optical, radar, label.data == 1, valid))
    if not all(splits.values()):
        raise ValueError("Training, validation and test pairs are required.")
    return {split: tuple(torch.from_numpy(np.stack(group)) for group in zip(*items)) for split, items in splits.items()}


def score(probability, reference, valid, threshold):
    estimated = probability >= threshold
    tp = int((estimated & reference & valid).sum())
    fp = int((estimated & ~reference & valid).sum())
    fn = int((~estimated & reference & valid).sum())
    return {
        "flood_iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "flood_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "valid_pixels": int(valid.sum()),
    }


def evaluate_cloud_ablation(opt, sar, labels, valid, network, opt_model, sar_model, opt_threshold, sar_threshold, threshold, gated: bool):
    """Evaluate resilience when 40% of optical pixels are synthetically cloud-occluded while SAR stays intact."""
    import torch

    torch.manual_seed(SEED)
    cloud_mask = torch.zeros_like(valid)
    h, w = valid.shape[-2:]
    cloud_mask[:, : round(0.4 * h), :] = True
    cloudy_opt = opt.clone()
    cloudy_opt = torch.where(cloud_mask.unsqueeze(1).expand_as(cloudy_opt), torch.ones_like(cloudy_opt) * 0.9, cloudy_opt)
    with torch.inference_mode():
        c_opt_logits = opt_model(cloudy_opt)
        sar_logits = sar_model(sar)
        fused_logits = network(cloudy_opt, sar, c_opt_logits, sar_logits) if gated else network(cloudy_opt, sar)
        preds = {
            "optical_only": (c_opt_logits.squeeze(1).sigmoid(), opt_threshold),
            "sar_only": (sar_logits.squeeze(1).sigmoid(), sar_threshold),
            "fused": (fused_logits.squeeze(1).sigmoid(), threshold),
        }
    return {name: {**score(p, labels, valid, c), "threshold": c} for name, (p, c) in preds.items()}


def train(root: Path, output: Path, optical_checkpoint: Path, radar_checkpoint: Path, epochs: int, architecture: str = "early_concat"):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(SEED)
    manifest = root / "multispectral-manifest.json"
    splits = load_examples(root, manifest)
    gated = architecture == "gated_residual"
    version = GATED_MODEL_VERSION if gated else MODEL_VERSION
    opt_model, opt_threshold = load_single(optical_checkpoint, "multispectral")
    sar_model, sar_threshold = load_single(radar_checkpoint, "sar")
    network = gated_residual_model() if gated else model()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.003)
    first, second, reference, mask = splits["train"]
    positives = (reference & mask).sum()
    negatives = (~reference & mask).sum()
    if not (positives and negatives):
        raise ValueError("Training requires valid flood and non-flood pixels.")
    balance = (negatives / positives).clamp(1, 10)
    history = []
    best = -1.0
    for epoch in range(1, epochs + 1):
        losses = []
        for indices in torch.randperm(len(first)).split(4):
            batch_mask = mask[indices]
            if not batch_mask.any():
                continue
            optimizer.zero_grad()
            if gated:
                with torch.no_grad():
                    opt_l = opt_model(first[indices])
                    sar_l = sar_model(second[indices])
                logits = network(first[indices], second[indices], opt_l, sar_l).squeeze(1)
            else:
                logits = network(first[indices], second[indices]).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(
                logits[batch_mask], reference[indices][batch_mask].float(), pos_weight=balance,
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        with torch.inference_mode():
            opt, sar, labels, valid = splits["validation"]
            if gated:
                probabilities = network(opt, sar, opt_model(opt), sar_model(sar)).squeeze(1).sigmoid()
            else:
                probabilities = network(opt, sar).squeeze(1).sigmoid()
        cutoff, measured = max(((value, score(probabilities, labels, valid, value)) for value in (0.35, 0.5, 0.65)),
                               key=lambda choice: choice[1]["flood_iou"])
        history.append({"epoch": epoch, "mean_training_loss": sum(losses) / len(losses),
                        "threshold": cutoff, "validation": measured})
        if measured["flood_iou"] > best:
            best = measured["flood_iou"]
            best_epoch, threshold = epoch, cutoff
            weights = {name: value.detach().clone() for name, value in network.state_dict().items()}
    network.load_state_dict(weights)
    opt, sar, labels, valid = splits["test"]
    with torch.inference_mode():
        opt_l = opt_model(opt)
        sar_l = sar_model(sar)
        fused_l = network(opt, sar, opt_l, sar_l) if gated else network(opt, sar)
        predictions = {
            "optical_only": (opt_l.squeeze(1).sigmoid(), opt_threshold),
            "sar_only": (sar_l.squeeze(1).sigmoid(), sar_threshold),
            "fused": (fused_l.squeeze(1).sigmoid(), threshold),
        }
    comparison = {name: {**score(probability, labels, valid, cutoff), "threshold": cutoff}
                  for name, (probability, cutoff) in predictions.items()}
    cloud_ablation = evaluate_cloud_ablation(
        opt, sar, labels, valid, network, opt_model, sar_model, opt_threshold, sar_threshold, threshold, gated,
    )
    report = {
        "model": MODEL_NAME, "version": version, "architecture": architecture, "seed": SEED,
        "manifest_sha256": checksum(manifest), "best_epoch": best_epoch,
        "pair_counts": {key: len(value[0]) for key, value in splits.items()},
        "optical_checkpoint_sha256": checksum(optical_checkpoint),
        "sar_checkpoint_sha256": checksum(radar_checkpoint),
        "test": comparison, "cloud_ablation": cloud_ablation, "training": history,
    }
    output.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": weights, "version": version, "threshold": threshold, "architecture": architecture}, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "manifest.json").write_bytes(manifest.read_bytes())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("optical", type=Path)
    parser.add_argument("radar", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--architecture", choices=("early_concat", "gated_residual"), default="early_concat")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    result = train(args.dataset, args.output, args.optical, args.radar, args.epochs, args.architecture)
    print(json.dumps({key: value for key, value in result.items() if key != "training"}, indent=2), flush=True)
