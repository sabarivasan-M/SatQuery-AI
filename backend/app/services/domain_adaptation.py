"""Domain adaptation pipelines for non-RGB modalities (SAR, multispectral) and VQA/grounding."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


def adapt_multichannel_classifier(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    modality: str,
    class_names: Sequence[str],
    output: Path | None = None,
    epochs: int = 12,
    rank: int = 8,
    seed: int = 42,
) -> dict:
    """Adapt a lightweight spatial encoder + low-rank residual adapter to SAR or multispectral inputs."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    if modality not in {"sar", "multispectral"}:
        raise ValueError("Multichannel adaptation supports 'sar' or 'multispectral' modalities.")
    if not all(k in splits for k in ("train", "validation", "test")):
        raise ValueError("train, validation, and test splits are required.")

    torch.manual_seed(seed)
    x_train = torch.from_numpy(splits["train"][0]).float()
    y_train = torch.from_numpy(splits["train"][1]).long()
    x_val = torch.from_numpy(splits["validation"][0]).float()
    y_val = torch.from_numpy(splits["validation"][1]).long()
    x_test = torch.from_numpy(splits["test"][0]).float()
    y_test = torch.from_numpy(splits["test"][1]).long()

    in_channels = int(x_train.shape[1])
    num_classes = len(class_names)
    embed_dim = 32

    class MultiChannelAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(16, embed_dim),
            )
            self.residual = nn.Sequential(
                nn.Linear(embed_dim, rank, bias=False),
                nn.Linear(rank, embed_dim, bias=False),
            )
            nn.init.zeros_(self.residual[-1].weight)
            self.head = nn.Linear(embed_dim, num_classes)

        def forward(self, x, adapted: bool = True):
            feat = self.stem(x)
            if adapted:
                feat = F.normalize(feat + self.residual(feat), dim=-1)
            else:
                feat = F.normalize(feat, dim=-1)
            return self.head(feat)

    model = MultiChannelAdapter()
    with torch.no_grad():
        baseline_test_acc = float((model(x_test, adapted=False).argmax(dim=1) == y_test).float().mean().item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    best_val = -1.0
    best_state = None
    best_epoch = 1
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x_train, adapted=True), y_train)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_acc = float((model(x_val, adapted=True).argmax(dim=1) == y_val).float().mean().item())
        history.append({"epoch": epoch, "training_loss": float(loss.item()), "validation_accuracy": val_acc})
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    with torch.no_grad():
        adapted_test_acc = float((model(x_test, adapted=True).argmax(dim=1) == y_test).float().mean().item())

    metrics = {
        "task": f"{modality}_scene_classification",
        "modality": modality,
        "in_channels": in_channels,
        "rank": rank,
        "seed": seed,
        "best_epoch": best_epoch,
        "baseline_test_accuracy": baseline_test_acc,
        "adapted_test_accuracy": adapted_test_acc,
        "class_names": list(class_names),
        "training_log": history,
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        torch.save({"state_dict": best_state, "modality": modality, "in_channels": in_channels,
                    "class_names": list(class_names), "rank": rank}, output / "adapter.pt")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def adapt_vqa_head(
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    answer_vocab: Sequence[str],
    output: Path | None = None,
    epochs: int = 15,
    rank: int = 8,
    seed: int = 42,
) -> dict:
    """Train a low-rank multimodal VQA adapter over frozen image and question feature embeddings."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not all(k in splits for k in ("train", "validation", "test")):
        raise ValueError("train, validation, and test splits are required.")

    torch.manual_seed(seed)
    img_tr, txt_tr, y_tr = (torch.from_numpy(a) for a in splits["train"])
    img_va, txt_va, y_va = (torch.from_numpy(a) for a in splits["validation"])
    img_te, txt_te, y_te = (torch.from_numpy(a) for a in splits["test"])
    img_dim, txt_dim = int(img_tr.shape[1]), int(txt_tr.shape[1])

    class VQAAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.fused_dim = img_dim + txt_dim
            self.adapter = nn.Sequential(
                nn.Linear(self.fused_dim, rank, bias=False),
                nn.ReLU(),
                nn.Linear(rank, self.fused_dim, bias=False),
            )
            nn.init.zeros_(self.adapter[-1].weight)
            self.classifier = nn.Linear(self.fused_dim, len(answer_vocab))

        def forward(self, img, txt, adapted: bool = True):
            fused = torch.cat((img.float(), txt.float()), dim=-1)
            if adapted:
                fused = fused + self.adapter(fused)
            return self.classifier(fused)

    model = VQAAdapter()
    with torch.no_grad():
        baseline_acc = float((model(img_te, txt_te, adapted=False).argmax(dim=1) == y_te.long()).float().mean().item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    best_val = -1.0
    best_state = None
    best_epoch = 1
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(img_tr, txt_tr, adapted=True), y_tr.long())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_acc = float((model(img_va, txt_va, adapted=True).argmax(dim=1) == y_va.long()).float().mean().item())
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    with torch.no_grad():
        adapted_acc = float((model(img_te, txt_te, adapted=True).argmax(dim=1) == y_te.long()).float().mean().item())

    metrics = {
        "task": "vqa_head_adaptation",
        "rank": rank,
        "seed": seed,
        "best_epoch": best_epoch,
        "baseline_test_accuracy": baseline_acc,
        "adapted_test_accuracy": adapted_acc,
        "answer_vocab": list(answer_vocab),
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        torch.save({"state_dict": best_state, "answer_vocab": list(answer_vocab), "rank": rank}, output / "vqa_adapter.pt")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def adapt_grounding_reranker(
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    output: Path | None = None,
    epochs: int = 15,
    rank: int = 8,
    seed: int = 42,
) -> dict:
    """Train a residual region-text similarity adapter for referring-expression grounding.

    Each split tuple contains (region_embeddings [N, K, D], query_embeddings [N, D], target_region_index [N]).
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not all(k in splits for k in ("train", "validation", "test")):
        raise ValueError("train, validation, and test splits are required.")

    torch.manual_seed(seed)
    reg_tr, q_tr, y_tr = (torch.from_numpy(a) for a in splits["train"])
    reg_va, q_va, y_va = (torch.from_numpy(a) for a in splits["validation"])
    reg_te, q_te, y_te = (torch.from_numpy(a) for a in splits["test"])
    dim = int(q_tr.shape[1])

    adapter = nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim, bias=False))
    nn.init.zeros_(adapter[-1].weight)

    def score(regions, queries, adapted: bool):
        r = F.normalize(regions.float() + adapter(regions.float()), dim=-1) if adapted else F.normalize(regions.float(), dim=-1)
        q = F.normalize(queries.float(), dim=-1).unsqueeze(-1)
        return torch.bmm(r, q).squeeze(-1) * 20.0

    with torch.no_grad():
        baseline_top1 = float((score(reg_te, q_te, False).argmax(dim=1) == y_te.long()).float().mean().item())

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.02)
    best_val = -1.0
    best_state = None
    best_epoch = 1
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = F.cross_entropy(score(reg_tr, q_tr, True), y_tr.long())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_acc = float((score(reg_va, q_va, True).argmax(dim=1) == y_va.long()).float().mean().item())
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}

    adapter.load_state_dict(best_state)
    with torch.no_grad():
        adapted_top1 = float((score(reg_te, q_te, True).argmax(dim=1) == y_te.long()).float().mean().item())

    metrics = {
        "task": "grounding_reranker_adaptation",
        "rank": rank,
        "seed": seed,
        "best_epoch": best_epoch,
        "baseline_test_top1": baseline_top1,
        "adapted_test_top1": adapted_top1,
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        torch.save({"state_dict": best_state, "rank": rank, "dim": dim}, output / "grounding_adapter.pt")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
