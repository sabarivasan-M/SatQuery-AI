"""Registry-driven resolution of trained RemoteCLIP adapters and candidate prompts."""
from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelRegistryEntry

DEFAULT_BACKBONE = "RemoteCLIP-ViT-B-32.pt"
PREFERRED_ADAPTER_DIRS = (
    "eurosat-remoteclip-full-seed42",
    "eurosat-remoteclip-comparison-seed42",
    "eurosat-remoteclip-rank8-seed42",
)


def _parse_registry_metadata(entry: ModelRegistryEntry | None) -> dict:
    if entry is None:
        return {}
    for raw in (entry.performance_notes, entry.capabilities):
        if raw and raw.strip().startswith("{"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    return {}


def load_adapter_prompts(adapter_path: Path) -> list[str]:
    import torch

    saved = torch.load(adapter_path, map_location="cpu", weights_only=True)
    prompts = saved.get("prompts")
    if not isinstance(prompts, (list, tuple)) or not prompts:
        raise ValueError(f"Adapter '{adapter_path.name}' does not define candidate prompts.")
    return [str(p) for p in prompts]


def resolve_scene_classifier_adapter(
    db: Session,
    checkpoints_dir: Path,
    adapter_name: str | None = None,
    candidate_prompts: list[str] | None = None,
) -> tuple[Path, Path | None, list[str], dict]:
    """Resolve backbone checkpoint, optional adapter path, and prompts from the Model Registry."""
    query = select(ModelRegistryEntry).where(
        ModelRegistryEntry.task == "scene_classification",
        ModelRegistryEntry.status == "available",
    )
    if adapter_name:
        query = query.where(ModelRegistryEntry.name == adapter_name)
    entry = db.scalar(query)
    meta = _parse_registry_metadata(entry)

    backbone_name = meta.get("backbone_checkpoint") or DEFAULT_BACKBONE
    backbone_path = (checkpoints_dir / backbone_name).resolve()

    adapter_dir_name = adapter_name if (adapter_name and (checkpoints_dir / adapter_name / "adapter.pt").is_file()) else meta.get("adapter_dir")
    adapter_path: Path | None = None
    if adapter_dir_name:
        candidate = (checkpoints_dir / adapter_dir_name / "adapter.pt").resolve()
        if candidate.is_file():
            adapter_path = candidate

    if adapter_path is None:
        for dir_name in PREFERRED_ADAPTER_DIRS:
            candidate = (checkpoints_dir / dir_name / "adapter.pt").resolve()
            if candidate.is_file():
                adapter_path = candidate
                break

    if adapter_path is None:
        for candidate in sorted(checkpoints_dir.glob("*/adapter.pt")):
            adapter_path = candidate.resolve()
            break

    if candidate_prompts:
        prompts = [p.strip() for p in candidate_prompts if p.strip()]
        if adapter_path is not None:
            saved_prompts = load_adapter_prompts(adapter_path)
            if tuple(prompts) != tuple(saved_prompts):
                adapter_path = None  # Use zero-shot RemoteCLIP for custom prompt vocabularies.
    elif adapter_path is not None:
        prompts = load_adapter_prompts(adapter_path)
    elif isinstance(meta.get("prompts"), list) and meta["prompts"]:
        prompts = [str(p) for p in meta["prompts"]]
    else:
        raise ValueError("No scene classification adapter or prompt vocabulary is registered.")

    return backbone_path, adapter_path, prompts, {
        "registry_name": entry.name if entry else None,
        "registry_version": entry.version if entry else None,
        "adapter_dir": adapter_path.parent.name if adapter_path else None,
    }
