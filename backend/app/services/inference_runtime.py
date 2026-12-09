"""Inference runtime configuration: device selection and per-mission concurrency guards."""
from __future__ import annotations

from contextlib import contextmanager
import os
from threading import Lock

_REGISTRY_LOCK = Lock()
_ACTIVE_MISSIONS: set[str] = set()


def get_device() -> str:
    """Resolve inference device from SATQUERY_DEVICE ('auto', 'cpu', 'cuda')."""
    configured = os.environ.get("SATQUERY_DEVICE", "auto").strip().lower()
    if configured in {"cpu", "cuda", "mps"}:
        return configured
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


@contextmanager
def mission_inference_slot(mission_id: str):
    """Prevent concurrent inference on the same mission without blocking other missions."""
    with _REGISTRY_LOCK:
        if mission_id in _ACTIVE_MISSIONS:
            raise BlockingIOError(f"Inference is already running for mission '{mission_id}'.")
        _ACTIVE_MISSIONS.add(mission_id)
    try:
        yield
    finally:
        with _REGISTRY_LOCK:
            _ACTIVE_MISSIONS.discard(mission_id)
