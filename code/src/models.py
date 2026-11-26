"""Small and large sentiment models behind two plain functions.

Models are loaded lazily on first use and kept in memory.
"""

import platform
from functools import lru_cache

import torch
from transformers import pipeline

from src.config import BATCH_SIZE, LARGE_MODEL, MAX_LENGTH, SMALL_MODEL


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_name() -> str:
    """Human-readable hardware name for the results log."""
    device = get_device()
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "mps":
        return f"mps-{platform.machine()}"
    return f"cpu-{platform.machine()}"


def sync() -> None:
    """Wait for queued GPU work to finish, so timers measure the real cost."""
    device = get_device()
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@lru_cache(maxsize=None)
def _load(model_name: str):
    return pipeline("text-classification", model=model_name, device=get_device())


def _run(model_name: str, texts: list[str]) -> list[dict]:
    return _load(model_name)(
        list(texts), batch_size=BATCH_SIZE, truncation=True, max_length=MAX_LENGTH
    )


def predict_small(texts: list[str]) -> tuple[list[str], list[float]]:
    """Small model: labels ('POSITIVE'/'NEGATIVE') and confidence of each label."""
    out = _run(SMALL_MODEL, texts)
    return [o["label"] for o in out], [float(o["score"]) for o in out]


def predict_large(texts: list[str]) -> list[str]:
    """Large model: labels only (its labels are the reference)."""
    return [o["label"] for o in _run(LARGE_MODEL, texts)]
