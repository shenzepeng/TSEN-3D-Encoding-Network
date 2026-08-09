"""Checkpoint saving / loading."""

from __future__ import annotations

import logging
import os
from typing import Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    """Load a checkpoint, preferring weights-only (safe) deserialization.

    Falls back to full unpickling only for legacy checkpoints that contain
    non-tensor objects -- never do this with untrusted files.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        logger.warning(
            "Falling back to unrestricted torch.load for %s. "
            "Only load checkpoints from sources you trust.",
            path,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def load_weights(model: nn.Module, checkpoint: Union[str, dict], strict: bool = True) -> nn.Module:
    """Load model weights from a checkpoint path or state dict.

    Handles checkpoints saved as ``{"model": state_dict, ...}`` as well as
    raw state dicts, and strips the ``module.`` prefix left by
    DistributedDataParallel.
    """
    state = load_checkpoint(checkpoint) if isinstance(checkpoint, str) else checkpoint
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=strict)
    return model
