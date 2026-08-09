"""Evaluation / prediction loops."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..utils.metrics import compute_metrics


def split_stereo(images) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Normalize a batch of images into ``(view_a, view_b | None)``."""
    if isinstance(images, (tuple, list)):
        return images[0], images[1]
    return images, None


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device) -> Tuple[List, np.ndarray]:
    """Run inference over a loader.

    Returns:
        keys: per-sample labels (tensor batches) or paths (string batches),
              flattened into a list.
        probs: class probabilities, shape ``(N, num_classes)``.
    """
    model.eval()
    keys: List = []
    probs: List[torch.Tensor] = []
    for images, key in loader:
        view_a, view_b = split_stereo(images)
        view_a = view_a.to(device, non_blocking=True)
        view_b = view_b.to(device, non_blocking=True) if view_b is not None else None
        logits = model(view_a, view_b)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        keys.extend(key.tolist() if torch.is_tensor(key) else list(key))
    return keys, torch.cat(probs).numpy()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """Evaluate a model on a labeled loader.

    Returns the metrics from :func:`compute_metrics`, plus ``loss`` when a
    criterion is provided.
    """
    model.eval()
    y_true: List[int] = []
    probs: List[torch.Tensor] = []
    total_loss, total_n = 0.0, 0
    for images, targets in loader:
        view_a, view_b = split_stereo(images)
        view_a = view_a.to(device, non_blocking=True)
        view_b = view_b.to(device, non_blocking=True) if view_b is not None else None
        targets = targets.to(device, non_blocking=True)
        logits = model(view_a, view_b)
        if criterion is not None:
            total_loss += criterion(logits, targets).item() * targets.size(0)
            total_n += targets.size(0)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        y_true.extend(targets.tolist())

    metrics = compute_metrics(np.asarray(y_true), torch.cat(probs).numpy())
    if criterion is not None:
        metrics["loss"] = total_loss / max(total_n, 1)
    return metrics
