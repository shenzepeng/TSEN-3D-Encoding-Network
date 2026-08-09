"""Loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss, useful for imbalanced screening datasets.

    Args:
        gamma: focusing parameter.
        weight: optional per-class weight tensor.
        label_smoothing: label smoothing factor.
    """

    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_loss(name: str = "cross_entropy", **kwargs) -> nn.Module:
    """Build a loss function by name (``cross_entropy`` | ``focal``)."""
    name = name.lower()
    weight = kwargs.get("weight", None)
    label_smoothing = float(kwargs.get("label_smoothing", 0.0))
    if name in {"cross_entropy", "ce"}:
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=float(kwargs.get("gamma", 2.0)), weight=weight, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss: {name}")
