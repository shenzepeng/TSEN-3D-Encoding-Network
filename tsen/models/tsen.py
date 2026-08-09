"""TSEN: Tri-dimensional Stereo Encoding Network."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from .backbone import StereoBackbone
from .heads import ClassificationHead
from .stereo import StereoEncoder


class TSEN(nn.Module):
    """Tri-dimensional Stereo Encoding Network.

    The network consumes either a stereo pair of views (e.g. pre- and
    post-acetic-acid colposcopy images) or a single view, which is
    internally replicated into a pseudo stereo pair:

    * two tensors ``(view_a, view_b)``, each ``(B, C, H, W)``;
    * one stacked tensor ``(B, 2, C, H, W)``;
    * one single-view tensor ``(B, C, H, W)``.

    Both views are embedded by a weight-shared backbone; at every scale the
    features are reweighted by tri-dimensional (H / W / C) encoding and then
    fused across views. The deepest fused representation feeds the
    classification head.

    Args:
        in_channels: number of input channels per view.
        num_classes: number of output classes.
        width: base channel width of the backbone.
        depths: number of residual blocks per backbone stage.
        reduction: reduction ratio of the tri-dimensional encoding gates.
        dropout: dropout probability of the classification head.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        width: int = 32,
        depths: Sequence[int] = (2, 2, 2, 2),
        reduction: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = StereoBackbone(in_channels, width, depths)
        self.encoder = StereoEncoder(self.backbone.out_channels, reduction)
        self.head = ClassificationHead(self.backbone.out_channels[-1], num_classes, dropout)

    def forward(self, view_a: torch.Tensor, view_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        if view_b is None:
            if view_a.dim() == 5:  # stacked stereo pair: (B, 2, C, H, W)
                view_a, view_b = view_a[:, 0], view_a[:, 1]
            else:  # single view: replicate into a pseudo pair
                view_b = view_a
        feats_a = self.backbone(view_a)
        feats_b = self.backbone(view_b)
        fused = self.encoder(feats_a, feats_b)
        return self.head(fused[-1])
