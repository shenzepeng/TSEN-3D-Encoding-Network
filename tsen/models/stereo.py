"""Stereo encoding: tri-dimensional encoding + cross-view fusion."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn

from .tridim import TriDimEncoding


class StereoFusion(nn.Module):
    """Cross-view feature fusion for a stereo pair.

    Each view is modulated by a gate conditioned on the concatenation of
    both views, allowing the network to exchange complementary information
    (e.g. depth / appearance cues) between the pair before aggregation.

    Args:
        channels: number of channels of each view's feature map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 2 * channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
        gate_a, gate_b = self.gate(torch.cat([feat_a, feat_b], dim=1)).chunk(2, dim=1)
        return feat_a * (1.0 + gate_a) + feat_b * (1.0 + gate_b)


class StereoEncoder(nn.Module):
    """Apply tri-dimensional encoding and stereo fusion at every scale.

    Args:
        channels: channel count of each level of the feature pyramid.
        reduction: reduction ratio of the tri-dimensional encoding gates.
    """

    def __init__(self, channels: Sequence[int], reduction: int = 16) -> None:
        super().__init__()
        self.encoders = nn.ModuleList([TriDimEncoding(c, reduction) for c in channels])
        self.fusions = nn.ModuleList([StereoFusion(c) for c in channels])

    def forward(
        self,
        feats_a: List[torch.Tensor],
        feats_b: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        fused = []
        for encode, fuse, fa, fb in zip(self.encoders, self.fusions, feats_a, feats_b):
            fused.append(fuse(encode(fa), encode(fb)))
        return fused
