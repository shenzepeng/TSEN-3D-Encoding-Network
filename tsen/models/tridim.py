"""Tri-dimensional encoding blocks.

The core idea of TSEN is to decompose feature encoding along three
complementary dimensions -- height (H), width (W) and channel (C) -- so
that spatial correlation and inter-channel dependency are modeled
explicitly, instead of relying on plain 2D convolutions alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TriDimEncoding(nn.Module):
    """Factorized attention along the H, W and C dimensions.

    For an input tensor of shape ``(B, C, H, W)`` the module produces three
    attention maps:

    * ``a_h``: ``(B, C, H, 1)`` -- row-wise attention,
    * ``a_w``: ``(B, C, 1, W)`` -- column-wise attention,
    * ``a_c``: ``(B, C, 1, 1)`` -- channel attention,

    and reweights the input by their element-wise product. This gives a
    cheap, fully-convolutional approximation of tri-dimensional correlation
    modeling with only ``O(C^2 / r)`` extra parameters per gate.

    Args:
        channels: number of input channels.
        reduction: channel reduction ratio inside each gate.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)

        def gate() -> nn.Module:
            return nn.Sequential(
                nn.Conv2d(channels, hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, channels, kernel_size=1),
                nn.Sigmoid(),
            )

        self.gate_h = gate()
        self.gate_w = gate()
        self.gate_c = gate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_h = self.gate_h(x.mean(dim=3, keepdim=True))       # (B, C, H, 1)
        a_w = self.gate_w(x.mean(dim=2, keepdim=True))       # (B, C, 1, W)
        a_c = self.gate_c(x.mean(dim=(2, 3), keepdim=True))  # (B, C, 1, 1)
        return x * a_h * a_w * a_c
