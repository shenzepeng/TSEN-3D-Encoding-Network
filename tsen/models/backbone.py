"""Weight-shared (siamese) convolutional backbone."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.act = nn.SiLU(inplace=True)
        if cin == cout and stride == 1:
            self.short = nn.Identity()
        else:
            self.short = ConvBNAct(cin, cout, 1, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.short(x))


class StereoBackbone(nn.Module):
    """Siamese backbone producing a multi-scale feature pyramid per view.

    The same instance is applied to both views of a stereo pair so that the
    two views are embedded in a shared feature space (weight sharing).

    Args:
        in_channels: number of input channels per view.
        width: base channel width.
        depths: number of residual blocks in each of the four stages.
    """

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 32,
        depths: Sequence[int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        channels = [width, width * 2, width * 4, width * 8]
        self.out_channels: List[int] = channels

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, width, 3, 2),
            ConvBNAct(width, width, 3, 1),
        )

        stages = []
        cin = width
        for i, (cout, depth) in enumerate(zip(channels, depths)):
            blocks = [ResidualBlock(cin, cout, stride=1 if i == 0 else 2)]
            blocks += [ResidualBlock(cout, cout) for _ in range(depth - 1)]
            stages.append(nn.Sequential(*blocks))
            cin = cout
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats
