"""U-Net+ reimplemented from the paper's description (Vooda et al. 2026, Section 2.2).

What the paper specifies, and how it is implemented here:

* U-Net encoder-decoder with skip connections            -> 4 down / 4 up stages, widths 64..1024
* depth-wise separable convolutions + group normalization -> second conv of every block is a
  depth-wise separable conv; every conv is followed by GroupNorm(8)
* Swish activation instead of ReLU                       -> nn.SiLU (Swish with beta = 1)
* lightweight attention on the skip connections          -> additive attention gates
  (Oktay et al. 2018), inner width = skip channels / 2
* ~40% fewer parameters than a vanilla U-Net             -> 17.5M vs 31.0M (~44% fewer)
  with this layout (checked in tests/test_models.py)
* patch compression (1000 px tiles resized to 512 px)    -> done at inference in
  ``usswater.predict`` and at training time by the dataset's ``input_size``

The paper does not list exact layer settings, so this is a faithful reimplementation of the
described design, not the authors' original weights or code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, ch), ch)


class ConvGNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), _gn(cout), nn.SiLU(inplace=True))


class SeparableConvGNAct(nn.Sequential):
    """Depth-wise 3x3 followed by point-wise 1x1, then GroupNorm + Swish."""

    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
            nn.Conv2d(cin, cout, 1, bias=False),
            _gn(cout),
            nn.SiLU(inplace=True),
        )


class Block(nn.Sequential):
    """Standard 3x3 conv (mixes channels across space) then a depth-wise separable conv."""

    def __init__(self, cin: int, cout: int):
        super().__init__(ConvGNAct(cin, cout), SeparableConvGNAct(cout, cout))


class AttentionGate(nn.Module):
    """Additive attention gate: the decoder signal decides which skip features pass."""

    def __init__(self, skip_ch: int, gate_ch: int, reduction: int = 2):
        super().__init__()
        inner = max(8, skip_ch // reduction)
        self.wx = nn.Sequential(nn.Conv2d(skip_ch, inner, 1, bias=False), _gn(inner))
        self.wg = nn.Sequential(nn.Conv2d(gate_ch, inner, 1, bias=False), _gn(inner))
        self.psi = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(inner, 1, 1), nn.Sigmoid())

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return skip * self.psi(self.wx(skip) + self.wg(gate))


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.gate = AttentionGate(cout, cout)
        self.block = Block(2 * cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:  # odd input sizes
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.gate(skip, x), x], dim=1))


class UNetPlus(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 1, widths=(64, 128, 256, 512, 1024)):
        super().__init__()
        self.inc = Block(in_channels, widths[0])
        self.downs = nn.ModuleList(
            nn.Sequential(nn.MaxPool2d(2), Block(widths[i], widths[i + 1])) for i in range(len(widths) - 1)
        )
        self.ups = nn.ModuleList(Up(widths[i], widths[i - 1]) for i in range(len(widths) - 1, 0, -1))
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for up in self.ups:
            y = up(y, skips.pop())
        return self.head(y)
