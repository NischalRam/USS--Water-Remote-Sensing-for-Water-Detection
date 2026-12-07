"""MSResNet-34-style multiscale residual network.

Approximation of Dang & Li (2021), "MSResNet: multiscale residual network via self-supervised
learning for water-body detection in remote sensing imagery". The original's exact layers and its
self-supervised pre-training are not reproduced. Here:

* ResNet-34 encoder (ImageNet weights when available)
* multiscale residual context block on the deepest features (parallel dilated 3x3 convs, d=1,2,4,8)
* U-Net style decoder whose outputs at 1/16, 1/8, 1/4 and 1/2 scale are fused before the head
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn


def _cbr(cin: int, cout: int, k: int = 3, d: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class MultiScaleResidual(nn.Module):
    def __init__(self, ch: int, dilations=(1, 2, 4, 8)):
        super().__init__()
        mid = ch // 4
        self.branches = nn.ModuleList(_cbr(ch, mid, 3, d) for d in dilations)
        self.fuse = nn.Sequential(nn.Conv2d(mid * len(dilations), ch, 1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.fuse(torch.cat([b(x) for b in self.branches], dim=1)))


class MSResNet34(nn.Module):
    def __init__(self, num_classes: int = 1, encoder_weights: str | None = "imagenet", dec=(256, 128, 64, 32)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder("resnet34", in_channels=3, depth=5, weights=encoder_weights)
        ch = self.encoder.out_channels  # (3, 64, 64, 128, 256, 512)
        self.context = MultiScaleResidual(ch[5])
        self.dec = nn.ModuleList()
        cin = ch[5]
        for skip_ch, cout in zip((ch[4], ch[3], ch[2], ch[1]), dec):
            self.dec.append(nn.Sequential(_cbr(cin + skip_ch, cout), _cbr(cout, cout)))
            cin = cout
        self.side = nn.ModuleList(nn.Conv2d(c, 32, 1) for c in dec)
        self.fuse = nn.Sequential(_cbr(32 * len(dec), 64), _cbr(64, 32))
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        f = self.encoder(x)  # strides 1, 2, 4, 8, 16, 32
        y = self.context(f[5])
        sides = []
        for i, (block, skip) in enumerate(zip(self.dec, (f[4], f[3], f[2], f[1]))):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat([y, skip], dim=1))
            sides.append(self.side[i](y))
        half = sides[-1].shape[-2:]
        y = torch.cat([F.interpolate(s, size=half, mode="bilinear", align_corners=False) for s in sides], dim=1)
        y = self.head(self.fuse(y))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)
