"""Model zoo for the USS-Water benchmark.

Names and what the paper used:

=================  ==============================================  =====================
name               model                                           paper Table 4 row
=================  ==============================================  =====================
``unetplus``       U-Net+ (this work, reimplemented)               U-Net+ (ours)
``unet``           vanilla U-Net                                   efficiency reference
``deeplabv3plus``  DeepLabV3+, ResNet-50 encoder (ImageNet)        DeepLabV3+
``pspnet``         PSPNet, ResNet-50 encoder (ImageNet)            PSPNet
``segformer_b0``   SegFormer with MiT-B0 encoder (ImageNet)        SegFormer-B0
``msresnet34``     MSResNet-34-style network (approximation)       MSResNet-34
=================  ==============================================  =====================

Models beyond the paper, tried as a "new approach" (ImageNet encoders, not in Table 4):
``unet_resnet34``, ``unet_effb0``, ``segformer_b2``, ``upernet_convnext_t``.

Every model takes a 3xHxW RGB tensor and returns 1xHxW water logits.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
from torch import nn

from .msresnet import MSResNet34
from .unet import UNet
from .unetplus import UNetPlus

MODEL_NAMES = ("unetplus", "unet", "deeplabv3plus", "pspnet", "segformer_b0", "msresnet34")
EXTRA_MODEL_NAMES = ("unet_resnet34", "unet_effb0", "segformer_b2", "upernet_convnext_t")

# Results reported in the paper (Table 4), for side-by-side comparison.
PAPER_TABLE4 = {
    "deeplabv3plus": {"iou": 81.6, "precision": 0.90, "recall": 0.95, "f1": 92.0, "fps": 3.2, "gpu_gb": 8.4},
    "msresnet34": {"iou": 84.1, "precision": 0.96, "recall": 0.94, "f1": 95.4, "fps": 1.9, "gpu_gb": 10.7},
    "pspnet": {"iou": 82.3, "precision": 0.94, "recall": 0.92, "f1": 93.0, "fps": 2.8, "gpu_gb": 9.1},
    "segformer_b0": {"iou": 83.4, "precision": 0.95, "recall": 0.93, "f1": 94.1, "fps": 4.5, "gpu_gb": 5.8},
    "unetplus": {"iou": 83.2, "precision": 0.98, "recall": 0.88, "f1": 93.6, "fps": 6.0, "gpu_gb": 4.2},
}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create a model by name. ``pretrained`` loads ImageNet encoder weights where the paper did."""
    w = "imagenet" if pretrained else None
    if name == "unetplus":
        return UNetPlus()
    if name == "unet":
        return UNet()
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=w, classes=1)
    if name == "pspnet":
        return smp.PSPNet(encoder_name="resnet50", encoder_weights=w, classes=1, upsampling=8)
    if name == "segformer_b0":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=w, classes=1)
    if name == "msresnet34":
        return MSResNet34(encoder_weights=w)
    if name == "unet_resnet34":
        return smp.Unet(encoder_name="resnet34", encoder_weights=w, classes=1)
    if name == "unet_effb0":
        return smp.Unet(encoder_name="efficientnet-b0", encoder_weights=w, classes=1)
    if name == "segformer_b2":
        return smp.Segformer(encoder_name="mit_b2", encoder_weights=w, classes=1)
    if name == "upernet_convnext_t":
        return smp.UPerNet(encoder_name="tu-convnext_tiny", encoder_weights=w, classes=1)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES + EXTRA_MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = ["MODEL_NAMES", "PAPER_TABLE4", "build_model", "count_parameters", "UNet", "UNetPlus", "MSResNet34"]
