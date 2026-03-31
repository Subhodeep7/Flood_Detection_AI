"""
CNN Branch: ResNet-50 + Feature Pyramid Network.

Extracts multi-scale local spatial feature maps [P3, P4, P5, P6] from
UAV imagery. Serves as the local-feature arm of the hybrid backbone.
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models
from typing import Dict, List


class ResNetFPNCNNBranch(nn.Module):
    """
    ResNet-50 backbone + lightweight FPN producing 4-scale feature maps.

    Output channel dimension: ``out_channels`` (default 256) for all scales.

    Attributes
    ----------
    out_channels : int
        Number of channels in each output feature map.
    out_strides : List[int]
        Corresponding strides [8, 16, 32, 64] for P3–P6.
    """

    def __init__(
        self,
        pretrained: bool = True,
        out_channels: int = 256,
        freeze_at: int = 2,  # freeze stem and first N res-stages
    ):
        super().__init__()
        self.out_channels = out_channels

        # ------------------------------------------------------------------ #
        # Backbone
        # ------------------------------------------------------------------ #
        backbone = tv_models.resnet50(
            weights=tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Stem + stages
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1   # stride 4,  channels 256
        self.layer2 = backbone.layer2   # stride 8,  channels 512
        self.layer3 = backbone.layer3   # stride 16, channels 1024
        self.layer4 = backbone.layer4   # stride 32, channels 2048

        # Freeze early layers
        self._freeze_stages(freeze_at)

        # ------------------------------------------------------------------ #
        # Lateral + top-down FPN
        # ------------------------------------------------------------------ #
        # Lateral projections (1×1 conv)
        self.lat2 = nn.Conv2d(512,  out_channels, 1)
        self.lat3 = nn.Conv2d(1024, out_channels, 1)
        self.lat4 = nn.Conv2d(2048, out_channels, 1)

        # Output smoothing (3×3 conv)
        self.smooth2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # P6: extra stride-2 downsampling of P5
        self.p6_conv = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

        self._init_weights()

    # ---------------------------------------------------------------------- #
    def _freeze_stages(self, freeze_at: int):
        stages = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        for i in range(min(freeze_at + 1, len(stages))):
            for param in stages[i].parameters():
                param.requires_grad = False

    def _init_weights(self):
        for m in [self.lat2, self.lat3, self.lat4,
                  self.smooth2, self.smooth3, self.smooth4, self.p6_conv]:
            nn.init.kaiming_uniform_(m.weight, a=1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # ---------------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, 3, H, W)

        Returns
        -------
        dict mapping "p3" … "p6" to (B, out_channels, H/s, W/s)
        """
        # Bottom-up
        c1 = self.stem(x)       # /4
        c2 = self.layer1(c1)    # /4  (skip — not used in FPN here)
        c3 = self.layer2(c2)    # /8
        c4 = self.layer3(c3)    # /16
        c5 = self.layer4(c4)    # /32

        # Top-down with lateral connections
        p5 = self.lat4(c5)
        p4 = self.lat3(c4) + nn.functional.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat2(c3) + nn.functional.interpolate(p4, size=c3.shape[-2:], mode="nearest")

        p3 = self.smooth2(p3)
        p4 = self.smooth3(p4)
        p5 = self.smooth4(p5)
        p6 = self.p6_conv(p5)

        return {"p3": p3, "p4": p4, "p5": p5, "p6": p6}
