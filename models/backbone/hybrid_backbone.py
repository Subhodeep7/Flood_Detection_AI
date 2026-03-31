"""
Hybrid CNN + Transformer Backbone.

Combines ResNetFPNCNNBranch (local features) and ViTBranch (global features)
via AttentionFusion to produce fused multi-scale representations.
"""

from typing import Dict

import torch
import torch.nn as nn

from models.backbone.cnn_branch import ResNetFPNCNNBranch
from models.backbone.vit_branch import ViTBranch
from models.backbone.attention_fusion import AttentionFusion


class HybridBackbone(nn.Module):
    """
    Hybrid CNN + ViT backbone for UAV flood detection.

    Architecture
    -----------
    Input image
        │
        ├─► ResNetFPNCNNBranch ──────────────────────
        │          {p3, p4, p5, p6}                  │
        │                                            ▼
        └─► ViTBranch                          AttentionFusion
                   {p3, p4, p5, p6}           ──────────────
                                              Fused {p3,p4,p5,p6}

    Parameters
    ----------
    cnn_pretrained : bool
        Use ImageNet-pretrained ResNet-50 weights.
    vit_pretrained : bool
        Use ImageNet-pretrained ViT weights.
    vit_model : str
        timm model identifier for ViT.
    out_channels : int
        Channel dimension for all FPN scales.
    freeze_cnn_at : int
        Number of ResNet stages to freeze (0 = none).
    num_fusion_heads : int
        Attention heads in AttentionFusion.
    """

    def __init__(
        self,
        cnn_pretrained: bool = True,
        vit_pretrained: bool = True,
        vit_model: str = "vit_base_patch16_224",
        out_channels: int = 256,
        freeze_cnn_at: int = 2,
        num_fusion_heads: int = 8,
    ):
        super().__init__()

        self.cnn_branch = ResNetFPNCNNBranch(
            pretrained=cnn_pretrained,
            out_channels=out_channels,
            freeze_at=freeze_cnn_at,
        )

        self.vit_branch = ViTBranch(
            model_name=vit_model,
            pretrained=vit_pretrained,
            out_channels=out_channels,
        )

        self.fusion = AttentionFusion(
            channels=out_channels,
            num_heads=num_fusion_heads,
        )

        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, 3, H, W)

        Returns
        -------
        fused feature maps: {"p3": ..., "p4": ..., "p5": ..., "p6": ...}
        each of shape (B, out_channels, H/stride, W/stride)
        """
        cnn_feats = self.cnn_branch(x)
        vit_feats = self.vit_branch(x)
        fused = self.fusion(cnn_feats, vit_feats)
        return fused
