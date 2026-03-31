"""
Water-Aware Attention Module (Stage 3).

Detects water and flood-affected regions in the UAV imagery using
channel + spatial attention. Applied between the backbone and FPN.

Architecture:
  - Water detection path: sigmoid heatmap over water-like pixels
  - Enhancement path: amplifies features in flood-affected regions
  - Suppression mask: attenuates water reflections / muddy noise
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class SpatialAttention(nn.Module):
    """2D spatial attention using avg + max pooling across channel dim."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map, _ = x.max(dim=1, keepdim=True)
        cat = torch.cat([avg_map, max_map], dim=1)
        w = self.sigmoid(self.conv(cat))
        return x * w


class WaterAwareAttention(nn.Module):
    """
    Spatial attention module tuned for flood scenes.

    Three branches (applied per FPN scale):
      1. Water heatmap branch: thin CNN that learns to highlight water pixels
         (supervised weakly through the 'water' class segmentation).
      2. Enhancement branch: CBAM-style attention + enhancement gate that
         amplifies features in high-water-likelihood regions.
      3. Suppression branch: inverted water heatmap used to down-weight
         specular reflections and muddy-water noise.

    Parameters
    ----------
    channels : int
        Number of input/output channels at each FPN scale.
    reduction : int
        Channel reduction ratio for squeeze-and-excite sub-block.
    """

    def __init__(self, channels: int = 256, reduction: int = 16):
        super().__init__()

        # ----- Water Detection Branch -----
        self.water_detector = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid(),                      # → [0, 1] water heatmap
        )

        # ----- Enhancement Branch (CBAM) -----
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()

        # Gate: blends enhanced features with water heatmap guidance
        self.enhance_gate = nn.Sequential(
            nn.Conv2d(channels + 1, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )

        # ----- Suppression Branch -----
        # Learnable suppression: down-weights reflection-like artifacts
        self.suppress_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid(),
        )

        # Final projection to keep residual stable
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.BatchNorm2d(channels)

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        return_heatmaps: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        feats : dict of {scale: (B, C, H, W)} — typically p3–p6.
        return_heatmaps : bool
            If True, also return water heatmaps per scale for visualisation.

        Returns
        -------
        out_feats : dict of {scale: (B, C, H, W)}
        (optionally) heatmaps : dict of {scale: (B, 1, H, W)}
        """
        out_feats: Dict[str, torch.Tensor] = {}
        heatmaps: Dict[str, torch.Tensor] = {}

        for scale, x in feats.items():
            # 1. Water heatmap
            water_map = self.water_detector(x)        # (B, 1, H, W)

            # 2. Enhancement
            x_enh = self.channel_attn(x)
            x_enh = self.spatial_attn(x_enh)

            # Gate: use water map to guide enhancement
            gate = self.enhance_gate(torch.cat([x_enh, water_map], dim=1))
            x_enh = x_enh * gate

            # 3. Suppression: suppress high-reflection / non-flood regions
            supp_map = self.suppress_conv(x)          # (B, 1, H, W)
            # High suppression score → this region is "noisy" → scale down
            x_enh = x_enh * (1.0 + water_map - 0.5 * supp_map)

            # Residual + normalise
            out = self.norm(self.proj(x_enh)) + x
            out_feats[scale] = out
            heatmaps[scale] = water_map

        if return_heatmaps:
            return out_feats, heatmaps
        return out_feats
