"""
Attention-Based Feature Fusion.

Cross-attention module that fuses CNN (local) and ViT (global) feature maps
at each FPN scale using a learnable gating mechanism.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleAttentionFusion(nn.Module):
    """
    Single-scale cross-attention fusion block.

    Queries come from the CNN branch (local context).
    Keys/Values come from the ViT branch (global context).
    Output is a residually gated blend of both streams.

    Parameters
    ----------
    channels : int
        Feature channel dimension (same for both branches at this scale).
    num_heads : int
        Number of attention heads.
    dropout : float
        Dropout on attention weights.
    """

    def __init__(self, channels: int = 256, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.channels = channels

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_cnn = nn.LayerNorm(channels)
        self.norm_vit = nn.LayerNorm(channels)
        self.norm_out = nn.LayerNorm(channels)

        # Learnable scalar gates for CNN vs ViT contributions
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid(),
        )

        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
            nn.Dropout(dropout),
        )

    def forward(
        self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        cnn_feat : (B, C, H, W)
        vit_feat : (B, C, H, W) — same spatial size as cnn_feat

        Returns
        -------
        fused : (B, C, H, W)
        """
        B, C, H, W = cnn_feat.shape

        # Flatten spatial dims: (B, H*W, C)
        cnn_seq = cnn_feat.flatten(2).permute(0, 2, 1)  # (B, N, C)
        vit_seq = vit_feat.flatten(2).permute(0, 2, 1)  # (B, N, C)

        cnn_seq = self.norm_cnn(cnn_seq)
        vit_seq = self.norm_vit(vit_seq)

        # CNN queries, ViT keys/values
        attn_out, _ = self.cross_attn(cnn_seq, vit_seq, vit_seq)  # (B, N, C)
        attn_out = self.norm_out(attn_out + cnn_seq)               # residual

        # FFN
        attn_out = attn_out + self.ffn(attn_out)

        # Reshape back to spatial
        attn_map = attn_out.permute(0, 2, 1).reshape(B, C, H, W)

        # Gated fusion: blend cross-attention output with raw ViT feature
        gate = self.gate(torch.cat([attn_map, vit_feat], dim=1))   # (B, C, H, W)
        fused = gate * attn_map + (1.0 - gate) * vit_feat

        return fused


class AttentionFusion(nn.Module):
    """
    Multi-scale attention fusion that applies ScaleAttentionFusion
    independently at every FPN scale.

    Parameters
    ----------
    channels : int
        Channel dimension (same for both branches at all scales).
    num_heads : int
        Attention heads per scale.
    scales : list of str
        Feature-map names to fuse, e.g. ["p3","p4","p5","p6"].
    """

    def __init__(
        self,
        channels: int = 256,
        num_heads: int = 8,
        scales: list = None,
    ):
        super().__init__()
        self.scales = scales or ["p3", "p4", "p5", "p6"]
        self.scale_fusers = nn.ModuleDict(
            {
                scale: ScaleAttentionFusion(channels, num_heads)
                for scale in self.scales
            }
        )

    def forward(
        self,
        cnn_feats: Dict[str, torch.Tensor],
        vit_feats: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        cnn_feats : dict of (B, C, H_s, W_s)
        vit_feats : dict of (B, C, H_s, W_s) — may have different spatial size;
                    will be interpolated to match cnn_feats if needed.

        Returns
        -------
        fused : dict of (B, C, H_s, W_s) — same spatial as cnn_feats
        """
        fused: Dict[str, torch.Tensor] = {}
        for scale in self.scales:
            cnn_f = cnn_feats[scale]
            vit_f = vit_feats[scale]
            # Align spatial dimensions if mismatch (ViT resize artefact)
            if vit_f.shape[-2:] != cnn_f.shape[-2:]:
                vit_f = F.interpolate(vit_f, size=cnn_f.shape[-2:],
                                      mode="bilinear", align_corners=False)
            fused[scale] = self.scale_fusers[scale](cnn_f, vit_f)
        return fused
