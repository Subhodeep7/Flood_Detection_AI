"""
ViT Branch: Vision Transformer for global context extraction.

Uses a pretrained ViT-Base (via timm) and reshapes patch token outputs
into spatial feature maps compatible with the FPN channel dimensions.
"""

import math
from typing import Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTBranch(nn.Module):
    """
    ViT-Base/16 backbone that converts patch tokens → spatial feature maps.

    The ViT is applied at a fixed resolution (224×224 by default).
    Patch tokens (14×14 = 196 tokens for patch-16) are reshaped to
    (B, D, 14, 14) and then projected + interpolated to match the
    spatial resolutions of the CNN FPN scales.

    Parameters
    ----------
    model_name : str
        timm model identifier.
    pretrained : bool
        Use ImageNet-pretrained weights.
    out_channels : int
        Output channels for each scale (should match CNN branch).
    output_strides : list of int
        Strides (relative to input) for each output scale.
    input_size : int
        ViT input resolution (must match patch grid: patch_size * grid_dim).
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        out_channels: int = 256,
        output_strides: list = None,
        input_size: int = 224,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.input_size = input_size
        self.output_strides = output_strides or [8, 16, 32, 64]

        # Load ViT without classification head
        self.vit = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,          # no cls head
            global_pool="",         # return all tokens
        )
        vit_dim = self.vit.embed_dim  # 768 for ViT-Base

        # Patch grid dimensions
        patch_size = self.vit.patch_embed.patch_size
        if isinstance(patch_size, (tuple, list)):
            patch_size = patch_size[0]
        self.patch_size = patch_size
        self.grid_h = input_size // patch_size  # 14
        self.grid_w = input_size // patch_size  # 14

        # Projection: ViT dim → out_channels (shared across scales here;
        # individual scale projections added below for flexibility)
        self.proj = nn.Sequential(
            nn.Conv2d(vit_dim, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        # Per-scale adapters to up-/down-sample the projected ViT feature
        # to match CNN strides [8, 16, 32, 64]
        # ViT features are at stride patch_size (16) relative to input.
        # We resize to match each target stride.
        n_scales = len(self.output_strides)
        self.scale_adapters = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, 3, padding=1)
             for _ in range(n_scales)]
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.proj[0]] + list(self.scale_adapters):
            nn.init.kaiming_uniform_(m.weight, a=1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, 3, H, W) — will be resized to self.input_size internally.

        Returns
        -------
        Dict mapping "p3" … "p6" to (B, out_channels, H/stride, W/stride)
        where H/stride is computed from the *original* input resolution.
        """
        B, _, H, W = x.shape

        # Resize to ViT input if necessary
        if H != self.input_size or W != self.input_size:
            x_vit = F.interpolate(x, size=(self.input_size, self.input_size),
                                  mode="bilinear", align_corners=False)
        else:
            x_vit = x

        # Forward through ViT, output shape: (B, 1 + N_patches, D)
        tokens = self.vit.forward_features(x_vit)  # (B, 1+196, 768)

        # Drop CLS token, reshape patch tokens → spatial map
        patch_tokens = tokens[:, 1:, :]             # (B, 196, 768)
        patch_tokens = patch_tokens.transpose(1, 2)  # (B, 768, 196)
        feat_map = patch_tokens.reshape(B, -1, self.grid_h, self.grid_w)  # (B, 768, 14, 14)

        # Project to out_channels
        feat_map = self.proj(feat_map)  # (B, 256, 14, 14)

        # Produce per-scale outputs by resizing to match CNN strides
        outputs: Dict[str, torch.Tensor] = {}
        scale_names = ["p3", "p4", "p5", "p6"]
        for i, (stride, name) in enumerate(zip(self.output_strides, scale_names)):
            target_h = math.ceil(H / stride)
            target_w = math.ceil(W / stride)
            scaled = F.interpolate(feat_map, size=(target_h, target_w),
                                   mode="bilinear", align_corners=False)
            scaled = self.scale_adapters[i](scaled)
            outputs[name] = scaled

        return outputs
