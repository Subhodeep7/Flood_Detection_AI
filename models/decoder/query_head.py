"""
Query Head (Stage 4).

Per-query prediction head that takes refined query embeddings from the
ObjectTokenDecoder and produces class logits, bounding boxes, and
instance mask logits for each query.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryHead(nn.Module):
    """
    Predicts class / bbox / mask from decoder query embeddings.

    Class head   : linear → (num_classes + 1)  [+1 for background]
    Bbox head    : MLP → 4 (cx, cy, w, h) in [0,1] range via sigmoid
    Mask head    : dot-product between query embed and FPN feature map
                   followed by up-sampling and sigmoid

    Parameters
    ----------
    d_model : int
        Query embedding dimension.
    num_classes : int
        Semantic class count (background not included here; +1 added internally).
    hidden_dim : int
        Hidden size in bbox MLP.
    mask_out_stride : int
        Stride of the FPN scale used for mask projection (e.g. 4 → P2, 8 → P3).
    mask_scale : str
        Which FPN scale to use for mask decoding.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_classes: int = 5,
        hidden_dim: int = 256,
        mask_scale: str = "p3",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.mask_scale = mask_scale

        # Class head
        self.class_head = nn.Linear(d_model, num_classes + 1)

        # Bounding-box MLP (3 layers)
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 4),
        )

        # Mask: project query to same dim as FPN for dot-product decoding
        self.mask_proj = nn.Linear(d_model, d_model)
        self.mask_out_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, 1, 1),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.class_head.bias, 0)
        for m in [self.bbox_head[0], self.bbox_head[2], self.bbox_head[4]]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(
        self,
        query_out: torch.Tensor,                  # (B, N_q, D)
        feats: Dict[str, torch.Tensor],           # FPN feature maps
    ) -> Dict[str, torch.Tensor]:
        """
        Returns
        -------
        dict with keys:
          "class_logits"  : (B, N_q, num_classes+1)
          "bbox_pred"     : (B, N_q, 4) — sigmoid normalised cx,cy,w,h
          "mask_logits"   : (B, N_q, H_p, W_p) — logits at FPN scale
        """
        B, N, D = query_out.shape

        # --- Class ---
        class_logits = self.class_head(query_out)              # (B, N, C+1)

        # --- Bounding box ---
        bbox_pred = self.bbox_head(query_out).sigmoid()        # (B, N, 4)

        # --- Mask ---
        feat_map = feats[self.mask_scale]                      # (B, D, H, W)
        _, _, H, W = feat_map.shape

        # Project query: (B, N, D) → (B, N, D)
        mask_q = self.mask_proj(query_out)                     # (B, N, D)

        # Dot-product attention over spatial positions
        # feat_map: (B, D, H*W) → (B, H*W, D)
        feat_flat = feat_map.flatten(2).permute(0, 2, 1)      # (B, HW, D)

        # attn: (B, N, HW)
        attn = torch.bmm(mask_q, feat_flat.permute(0, 2, 1)) / (D ** 0.5)
        attn = attn.reshape(B * N, 1, H, W)                   # per-query map

        # Small conv to refine the attention map → mask logit
        # Expand feat_map over N queries
        feat_exp = feat_map.unsqueeze(1).expand(B, N, D, H, W).reshape(B * N, D, H, W)
        mask_feat = feat_exp * attn.expand_as(feat_exp)
        mask_logits_flat = self.mask_out_conv(mask_feat)       # (B*N, 1, H, W)
        mask_logits = mask_logits_flat.reshape(B, N, H, W)    # (B, N, H, W)

        return {
            "class_logits": class_logits,
            "bbox_pred": bbox_pred,
            "mask_logits": mask_logits,
        }
