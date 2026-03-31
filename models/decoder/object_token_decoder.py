"""
Object Token Decoder (Stage 4).

Replaces anchor-based RPN with a set of learnable object queries
processed through a Transformer decoder (similar to DETR / Mask2Former).

Each query predicts:
  - class logits (num_classes + 1)
  - bounding box (4-d)
  - instance mask logits (H×W)
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionEmbeddingSine(nn.Module):
    """Sine/cosine 2-D positional encoding for image feature maps."""

    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return pos encoding of same shape as x (B, 2*num_pos_feats, H, W)."""
        B, C, H, W = x.shape
        y_embed = torch.arange(H, dtype=torch.float32, device=x.device).unsqueeze(1).expand(H, W)
        x_embed = torch.arange(W, dtype=torch.float32, device=x.device).unsqueeze(0).expand(H, W)

        # Normalise
        y_embed = y_embed / (H + 1e-6) * 2 * math.pi
        x_embed = x_embed / (W + 1e-6) * 2 * math.pi

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed.unsqueeze(-1) / dim_t   # (H, W, num_pos_feats)
        pos_y = y_embed.unsqueeze(-1) / dim_t

        pos_x = torch.stack([pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()], dim=-1).flatten(-2)
        pos_y = torch.stack([pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()], dim=-1).flatten(-2)

        pos = torch.cat([pos_y, pos_x], dim=-1).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        return pos.expand(B, -1, -1, -1)


class TransformerDecoderLayer(nn.Module):
    """One Transformer decoder layer: self-attn → cross-attn → FFN."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,           # (B, N_q, D)
        memory: torch.Tensor,            # (B, N_k, D) — flattened feature map
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention on queries
        q2, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(queries + self.dropout1(q2))

        # Cross-attention: queries attend to memory (image features)
        q2, _ = self.cross_attn(queries, memory, memory,
                                key_padding_mask=memory_key_padding_mask)
        queries = self.norm2(queries + self.dropout2(q2))

        # FFN
        queries = self.norm3(queries + self.ffn(queries))
        return queries


class ObjectTokenDecoder(nn.Module):
    """
    DETR / Mask2Former-style object token decoder.

    Takes multi-scale features from the backbone/FPN and iteratively
    refines N learnable object queries through stacked decoder layers.

    Parameters
    ----------
    d_model : int
        Query / feature embedding dimension.
    nhead : int
        Transformer attention heads.
    num_layers : int
        Number of decoder layers.
    num_queries : int
        Number of learnable object queries.
    num_classes : int
        Number of semantic classes.
    dim_feedforward : int
        FFN hidden size.
    dropout : float
        Dropout probability.
    scales : list of str
        Which FPN scales to use (aggregated together).
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        num_queries: int = 100,
        num_classes: int = 5,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        scales: List[str] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.scales = scales or ["p3", "p4", "p5"]

        # Learnable object queries and their positional prior
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.query_pos = nn.Embedding(num_queries, d_model)

        # Input projection (in case backbone channels ≠ d_model)
        self.input_proj = nn.ModuleDict(
            {s: nn.Conv2d(d_model, d_model, 1) for s in self.scales}
        )

        # Positional encoding
        self.pos_enc = PositionEmbeddingSine(d_model // 2)

        # Decoder layers
        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)

    def _flatten_features(
        self, feats: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flatten multi-scale features into (B, N_all, D) memory."""
        flat_feats = []
        flat_pos = []
        for scale in self.scales:
            f = self.input_proj[scale](feats[scale])   # (B, D, H, W)
            pos = self.pos_enc(f)                       # (B, D, H, W)
            B, D, H, W = f.shape
            flat_feats.append(f.flatten(2).permute(0, 2, 1))   # (B, H*W, D)
            flat_pos.append(pos.flatten(2).permute(0, 2, 1))   # (B, H*W, D)

        memory = torch.cat(flat_feats, dim=1)           # (B, N_all, D)
        memory_pos = torch.cat(flat_pos, dim=1)         # (B, N_all, D)
        return memory, memory_pos

    def forward(
        self, feats: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Parameters
        ----------
        feats : dict of {scale: (B, D, H, W)}

        Returns
        -------
        query_out : (B, N_queries, D)
            Refined query embeddings for prediction heads.
        feats : dict — passed through unchanged for mask decoding.
        """
        B = next(iter(feats.values())).shape[0]
        device = next(iter(feats.values())).device

        # Initialise queries
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)   # (B, N, D)
        query_pos = self.query_pos.weight.unsqueeze(0).expand(B, -1, -1)   # (B, N, D)
        queries = queries + query_pos

        # Build memory from multi-scale features
        memory, _ = self._flatten_features(feats)

        # Iterative refinement
        for layer in self.layers:
            queries = layer(queries, memory)

        query_out = self.norm(queries)   # (B, N_queries, D)
        return query_out, feats
