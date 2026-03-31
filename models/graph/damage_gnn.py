"""
Graph Neural Network Damage Refinement (Stage 5).

Uses GAT / GCN to refine per-instance damage severity and submerged
area predictions by aggregating information from spatially nearby instances.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class DamageGNN(nn.Module):
    """
    Graph Attention Network that refines instance-level flood attributes.

    Node features: concatenation of [query_embedding, damage_pred, subm_pred, acc_pred]
    Output: residual delta applied to raw damage, submerged, and accessibility predictions.

    Parameters
    ----------
    in_channels : int
        Input feature dimension per node.
    hidden_dim : int
        GNN hidden layer width.
    num_layers : int
        Number of GNN message-passing layers.
    gnn_type : str
        "GAT" | "GCN" | "SAGE"
    heads : int
        Attention heads (only for GAT).
    dropout : float
    """

    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        gnn_type: str = "GAT",
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projection: query embedding (D) + 3 scalar attrs → hidden_dim
        self.input_proj = nn.Linear(in_channels + 3, hidden_dim)

        # GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_ch = hidden_dim if i == 0 else (hidden_dim * heads if gnn_type == "GAT" else hidden_dim)
            if gnn_type == "GAT":
                self.convs.append(
                    GATConv(in_ch, hidden_dim, heads=heads, dropout=dropout, concat=(i < num_layers - 1))
                )
                out_ch = hidden_dim * heads if i < num_layers - 1 else hidden_dim
            elif gnn_type == "GCN":
                self.convs.append(GCNConv(in_ch if i == 0 else hidden_dim, hidden_dim))
                out_ch = hidden_dim
            else:  # SAGE
                self.convs.append(SAGEConv(in_ch if i == 0 else hidden_dim, hidden_dim))
                out_ch = hidden_dim

            self.norms.append(nn.LayerNorm(out_ch))

        final_dim = hidden_dim

        # Output heads: predict residual corrections
        self.damage_head = nn.Linear(final_dim, 4)          # 4-class delta logits
        self.submerged_head = nn.Linear(final_dim, 1)        # delta in [−1, 1]
        self.accessibility_head = nn.Linear(final_dim, 1)   # delta in [−1, 1]

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.input_proj.weight)
        for head in [self.damage_head, self.submerged_head, self.accessibility_head]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        graph: Data,
        damage_raw: torch.Tensor,      # (N, 4) raw class logits
        submerged_raw: torch.Tensor,   # (N, 1)
        access_raw: torch.Tensor,      # (N, 1)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        graph : PyG Data with .x (N, D), .edge_index (2, E)
        damage_raw : raw logits from damage head
        submerged_raw : raw predictions from submerged head
        access_raw : raw predictions from accessibility head

        Returns
        -------
        damage_refined  : (N, 4)  refined logits
        submerged_ref   : (N, 1)  refined prediction
        access_ref      : (N, 1)  refined prediction
        """
        x_node = graph.x                  # (N, D)
        edge_index = graph.edge_index     # (2, E)

        # Augment node features with current predictions
        d_probs = F.softmax(damage_raw, dim=-1)   # (N, 4) → (N, 4) probabilities
        d_scalar = d_probs.argmax(-1, keepdim=True).float() / 3.0
        node_in = torch.cat([x_node, d_scalar, submerged_raw, access_raw], dim=-1)  # (N, D+3)
        h = F.relu(self.input_proj(node_in))

        # GNN forward passes
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            h = self.norms[i](h)
            if i < self.num_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)

        # Residual corrections
        damage_delta = self.damage_head(h)        # (N, 4)
        subm_delta = self.submerged_head(h).tanh() * 0.3   # small correction
        acc_delta = self.accessibility_head(h).tanh() * 0.3

        damage_refined = damage_raw + damage_delta
        submerged_ref = (submerged_raw + subm_delta).clamp(0, 1)
        access_ref = (access_raw + acc_delta).clamp(0, 1)

        return damage_refined, submerged_ref, access_ref
