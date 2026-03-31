"""
Graph Builder (Stage 5).

Converts detected instances (bounding boxes + features) into a
spatial proximity graph for the GNN damage refinement module.
"""

from typing import List, Optional, Tuple

import torch
from torch_geometric.data import Data, Batch


def build_proximity_graph(
    boxes: torch.Tensor,          # (N, 4) — cx, cy, w, h (normalised or pixel)
    node_features: torch.Tensor,  # (N, D)
    proximity_thresh: float = 64.0,
    fully_connected: bool = False,
) -> Data:
    """
    Build a PyG Data object from detected instances.

    An edge is added between instances i and j when their centre-to-centre
    Euclidean distance is below ``proximity_thresh`` pixels.

    Parameters
    ----------
    boxes : (N, 4) — [cx, cy, w, h]
    node_features : (N, D)
    proximity_thresh : float
        Maximum inter-centre distance (pixels) for adding an edge.
    fully_connected : bool
        If True, connect every pair (ignores proximity_thresh). Useful
        for small graphs (< 10 nodes).

    Returns
    -------
    torch_geometric.data.Data with:
      x          : (N, D)  node features
      edge_index : (2, E)  directed edges
      edge_attr  : (E, 1)  normalised distance attribute
      boxes      : (N, 4)
    """
    N = boxes.shape[0]
    if N == 0:
        return Data(
            x=node_features,
            edge_index=torch.zeros(2, 0, dtype=torch.long, device=boxes.device),
            edge_attr=torch.zeros(0, 1, device=boxes.device),
            boxes=boxes,
        )

    centres = boxes[:, :2]  # (N, 2) — cx, cy

    # Pairwise distances
    diff = centres.unsqueeze(0) - centres.unsqueeze(1)   # (N, N, 2)
    dist = diff.norm(dim=-1)                              # (N, N)

    if fully_connected or N <= 2:
        mask = torch.ones(N, N, dtype=torch.bool, device=boxes.device)
    else:
        mask = dist < proximity_thresh

    # Remove self-loops
    mask.fill_diagonal_(False)

    src, dst = mask.nonzero(as_tuple=True)
    edge_index = torch.stack([src, dst], dim=0)          # (2, E)

    # Edge attributes: normalised distance
    edge_dist = dist[src, dst].unsqueeze(-1)             # (E, 1)
    if edge_dist.numel() > 0:
        edge_attr = edge_dist / (edge_dist.max() + 1e-6)
    else:
        edge_attr = edge_dist

    return Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        boxes=boxes,
    )


def batch_graphs(graphs: List[Data]) -> Batch:
    """Batch a list of Data objects into a PyG Batch for mini-batch GNN."""
    return Batch.from_data_list(graphs)
