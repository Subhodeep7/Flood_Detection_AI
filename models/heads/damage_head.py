"""Multi-task prediction heads (Stage 6)."""

import torch
import torch.nn as nn


class DamageHead(nn.Module):
    """
    Damage severity classification head.

    Maps per-instance query embeddings → 4-class logits (severity 0–3).

    Parameters
    ----------
    in_dim : int
        Input embedding dimension.
    hidden_dim : int
        Hidden layer width.
    num_classes : int
        Number of severity levels (default 4: 0,1,2,3).
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128, num_classes: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, N, D) or (N, D)

        Returns
        -------
        logits : same leading dims + num_classes
        """
        return self.mlp(x)


class SubmergedHead(nn.Module):
    """
    Submerged area percentage regression head (output in [0, 1]).

    Parameters
    ----------
    in_dim : int
    hidden_dim : int
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns
        -------
        pred : (B, N, 1) or (N, 1) — submerged area fraction
        """
        return self.mlp(x)


class AccessibilityHead(nn.Module):
    """
    Road accessibility score regression head (output in [0, 1]).

    Parameters
    ----------
    in_dim : int
    hidden_dim : int
    """

    def __init__(self, in_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns
        -------
        pred : (B, N, 1) or (N, 1) — road accessibility score
        """
        return self.mlp(x)
