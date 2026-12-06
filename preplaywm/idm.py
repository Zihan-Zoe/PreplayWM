"""Lightweight post-hoc Cycle-Consistent BlockLatentIDM (MIT License)."""
from __future__ import annotations
import torch
import torch.nn as nn


class BlockLatentIDM(nn.Module):
    """Deterministic latent inverse dynamics model: (z_t, z_{t+1}) -> normalized macro-action block.
    Takes [z_t, z_{t+1}, z_{t+1} - z_t] for sharp directional action inversion."""

    def __init__(self, latent_dim: int = 192, action_block_dim: int = 10, hidden: int = 384, dropout: float = 0.05):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_block_dim = int(action_block_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, action_block_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next, z_next - z_t], dim=-1))
