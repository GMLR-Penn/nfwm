"""Shared baseline transformer with the SMWM inverse head."""

import torch
from torch import nn
from .lewm_module import Embedder, MLP, SIGReg, ARPredictor as _ARPredictor


class ARPredictor(_ARPredictor):
    def __init__(self, num_frames, **kwargs):
        super().__init__(num_frames=num_frames, **kwargs)
        self.num_frames = int(num_frames)


class InverseModel(nn.Module):
    """Predicts action from consecutive latent embeddings: (z_t, z_{t+1}) -> a_t"""

    def __init__(self, embed_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t, z_tp1):
        """
        z_t:   (B, D) or (B, T, D)
        z_tp1: (B, D) or (B, T, D)
        Returns: predicted action, same leading dims
        """
        return self.net(torch.cat([z_t, z_tp1], dim=-1))
