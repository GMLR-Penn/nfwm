"""Categorical actions and detached transition probes for Atari."""
import torch
from torch import nn


class DiscreteActionEncoder(nn.Module):
    def __init__(self, num_actions=18, emb_dim=192, action_emb_dim=32):
        super().__init__()
        self.num_actions = int(num_actions)
        self.embedding = nn.Embedding(self.num_actions, action_emb_dim)
        self.fuse = nn.Sequential(nn.LayerNorm(action_emb_dim),
                                  nn.Linear(action_emb_dim, 4 * emb_dim), nn.GELU(),
                                  nn.Linear(4 * emb_dim, emb_dim))

    def forward(self, x):
        ids = x.long()
        if torch.any((ids < 0) | (ids >= self.num_actions)):
            raise ValueError("Action outside the configured vocabulary")
        return self.fuse(self.embedding(ids))


class DetachedRewardTerminationHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
                                 nn.GELU(), nn.Linear(hidden_dim, 2))

    def forward(self, hidden):
        out = self.net(hidden.detach())
        return {"reward": out[..., 0], "termination_logit": out[..., 1]}


class DiscreteInverseModel(nn.Module):
    def __init__(self, embed_dim, num_actions=18, hidden_dim=256):
        super().__init__()
        self.num_actions = int(num_actions)
        self.net = nn.Sequential(nn.Linear(2 * embed_dim, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, self.num_actions))

    def forward(self, z_t, z_tp1):
        return self.net(torch.cat([z_t, z_tp1], dim=-1))
