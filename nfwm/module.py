import torch
from torch import nn


class Embedder(nn.Module):
    """Encode frame-skipped actions into the model embedding dimension."""

    def __init__(
        self,
        input_dim: int = 10,
        smoothed_dim: int = 10,
        emb_dim: int = 192,
        mlp_scale: int = 4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.embed(x)


class DiscreteActionEncoder(nn.Module):
    """Encode one categorical environment action per stored transition."""

    def __init__(
        self,
        num_actions: int = 18,
        emb_dim: int = 192,
        action_emb_dim: int = 32,
    ):
        super().__init__()
        self.num_actions = int(num_actions)
        self.embedding = nn.Embedding(self.num_actions, action_emb_dim)
        self.fuse = nn.Sequential(
            nn.LayerNorm(action_emb_dim),
            nn.Linear(action_emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        action_ids = x.long()
        if torch.any((action_ids < 0) | (action_ids >= self.num_actions)):
            raise ValueError("Discrete action id is outside the configured vocabulary")
        return self.fuse(self.embedding(action_ids))
