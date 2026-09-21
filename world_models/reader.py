"""Learned-query inverse-dynamics readout."""

import torch
from torch import nn
from .flow import MaskedBlock


class InverseDynamicsProbe(nn.Module):
    """Read each frame independently with eight learned self-attention queries."""

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        num_queries: int = 8,
        depth: int = 2,
        heads: int = 3,
        dim_head: int = 64,
        mlp_dim: int = 768,
        dropout: float = 0.0,
    ):
        super().__init__()
        if min(num_tokens, dim, num_queries, depth) <= 0:
            raise ValueError("Token counts, width and depth must be positive")
        self.num_tokens = int(num_tokens)
        self.dim = int(dim)
        self.num_queries = int(num_queries)
        self.output_dim = self.num_queries * self.dim
        self.slot_embedding = nn.Parameter(torch.empty(self.num_tokens, self.dim))
        self.query = nn.Parameter(torch.empty(1, self.num_queries, self.dim))
        nn.init.normal_(self.slot_embedding, std=0.02)
        nn.init.normal_(self.query, std=0.02)
        self.blocks = nn.ModuleList(
            [
                MaskedBlock(
                    dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim < 2 or tokens.shape[-2:] != (self.num_tokens, self.dim):
            raise ValueError(
                f"Expected (..., {self.num_tokens}, {self.dim}), got {tokens.shape}"
            )
        leading = tokens.shape[:-2]
        x = tokens.reshape(-1, self.num_tokens, self.dim) + self.slot_embedding
        x = torch.cat((x, self.query.expand(x.shape[0], -1, -1)), dim=1)
        for block in self.blocks:
            x = block(x)
        return x[:, self.num_tokens :].flatten(1).reshape(*leading, self.output_dim)
