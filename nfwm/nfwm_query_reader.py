"""Register-free NFWM with a query reader used exclusively by inverse dynamics."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from nfwm import NFWM, InverseDynamicsHead, MaskedBlock


class InverseDynamicsProbe(nn.Module):
    """Read each frame independently with learned self-attention queries."""

    def __init__(self, num_tokens: int, dim: int, num_queries: int = 8,
                 depth: int = 2, heads: int = 3, dim_head: int = 64,
                 mlp_dim: int = 768, dropout: float = 0.0):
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
        self.blocks = nn.ModuleList([
            MaskedBlock(dim, heads=heads, dim_head=dim_head,
                        mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim < 2 or tokens.shape[-2:] != (self.num_tokens, self.dim):
            raise ValueError(f"Expected (..., {self.num_tokens}, {self.dim}), got {tokens.shape}")
        leading = tokens.shape[:-2]
        x = tokens.reshape(-1, self.num_tokens, self.dim) + self.slot_embedding
        x = torch.cat((x, self.query.expand(x.shape[0], -1, -1)), dim=1)
        for block in self.blocks:
            x = block(x)
        return x[:, self.num_tokens:].flatten(1).reshape(*leading, self.output_dim)


class NFWMQueryReader(NFWM):
    """Keep auxiliary queries outside the invertible state and dynamics predictor."""

    def __init__(self, encoder: nn.Module, predictor: nn.Module,
                 action_encoder: nn.Module, reader_num_queries: int = 8,
                 reader_depth: int = 2, reader_heads: int = 3,
                 reader_dim_head: int = 64, reader_mlp_dim: int = 768,
                 reader_dropout: float = 0.0, **kwargs):
        if encoder.num_register_tokens or predictor.num_register_tokens:
            raise ValueError("Query-reader NFWM requires a register-free flow and predictor")
        if encoder.num_patches != predictor.num_patches:
            raise ValueError("Flow encoder and predictor must have the same state token count")
        self.reader_config = (reader_num_queries, reader_depth, reader_heads,
                              reader_dim_head, reader_mlp_dim, reader_dropout)
        super().__init__(encoder=encoder, predictor=predictor,
                         action_encoder=action_encoder, **kwargs)

    def _build_inverse_dynamics_head(self, hidden_dim, action_dim, dropout):
        self.inverse_reader = InverseDynamicsProbe(
            self.encoder.num_patches, self.encoder.patch_dim, *self.reader_config)
        return InverseDynamicsHead(input_dim=self.inverse_reader.output_dim,
                                   hidden_dim=hidden_dim, output_dim=action_dim,
                                   dropout=dropout)

    def _inverse_dynamics_readout(self, u: torch.Tensor) -> torch.Tensor:
        # No detach: the auxiliary loss also shapes the original flow latents.
        q = self.inverse_reader(u.float())
        return F.layer_norm(q.float(), q.shape[-1:])
