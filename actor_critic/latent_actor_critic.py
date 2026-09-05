"""Attention-based actor--critic operating on frozen world-model latents."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class QueryCrossAttentionBlock(nn.Module):
    """Update a small set of learned queries from a fixed latent token set."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.source_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        normalized_source = self.source_norm(source)
        update = self.attention(
            self.query_norm(queries),
            normalized_source,
            normalized_source,
            need_weights=False,
        )[0]
        queries = queries + update
        return queries + self.mlp(self.mlp_norm(queries))


class LatentActorCritic(nn.Module):
    """Categorical actor and scalar critic over one-to-three latent states.

    The module never averages latent tokens. Two learned queries independently
    extract policy and value features with cross-attention. NFWM patch and
    register tokens are intentionally passed through the exact same path.
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int = 18,
        context_size: int = 3,
        hidden_dim: int = 256,
        depth: int = 2,
        heads: int = 8,
        mlp_dim: int = 1024,
        action_embedding_dim: int = 32,
        max_state_tokens: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if context_size < 1:
            raise ValueError("context_size must be positive")
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.context_size = int(context_size)
        self.hidden_dim = int(hidden_dim)
        self.max_state_tokens = int(max_state_tokens)

        self.state_projection = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
        )
        self.action_embedding = nn.Embedding(num_actions, action_embedding_dim)
        self.action_projection = nn.Sequential(
            nn.LayerNorm(action_embedding_dim),
            nn.Linear(action_embedding_dim, hidden_dim),
            nn.GELU(),
        )
        self.token_position = nn.Embedding(max_state_tokens, hidden_dim)
        self.time_position = nn.Embedding(context_size, hidden_dim)
        self.source_type = nn.Embedding(2, hidden_dim)
        self.queries = nn.Parameter(torch.empty(1, 2, hidden_dim))
        self.blocks = nn.ModuleList(
            [
                QueryCrossAttentionBlock(hidden_dim, heads, mlp_dim, dropout)
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.actor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.critic_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.token_position.weight, std=0.02)
        nn.init.normal_(self.time_position.weight, std=0.02)
        nn.init.normal_(self.source_type.weight, std=0.02)
        nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_head[-1].bias)
        nn.init.orthogonal_(self.critic_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic_head[-1].bias)

    @staticmethod
    def _as_tokens(state: torch.Tensor) -> torch.Tensor:
        if state.ndim == 2:
            return state.unsqueeze(1)
        if state.ndim == 3:
            return state
        raise ValueError(f"Expected state (B,D) or (B,N,D), got {tuple(state.shape)}")

    def _source_tokens(
        self,
        state_history: Sequence[torch.Tensor],
        action_history: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if not 1 <= len(state_history) <= self.context_size:
            raise ValueError(
                f"Expected 1..{self.context_size} states, got {len(state_history)}"
            )
        if len(action_history) != len(state_history) - 1:
            raise ValueError(
                "action_history must contain the transitions between state_history entries"
            )

        batch_size = state_history[0].shape[0]
        first_time = self.context_size - len(state_history)
        source_parts: list[torch.Tensor] = []
        state_type = self.source_type.weight[0].view(1, 1, -1)
        action_type = self.source_type.weight[1].view(1, 1, -1)

        for index, state in enumerate(state_history):
            state = self._as_tokens(state)
            if state.shape[0] != batch_size or state.shape[-1] != self.state_dim:
                raise ValueError("All latent states must share batch size and feature dimension")
            num_tokens = state.shape[1]
            if num_tokens > self.max_state_tokens:
                raise ValueError(
                    f"State has {num_tokens} tokens, max_state_tokens={self.max_state_tokens}"
                )
            time_index = first_time + index
            positions = torch.arange(num_tokens, device=state.device)
            projected = self.state_projection(state)
            projected = (
                projected
                + self.token_position(positions).unsqueeze(0)
                + self.time_position.weight[time_index].view(1, 1, -1)
                + state_type
            )
            source_parts.append(projected)

            if index < len(action_history):
                action = action_history[index]
                if action.shape != (batch_size,):
                    raise ValueError(
                        f"Expected action shape {(batch_size,)}, got {tuple(action.shape)}"
                    )
                action_token = self.action_projection(self.action_embedding(action.long()))
                action_token = (
                    action_token.unsqueeze(1)
                    + self.time_position.weight[time_index].view(1, 1, -1)
                    + action_type
                )
                source_parts.append(action_token)

        return torch.cat(source_parts, dim=1)

    def forward(
        self,
        state_history: Sequence[torch.Tensor],
        action_history: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source = self._source_tokens(state_history, action_history)
        queries = self.queries.expand(source.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, source)
        queries = self.final_norm(queries)
        logits = self.actor_head(queries[:, 0])
        value = self.critic_head(queries[:, 1]).squeeze(-1)
        return logits, value
