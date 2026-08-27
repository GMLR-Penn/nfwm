"""Reward/termination probe on the world model's encoder-output latent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class StateRewardTerminationHead(nn.Module):
    """Predict reward and termination from one current encoder-output latent.

    Vector states (LEWM/SMWM) use one probe input.  Token states (NFWM) use the
    exact same probe for patch and register tokens, followed only by a mean of
    token-wise scalar outputs.  No action or history is accepted by the API.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        if state.ndim not in {2, 3} or state.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected state (B,D) or (B,N,D) with D={self.input_dim}, "
                f"got {tuple(state.shape)}"
            )
        prediction = self.net(state.detach())
        if prediction.ndim == 3:
            prediction = prediction.mean(dim=1)
        return {
            "reward": prediction[..., 0],
            "termination_logit": prediction[..., 1],
        }

    def configuration(self) -> dict[str, Any]:
        return {
            "architecture": "state-only-reward-termination-probe-v1",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "token_reduction": "mean token-wise scalar predictions",
            "inputs": (
                "model.encode(current_observation)['emb']; no transformer-layer "
                "hook, no action, and no history"
            ),
        }


def load_state_reward_head(
    checkpoint: str | Path,
    *,
    device: torch.device,
    expected_model: str | None = None,
    expected_world_model_sha256: str | None = None,
) -> tuple[StateRewardTerminationHead, dict[str, Any]]:
    path = Path(checkpoint).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != "frozen-boxing-wm-state-reward-head-v1":
        raise ValueError(f"Unsupported state-head checkpoint schema: {path}")
    if expected_model is not None and payload["model_name"] != expected_model:
        raise ValueError(
            f"State head is for {payload['model_name']}, expected {expected_model}"
        )
    if (
        expected_world_model_sha256 is not None
        and payload["world_model_checkpoint_sha256"] != expected_world_model_sha256
    ):
        raise ValueError("State head was trained with a different world-model checkpoint")
    config = payload["head_config"]
    head = StateRewardTerminationHead(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
    )
    head.load_state_dict(payload["head_state_dict"], strict=True)
    return head.to(device).eval().requires_grad_(False), payload
