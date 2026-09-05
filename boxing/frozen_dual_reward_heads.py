"""Utilities for post-hoc reward heads attached to a frozen world model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


SCHEMA_VERSION = "frozen-boxing-world-model-dual-reward-heads-v1"


def reward_heads(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Return the integrated encoder and predictor heads in a uniform order."""
    encoder_head = getattr(model, "encoder_auxiliary_head", None)
    predictor = getattr(model, "predictor", None)
    predictor_head = getattr(predictor, "auxiliary_head", None)
    if encoder_head is None or predictor_head is None:
        raise ValueError(
            "World model must expose encoder_auxiliary_head and "
            "predictor.auxiliary_head"
        )
    return encoder_head, predictor_head


def reset_reward_heads(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Reinitialize both probes while leaving every world-model weight untouched."""
    heads = reward_heads(model)
    for head in heads:
        for module in head.modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                reset()
    return heads


def load_frozen_dual_reward_heads(
    path: Path,
    *,
    model: torch.nn.Module,
    expected_model: str,
    expected_world_model_sha256: str,
) -> dict[str, Any]:
    """Overlay separately trained probes onto an already loaded world model."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported dual reward-head checkpoint: {path}")
    if payload.get("model_name") != expected_model:
        raise ValueError(
            f"Reward heads are for {payload.get('model_name')}, expected {expected_model}"
        )
    if payload.get("world_model_checkpoint_sha256") != expected_world_model_sha256:
        raise ValueError("Reward heads belong to a different world-model checkpoint")
    if payload.get("encoder_input_contract") != "z[t] only; no action and no z[t+1]":
        raise ValueError("Encoder reward checkpoint does not use the z[t]-only contract")

    encoder_head, predictor_head = reward_heads(model)
    encoder_head.load_state_dict(payload["encoder_head_state_dict"], strict=True)
    predictor_head.load_state_dict(payload["predictor_head_state_dict"], strict=True)
    return payload
