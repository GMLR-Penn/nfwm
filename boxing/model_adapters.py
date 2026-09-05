"""Checkpoint loading and frozen-latent adapters for Boxing models."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _prepare_model_directory(path: Path) -> None:
    """Expose a model snapshot that uses local, script-style imports."""
    os.chdir(path)
    model_path = str(path)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)


def _plain_state_dict(checkpoint: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint does not contain a state dict: {checkpoint}")
    return {key.removeprefix("model."): value for key, value in payload.items()}


def load_lewm(checkpoint: Path, device: torch.device):
    model_root = REPO_ROOT / "models" / "lewm"
    _prepare_model_directory(model_root)
    import hydra

    config_path = checkpoint.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)
    model = hydra.utils.instantiate(cfg.model)
    model.load_state_dict(_plain_state_dict(checkpoint), strict=True)
    return model.to(device).eval(), {
        "config": str(config_path),
        "image_preprocess": "imagenet",
    }


def load_smwm(checkpoint: Path, device: torch.device):
    model_root = REPO_ROOT / "models" / "smwm"
    _prepare_model_directory(model_root)
    import stable_pretraining as spt
    from jepa import JEPA
    from module import ARPredictor, DiscreteActionEncoder, DiscreteInverseModel, MLP

    run_dir = checkpoint.parent.parent
    config_path = run_dir / "config.yaml"
    cfg = OmegaConf.load(config_path)
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=int(cfg.patch_size),
        image_size=int(cfg.img_size),
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = int(encoder.config.hidden_size)
    embed_dim = int(cfg.wm.get("embed_dim", hidden_dim))
    model = JEPA(
        encoder=encoder,
        predictor=ARPredictor(
            num_frames=int(cfg.wm.history_size),
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        ),
        action_encoder=DiscreteActionEncoder(
            num_actions=int(cfg.data.num_actions), emb_dim=embed_dim
        ),
        projector=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        inverse_model=DiscreteInverseModel(
            embed_dim=embed_dim,
            num_actions=int(cfg.data.num_actions),
            hidden_dim=int(cfg.inverse.get("hidden_dim", 256)),
        ),
        encoder_auxiliary_hidden_dim=cfg.wm.get(
            "encoder_auxiliary_hidden_dim", None
        ),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {
        key[len("model.") :]: value
        for key, value in payload["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    del payload
    return model.to(device).eval(), {
        "config": str(config_path),
        "image_preprocess": "internal_imagenet",
    }


def load_nfwm(checkpoint: Path, device: torch.device):
    model_root = REPO_ROOT / "nfwm"
    _prepare_model_directory(model_root)
    from checkpoint import _build_model

    config_path = checkpoint.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)
    state = _plain_state_dict(checkpoint)

    # Early Boxing runs saved the probe weights before the resolved config began
    # recording its hidden size. Infer only that omitted constructor argument.
    auxiliary_weight = state.get("predictor.auxiliary_head.net.1.weight")
    if (
        auxiliary_weight is not None
        and "auxiliary_hidden_dim" not in cfg.model.predictor
    ):
        OmegaConf.update(
            cfg,
            "model.predictor.auxiliary_hidden_dim",
            int(auxiliary_weight.shape[0]),
            force_add=True,
        )

    model = _build_model(cfg)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.rollout_sample_prior = True
    model.rollout_sample_register_tokens = True
    model.rollout_prior_noise_scale = 1.0
    model.eval_register_noise = False
    generator_device = "cuda" if device.type == "cuda" else "cpu"
    model.rollout_prior_generator = torch.Generator(device=generator_device)
    return model, {
        "config": str(config_path),
        "image_preprocess": "unit_interval",
        "rollout_sample_prior": True,
        "rollout_sample_register_tokens": True,
        "rollout_prior_noise_scale": 1.0,
        "eval_register_noise": False,
    }


def load_model(model_name: str, checkpoint: Path, device: torch.device):
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    original_directory = Path.cwd()
    try:
        if model_name == "lewm":
            return load_lewm(checkpoint, device)
        if model_name == "smwm":
            return load_smwm(checkpoint, device)
        if model_name == "nfwm":
            return load_nfwm(checkpoint, device)
        raise ValueError(f"Unsupported model: {model_name}")
    finally:
        # The legacy snapshot imports need a temporary cwd, but user-supplied
        # relative dataset/output paths must retain their original meaning.
        os.chdir(original_directory)


class FrozenWorldModel:
    """Uniform frozen encoder access for NFWM, LeWM, and SMWM."""

    def __init__(
        self,
        model_name: str,
        model: torch.nn.Module,
        device: torch.device,
    ) -> None:
        self.model_name = model_name
        self.model = model
        self.device = device

    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def preprocess(self, observations: np.ndarray) -> torch.Tensor:
        pixels = torch.from_numpy(observations).permute(0, 3, 1, 2).contiguous()
        if self.model_name == "smwm":
            return pixels.to(self.device, non_blocking=True)
        pixels = pixels.to(self.device, non_blocking=True).float().div_(255.0)
        if self.model_name == "lewm":
            mean = IMAGENET_MEAN.to(device=self.device, dtype=pixels.dtype)
            std = IMAGENET_STD.to(device=self.device, dtype=pixels.dtype)
            pixels = (pixels - mean) / std
        return pixels

    @staticmethod
    def _regular_tensor(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().float().clone()

    def encode_frames(self, observations: np.ndarray) -> list[torch.Tensor]:
        if observations.ndim != 5:
            raise ValueError(
                f"Expected observations (B,T,H,W,C), got {observations.shape}"
            )
        batch_size, time_size = observations.shape[:2]
        flat = observations.reshape(batch_size * time_size, *observations.shape[2:])
        pixels = self.preprocess(flat).reshape(
            batch_size, time_size, 3, observations.shape[2], observations.shape[3]
        )
        with torch.inference_mode(), self._autocast():
            if self.model_name == "nfwm":
                output = self.model.encode({"pixels": pixels}, force_noise=False)
            else:
                output = self.model.encode({"pixels": pixels})
            states = output["emb"]
        states = self._regular_tensor(states)
        return [states[:, index] for index in range(time_size)]


def state_head_predictions(
    head: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    predicted_states: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Apply a state head independently to each supplied latent (including z[t])."""
    if predicted_states.ndim == 4:
        batch_shape = predicted_states.shape[:3]
        flat_states = predicted_states.reshape(-1, predicted_states.shape[-1])
    elif predicted_states.ndim == 5:
        batch_shape = predicted_states.shape[:3]
        flat_states = predicted_states.reshape(
            -1, predicted_states.shape[-2], predicted_states.shape[-1]
        )
    else:
        raise ValueError(
            "Expected vector rollout states (B,S,T,D) or token rollout states "
            f"(B,S,T,N,D), got {tuple(predicted_states.shape)}"
        )
    prediction = head(flat_states)
    return {
        key: value.reshape(*batch_shape) for key, value in prediction.items()
    }


def current_rollout_states(rollout_states: torch.Tensor, horizon: int) -> torch.Tensor:
    """Select z[0:H] from a one-frame rollout containing z[0:H+1]."""
    if horizon < 1 or rollout_states.ndim not in {4, 5}:
        raise ValueError("Expected positive horizon and vector/token rollout states")
    if rollout_states.shape[2] != horizon + 1:
        raise ValueError("One-frame rollout must include the initial and H future states")
    return rollout_states[:, :, :-1]
