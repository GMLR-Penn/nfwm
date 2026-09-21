"""Construct models from YAML and load tensor-only checkpoint bundles."""

from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def build(config):
    return instantiate(OmegaConf.create(config["architecture"]))


def compatible_state(state, target):
    """Translate ViT module names across the two pinned runtime versions."""
    mapping = [
        ("attention.q_proj.", "attention.attention.query."),
        ("attention.k_proj.", "attention.attention.key."),
        ("attention.v_proj.", "attention.attention.value."),
        ("attention.o_proj.", "attention.output.dense."),
        ("mlp.fc1.", "intermediate.dense."),
        ("mlp.fc2.", "output.dense."),
    ]
    result = {}
    for name, value in state.items():
        translated = name
        if name not in target and name.startswith("encoder.layers."):
            translated = name.replace("encoder.layers.", "encoder.encoder.layer.")
            for new, old in mapping:
                translated = translated.replace(new, old)
        elif name not in target and name.startswith("encoder.encoder.layer."):
            translated = name.replace("encoder.encoder.layer.", "encoder.layers.")
            for new, old in mapping:
                translated = translated.replace(old, new)
        if translated in result:
            raise ValueError(
                f"Duplicate checkpoint key after translation: {translated}"
            )
        result[translated] = value
    return result


def load(path, device="cpu"):
    bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
    if bundle.get("format_version") != 1:
        raise ValueError("Expected an NFWM release checkpoint bundle")
    model = build(bundle["config"])
    model.load_state_dict(
        compatible_state(bundle["state_dict"], model.state_dict()), strict=True
    )
    return model.to(device).eval(), bundle
