"""Frozen-latent adapters using the canonical world_models package."""
import torch
from world_models.loading import load

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(model_name, checkpoint, device):
    model, bundle = load(checkpoint, device)
    if (bundle["config"]["task"], bundle["config"]["model"]) != ("boxing", model_name):
        raise ValueError("Boxing checkpoint task/model mismatch")
    if model_name == "nfwm":
        model.rollout_prior_generator = torch.Generator(device=device)
    return model, {"config": bundle["config"], "format_version": 1}
