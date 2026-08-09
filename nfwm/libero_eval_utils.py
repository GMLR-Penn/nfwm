from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F


def action_statistics(path: Path):
    with h5py.File(path, "r") as source:
        action = np.asarray(source["action"][:], dtype=np.float32)
    action = action[np.isfinite(action).all(axis=1)]
    mean = action.mean(axis=0)
    std = np.where(action.std(axis=0) < 1e-6, 1.0, action.std(axis=0))
    return mean, std, action.min(axis=0), action.max(axis=0)


def action_for_environment(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape == (7,):
        return action
    if action.shape == (4,):
        return np.asarray(
            [action[0], action[1], action[2], 0.0, 0.0, 0.0, action[3]],
            dtype=np.float32,
        )
    raise ValueError(f"Expected a 7D action or legacy 4D action, got {action.shape}")


def preprocess_image(image: np.ndarray, size: int, device: torch.device):
    value = torch.from_numpy(np.asarray(image).copy()).float()
    if value.ndim != 3:
        raise ValueError(f"Expected one image, got {value.shape}")
    if value.shape[-1] in (1, 3):
        value = value.permute(2, 0, 1)
    elif value.shape[0] not in (1, 3):
        raise ValueError(f"Cannot infer channels from {value.shape}")
    return F.interpolate(
        value.div_(255.0).unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).to(device)


def display_frame(image: np.ndarray, size: int) -> np.ndarray:
    value = np.asarray(image)
    if value.dtype != np.uint8:
        value = np.clip(value, 0, 255).astype(np.uint8)
    return cv2.resize(value[::-1], (size, size), interpolation=cv2.INTER_AREA)


def display_model_frame(image: torch.Tensor, size: int) -> np.ndarray:
    value = image.detach().float().cpu().clamp(0.0, 1.0)
    value = value.permute(1, 2, 0).mul(255.0).round().byte().numpy()
    return cv2.resize(value[::-1], (size, size), interpolation=cv2.INTER_NEAREST)


def annotate(image: np.ndarray, text: str) -> np.ndarray:
    value = image.copy()
    cv2.rectangle(value, (0, 0), (value.shape[1], 30), (0, 0, 0), thickness=-1)
    cv2.putText(
        value,
        text,
        (7, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return value


class ClampedCostModel(torch.nn.Module):
    def __init__(self, model, low: torch.Tensor, high: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("low", low.reshape(1, 1, 1, -1))
        self.register_buffer("high", high.reshape(1, 1, 1, -1))

    def get_cost(self, info_dict: dict, candidates: torch.Tensor):
        return self.model.get_cost(info_dict, candidates.clamp(self.low, self.high))


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError):
        generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


@torch.inference_mode()
def imagine_plan(model, current: torch.Tensor, normalized_plan: torch.Tensor):
    info = {"pixels": current.unsqueeze(1).unsqueeze(1)}
    actions = normalized_plan.unsqueeze(0).unsqueeze(0)
    result = model.rollout(info, actions, history_size=3, force_noise=False)
    latent = result["predicted_emb"][0, 0, 1 : normalized_plan.size(0) + 1]
    return model.encoder.reverse(latent).clamp(0.0, 1.0)
