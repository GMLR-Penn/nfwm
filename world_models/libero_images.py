"""LIBERO evaluation image convention."""

import numpy as np
import torch
from torch.nn import functional as F


def preprocess_image(
    image: np.ndarray, size: int, device: torch.device
) -> torch.Tensor:
    value = torch.from_numpy(np.asarray(image).copy()).float()
    if value.ndim != 3:
        raise ValueError(f"Expected one image, got {value.shape}")
    if value.shape[-1] in (1, 3):
        value = value.permute(2, 0, 1)
    elif value.shape[0] not in (1, 3):
        raise ValueError(f"Cannot infer channels from {value.shape}")
    value = value.div_(255.0).unsqueeze(0)
    return F.interpolate(
        value,
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).to(device)


def add_eval_input_noise(
    image: torch.Tensor,
    *,
    noise_std: float,
    seed: int,
) -> torch.Tensor:
    """Apply fixed evaluation noise without perturbing the rendered environment video."""
    if noise_std <= 0:
        return image
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        image.shape,
        generator=generator,
        device=image.device,
        dtype=image.dtype,
    )
    return image + float(noise_std) * noise
