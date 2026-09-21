"""Content-seeded observation noise used during planning."""

import hashlib
import torch


class DeterministicGaussianNoise:
    """Apply a reproducible corruption determined by the image contents."""

    def __init__(self, std: float, seed: int):
        self.std = float(std)
        self.seed = int(seed)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return image

        image_cpu = image.detach().to(device="cpu").contiguous()
        digest = hashlib.blake2b(
            image_cpu.numpy().tobytes(),
            digest_size=8,
            person=b"nfwm-eval-noise",
        ).digest()
        content_seed = int.from_bytes(digest, byteorder="little", signed=False)
        noise_seed = (self.seed ^ content_seed) & ((1 << 63) - 1)
        generator = torch.Generator(device="cpu").manual_seed(noise_seed)
        noise = torch.randn(
            image_cpu.shape,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        ).to(device=image.device, dtype=image.dtype)
        return image + self.std * noise
