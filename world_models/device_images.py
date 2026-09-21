"""Keep worker images compact; apply the original LeWM transforms on device."""

import torch
from stable_pretraining import data as dt

from .data import get_img_preprocessor


class Uint8ImageTransform:
    def __init__(self):
        self.transform = dt.transforms.ToImage(
            dtype=torch.uint8, scale=False, source="pixels", target="pixels"
        )

    def __call__(self, item):
        if str(item["pixels"].dtype) not in {"uint8", "torch.uint8"}:
            raise TypeError("Device image preprocessing requires raw uint8 images")
        return self.transform(item)


class DeviceImagePreprocessor:
    """Reuse float conversion, ImageNet normalization, and resize in that order.

    This is a training input transform, not part of the saved world model.
    Cameras are resized independently, without interpolating across their border.
    """

    def __init__(self, img_size, num_views=1):
        self.num_views = int(num_views)
        self.transform = get_img_preprocessor("pixels", "pixels", img_size)

    def __call__(self, pixels):
        if pixels.dtype != torch.uint8:
            raise TypeError("Expected unprocessed uint8 images after device transfer")
        if pixels.ndim != 5 or pixels.shape[-3] != 3:
            raise ValueError("Expected [batch, time, 3, height, packed_width]")
        batch, time, channels, height, width = pixels.shape
        if self.num_views < 1 or width != height * self.num_views:
            raise ValueError("Expected fixed-order, square camera views")
        flat = pixels.reshape(batch * time, channels, height, width)
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            views = [
                self.transform({"pixels": view})["pixels"]
                for view in flat.chunk(self.num_views, dim=-1)
            ]
            result = torch.cat(views, dim=-1)
        return result.reshape(batch, time, channels, *result.shape[-2:])
