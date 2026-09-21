"""Training data transforms shared across tasks."""

from collections.abc import Mapping, Sequence
import numpy as np
import torch
from stable_pretraining import data as dt


def numpy_worker_collate(batch):
    """Collate worker results without creating Torch shared-memory tensors."""
    if not batch:
        return batch

    item = batch[0]
    if isinstance(item, torch.Tensor):
        return np.stack([value.detach().cpu().numpy() for value in batch], axis=0)
    if isinstance(item, np.ndarray):
        return np.stack(batch, axis=0)
    if isinstance(item, Mapping):
        return {
            key: numpy_worker_collate([value[key] for value in batch]) for key in item
        }
    if isinstance(item, tuple) and hasattr(item, "_fields"):
        return type(item)(
            *(numpy_worker_collate(list(values)) for values in zip(*batch))
        )
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        if not all(len(value) == len(item) for value in batch):
            raise RuntimeError("Each sequence in a batch must have equal size")
        collated = [numpy_worker_collate(list(values)) for values in zip(*batch)]
        return tuple(collated) if isinstance(item, tuple) else collated
    if isinstance(item, (bool, int, float, np.number)):
        return np.asarray(batch)
    if isinstance(item, (str, bytes)) or item is None:
        return list(batch)
    raise TypeError(f"Unsupported batch value type: {type(item)!r}")


def numpy_batch_to_torch(value):
    """Convert a NumPy-collated batch to tensors in the training process."""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    if isinstance(value, Mapping):
        return {key: numpy_batch_to_torch(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(numpy_batch_to_torch(item) for item in value)
    if isinstance(value, list):
        return [numpy_batch_to_torch(item) for item in value]
    return value


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


def get_raw_img_preprocessor(source: str, target: str, img_size: int = 96):
    to_image = dt.transforms.ToImage(source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer - uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(
        ZScoreNormalizer(mean, std), source=source, target=target
    )
