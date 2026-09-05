"""Episode-safe reader for materialized Atari episode datasets."""

from __future__ import annotations

import bisect
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from torchmetrics.functional.classification import binary_average_precision, binary_auroc


class LocalityBatchSampler(Sampler):
    """Shuffle contiguous minibatches to reuse the source HDF5 chunks."""

    def __init__(self, dataset, batch_size, shuffle=True, drop_last=True, generator=None):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.generator = generator

    def __len__(self):
        full, remainder = divmod(len(self.dataset), self.batch_size)
        return full if self.drop_last or remainder == 0 else full + 1

    def __iter__(self):
        num_batches = len(self)
        order = (
            torch.randperm(num_batches, generator=self.generator).tolist()
            if self.shuffle
            else range(num_batches)
        )
        for batch_index in order:
            start = batch_index * self.batch_size
            stop = min(start + self.batch_size, len(self.dataset))
            if stop - start == self.batch_size or not self.drop_last:
                yield list(range(start, stop))


class BoxingDataset(Dataset):
    """Build consecutive clips from data collected with ALE frameskip.

    Every stored transition already contains one action repeated internally
    for five emulator frames by ALE. The last target row is padding because
    four observations contain three supervised transitions.
    """

    def __init__(self, path, frameskip=5, num_steps=4, transform=None):
        self.path = Path(path).expanduser().resolve()
        self.frameskip = int(frameskip)
        self.num_steps = int(num_steps)
        self.transform = transform
        if self.frameskip <= 0 or self.num_steps < 2:
            raise ValueError("frameskip must be positive and num_steps must be >= 2")

        with h5py.File(self.path, "r") as h5:
            dataset_frameskip = int(h5.attrs.get("frameskip", -1))
            if dataset_frameskip != self.frameskip:
                raise ValueError(
                    f"Dataset frameskip={dataset_frameskip}, expected {self.frameskip}"
                )
            self.episode_names = sorted(h5["episodes"].keys())
            self.transition_lengths = np.asarray(
                [h5["episodes"][name]["actions"].shape[0] for name in self.episode_names],
                dtype=np.int64,
            )
        # A stored transition already repeats one action for `frameskip` ALE frames.
        required = self.num_steps - 1
        self.clip_counts = np.maximum(self.transition_lengths - required + 1, 0)
        self.cumulative_counts = np.cumsum(self.clip_counts, dtype=np.int64)
        self.h5_file = None

    def __len__(self):
        return int(self.cumulative_counts[-1]) if len(self.cumulative_counts) else 0

    def __getstate__(self):
        state = self.__dict__.copy()
        state["h5_file"] = None
        return state

    def _open(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(
                self.path, "r", swmr=True, rdcc_nbytes=256 * 1024 * 1024
            )

    def _locate(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.cumulative_counts, index)
        previous = 0 if episode == 0 else int(self.cumulative_counts[episode - 1])
        return episode, int(index - previous)

    def __getitem__(self, index):
        self._open()
        episode, start = self._locate(index)
        group = self.h5_file["episodes"][self.episode_names[episode]]
        frame_indices = start + np.arange(self.num_steps)
        pixels = torch.from_numpy(group["observations"][frame_indices]).permute(0, 3, 1, 2)

        actions = torch.zeros(self.num_steps, dtype=torch.long)
        rewards = torch.zeros(self.num_steps, dtype=torch.float32)
        termination = torch.zeros(self.num_steps, dtype=torch.float32)
        truncation = torch.zeros(self.num_steps, dtype=torch.float32)
        stop = start + self.num_steps - 1
        actions[:-1] = torch.from_numpy(group["actions"][start:stop]).long()
        rewards[:-1] = torch.from_numpy(group["rewards"][start:stop]).float()
        termination[:-1] = torch.from_numpy(group["terminated"][start:stop]).float()
        truncation[:-1] = torch.from_numpy(group["truncated"][start:stop]).float()

        sample = {
            "pixels": pixels,
            "action": actions,
            "reward": rewards,
            "termination": termination,
            "truncation": truncation,
            "is_last": torch.maximum(termination, truncation),
        }
        return self.transform(sample) if self.transform else sample

    def __getitems__(self, indices):
        """Vectorized minibatch read used by PyTorch's DataLoader."""
        self._open()
        locations = [self._locate(int(index)) for index in indices]
        results = [None] * len(locations)
        by_episode = {}
        for position, (episode, start) in enumerate(locations):
            by_episode.setdefault(episode, []).append((position, start))

        observation_offsets = np.arange(self.num_steps)
        transition_offsets = np.arange(self.num_steps - 1)
        for episode, members in by_episode.items():
            positions = [item[0] for item in members]
            starts = np.asarray([item[1] for item in members], dtype=np.int64)
            base = int(starts.min())
            required = self.num_steps - 1
            stop = int(starts.max()) + required
            group = self.h5_file["episodes"][self.episode_names[episode]]

            pixel_block = group["observations"][base : stop + 1]
            pixel_index = starts[:, None] - base + observation_offsets[None, :]
            pixels = torch.from_numpy(pixel_block[pixel_index]).permute(0, 1, 4, 2, 3)

            transition_index = starts[:, None] - base + transition_offsets[None, :]
            action_block = group["actions"][base:stop][transition_index]
            reward_block = group["rewards"][base:stop][transition_index]
            termination_block = group["terminated"][base:stop][transition_index]
            truncation_block = group["truncated"][base:stop][transition_index]

            actions = torch.zeros((len(members), self.num_steps), dtype=torch.long)
            actions[:, :-1] = torch.from_numpy(action_block).long()
            rewards = torch.zeros((len(members), self.num_steps), dtype=torch.float32)
            rewards[:, :-1] = torch.from_numpy(reward_block).float()
            termination = torch.zeros(
                (len(members), self.num_steps), dtype=torch.float32
            )
            termination[:, :-1] = torch.from_numpy(termination_block).float()
            truncation = torch.zeros(
                (len(members), self.num_steps), dtype=torch.float32
            )
            truncation[:, :-1] = torch.from_numpy(truncation_block).float()

            for local, position in enumerate(positions):
                sample = {
                    "pixels": pixels[local],
                    "action": actions[local],
                    "reward": rewards[local],
                    "termination": termination[local],
                    "truncation": truncation[local],
                    "is_last": torch.maximum(
                        termination[local], truncation[local]
                    ),
                }
                results[position] = self.transform(sample) if self.transform else sample
        return results


class FixedIndexBatchSampler(Sampler):
    """Yield a deterministic set of dataset indices in I/O-friendly batches."""

    def __init__(self, indices, batch_size):
        self.batch_size = int(batch_size)
        self.indices = sorted(int(index) for index in indices)
        self.batches = [
            self.indices[start : start + self.batch_size]
            for start in range(0, len(self.indices), self.batch_size)
        ]

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        yield from self.batches


def terminal_clip_indices(dataset: BoxingDataset):
    """Return every clip whose supervised transitions contain a done flag."""

    positives = []
    required = dataset.num_steps - 1
    episode_offset = 0
    with h5py.File(dataset.path, "r") as h5:
        for episode_name, clip_count in zip(dataset.episode_names, dataset.clip_counts):
            clip_count = int(clip_count)
            if clip_count <= 0:
                continue
            group = h5["episodes"][episode_name]
            # Time-limit truncation is an episode boundary, not an ALE terminal
            # transition, and therefore is not a positive termination target.
            done = group["terminated"][:]
            local_positive = set()
            for transition in np.flatnonzero(done):
                first_start = max(0, int(transition) - required + 1)
                last_start = min(int(transition), clip_count - 1)
                local_positive.update(range(first_start, last_start + 1))
            positives.extend(episode_offset + index for index in sorted(local_positive))
            episode_offset += clip_count
    return positives


def make_boxing_validation_loaders(
    dataset,
    loader_kwargs,
    batch_size,
    seed,
    natural_size=1280,
    terminal_negative_ratio=4,
):
    """Build fixed natural-distribution and termination-focused validation streams."""

    generator = torch.Generator().manual_seed(int(seed))
    natural_size = min(int(natural_size), len(dataset))
    full_batches, remainder = divmod(natural_size, int(batch_size))
    block_sizes = [int(batch_size)] * full_batches
    if remainder:
        block_sizes.append(remainder)
    max_block_size = max(block_sizes, default=0)
    block_starts = (
        torch.linspace(0, len(dataset) - max_block_size, len(block_sizes))
        .round()
        .long()
        .tolist()
        if block_sizes
        else []
    )
    natural_indices = [
        index
        for start, size in zip(block_starts, block_sizes)
        for index in range(start, start + size)
    ]

    positive_indices = terminal_clip_indices(dataset)
    positive_set = set(positive_indices)
    negative_count = min(
        len(dataset) - len(positive_set),
        int(terminal_negative_ratio) * len(positive_indices),
    )
    negative_indices = []
    negative_set = set()
    distance = 1
    while len(negative_indices) < negative_count and positive_indices:
        added = False
        for index in positive_indices:
            episode = bisect.bisect_right(dataset.cumulative_counts, index)
            episode_start = (
                0 if episode == 0 else int(dataset.cumulative_counts[episode - 1])
            )
            candidate = index - distance
            if (
                candidate >= episode_start
                and candidate not in positive_set
                and candidate not in negative_set
            ):
                negative_indices.append(candidate)
                negative_set.add(candidate)
                added = True
                if len(negative_indices) == negative_count:
                    break
        if not added:
            break
        distance += 1
    if len(negative_indices) < negative_count:
        for index in torch.randperm(len(dataset), generator=generator).tolist():
            if index not in positive_set and index not in negative_set:
                negative_indices.append(index)
                negative_set.add(index)
                if len(negative_indices) == negative_count:
                    break

    natural_loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=FixedIndexBatchSampler(natural_indices, batch_size),
        **loader_kwargs,
    )
    terminal_loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=FixedIndexBatchSampler(
            positive_indices + negative_indices, batch_size
        ),
        **loader_kwargs,
    )
    stats = {
        "natural_clips": len(natural_indices),
        "terminal_positive_clips": len(positive_indices),
        "terminal_negative_clips": len(negative_indices),
        "natural_batches": len(natural_loader),
        "terminal_batches": len(terminal_loader),
    }
    return natural_loader, terminal_loader, stats


class BoxingDataModule(spt.data.DataModule):
    """Stable-pretraining DataModule exposing two named validation loaders."""

    def __init__(self, train, natural_val, terminal_val):
        super().__init__(train=train, val=natural_val)
        self.natural_val = natural_val
        self.terminal_val = terminal_val

    def val_dataloader(self):
        return [self.natural_val, self.terminal_val]


class BoxingModule(spt.Module):
    """Route validation loaders and aggregate metrics for both detached heads."""

    validation_stages = ("validate_natural", "validate_terminal")

    def on_validation_epoch_start(self):
        self._termination_validation = {
            "predictor": {"logits": [], "targets": []},
            "encoder": {"logits": [], "targets": []},
        }

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        batch["batch_idx"] = batch_idx
        stage = self.validation_stages[dataloader_idx]
        output = self.forward(batch, stage=stage)
        if dataloader_idx == 1:
            for head, values in self._termination_validation.items():
                logits_key = f"{head}_termination_validation_logits"
                targets_key = f"{head}_termination_validation_targets"
                if logits_key in output:
                    values["logits"].append(
                        output[logits_key].detach().float().cpu().reshape(-1)
                    )
                    values["targets"].append(
                        output[targets_key].detach().float().cpu().reshape(-1)
                    )
        return output

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        for head, values in self._termination_validation.items():
            if values["logits"]:
                self._log_termination_metrics(
                    head,
                    torch.cat(values["logits"]),
                    torch.cat(values["targets"]).long(),
                )

    def _log_termination_metrics(self, head, logits, targets):
        probabilities = logits.sigmoid()
        predictions = probabilities >= 0.5
        positives = targets.bool()
        negatives = ~positives
        true_positive = (predictions & positives).sum().float()
        true_negative = ((~predictions) & negatives).sum().float()
        false_positive = (predictions & negatives).sum().float()

        metrics = {
            f"validate_terminal/{head}_auroc": binary_auroc(probabilities, targets),
            f"validate_terminal/{head}_average_precision": binary_average_precision(
                probabilities, targets
            ),
            f"validate_terminal/{head}_recall": true_positive / positives.sum().clamp_min(1),
            f"validate_terminal/{head}_specificity": true_negative
            / negatives.sum().clamp_min(1),
            f"validate_terminal/{head}_precision": true_positive
            / (true_positive + false_positive).clamp_min(1),
            f"validate_terminal/{head}_positive_bce": F.softplus(-logits[positives]).mean(),
            f"validate_terminal/{head}_negative_bce": F.softplus(logits[negatives]).mean(),
            f"validate_terminal/{head}_positive_targets": positives.sum().float(),
            f"validate_terminal/{head}_negative_targets": negatives.sum().float(),
        }
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            sync_dist=False,
            add_dataloader_idx=False,
            batch_size=targets.numel(),
        )
