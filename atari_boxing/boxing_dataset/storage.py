"""Episode-oriented, lossless HDF5 schema and transition Dataset adapter."""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from . import DATASET_SHAPE, ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY

SCHEMA_VERSION = "boxing-rgb-episodes-v1"


@dataclass
class Episode:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    episode_id: int
    checkpoint_id: int
    policy_train_step: int
    seed: int

    def validate(self) -> None:
        t = len(self.actions)
        assert self.observations.shape == (t + 1, *DATASET_SHAPE), self.observations.shape
        assert self.observations.dtype == np.uint8
        assert self.rewards.shape == (t,)
        assert self.terminated.shape == (t,)
        assert self.truncated.shape == (t,)
        assert t > 0
        assert bool(self.terminated[-1] or self.truncated[-1]), "only complete episodes may be written"
        assert not np.any(self.terminated[:-1] | self.truncated[:-1])


def initialize_file(path: str | Path, metadata: dict[str, Any], overwrite: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize tuples, NumPy-compatible scalar representations, and key order
    # exactly as they are persisted before enforcing the resume contract.
    canonical_metadata = json.loads(json.dumps(metadata, sort_keys=True))
    if path.exists() and not overwrite:
        with h5py.File(path, "r") as h5:
            if h5.attrs.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Cannot resume incompatible file: {path}")
            stored_metadata = json.loads(h5.attrs["metadata_json"])
            if stored_metadata != canonical_metadata:
                raise ValueError(
                    "Cannot resume with different collection metadata/checkpoints; "
                    "choose a new output path or pass --overwrite"
                )
        return
    with h5py.File(path, "w", libver="latest") as h5:
        h5.attrs.update(
            schema_version=SCHEMA_VERSION,
            environment=ENV_ID,
            frameskip=FRAME_SKIP,
            repeat_action_probability=REPEAT_ACTION_PROBABILITY,
            observation_shape=DATASET_SHAPE,
            observation_dtype="uint8",
            color_order="RGB",
            resize="OpenCV INTER_AREA direct 210x160 RGB -> 96x96 RGB",
            storage_layout="episode groups; observations[T+1], transition arrays[T]",
            metadata_json=json.dumps(canonical_metadata, sort_keys=True),
        )
        h5.create_group("episodes", track_order=True)
        h5.flush()


def episode_names(h5: h5py.File) -> list[str]:
    return sorted(name for name in h5["episodes"].keys() if name.startswith("episode_"))


def next_episode_id(h5: h5py.File) -> int:
    names = episode_names(h5)
    if not names:
        return 0
    return max(int(h5["episodes"][name].attrs["episode_id"]) for name in names) + 1


def checkpoint_counts(h5: h5py.File) -> dict[int, int]:
    counts: dict[int, int] = {}
    for name in episode_names(h5):
        group = h5["episodes"][name]
        cid = int(group.attrs["checkpoint_id"])
        counts[cid] = counts.get(cid, 0) + int(group.attrs["episode_length"])
    return counts


def append_episode(
    h5: h5py.File,
    episode: Episode,
    compression: str = "lzf",
    chunk_frames: int = 32,
) -> str:
    episode.validate()
    name = f"episode_{episode.episode_id:08d}"
    if name in h5["episodes"]:
        raise ValueError(f"Duplicate episode id: {episode.episode_id}")
    # Write under a temporary name, flush, then link it into the visible episode
    # namespace. A killed collector can therefore never expose half an episode.
    pending_name = f"_pending_{name}"
    if pending_name in h5["episodes"]:
        del h5["episodes"][pending_name]
    group = h5["episodes"].create_group(pending_name)
    t = len(episode.actions)
    group.attrs.update(
        episode_id=episode.episode_id,
        checkpoint_id=episode.checkpoint_id,
        policy_train_step=episode.policy_train_step,
        seed=episode.seed,
        episode_length=t,
        episode_return=float(np.sum(episode.rewards, dtype=np.float64)),
    )
    obs_chunks = (min(chunk_frames, t + 1), *DATASET_SHAPE)
    kwargs: dict[str, Any] = {"chunks": obs_chunks, "shuffle": True}
    if compression != "none":
        kwargs["compression"] = compression
    group.create_dataset("observations", data=episode.observations, **kwargs)
    group.create_dataset("actions", data=episode.actions.astype(np.int16, copy=False), chunks=True)
    group.create_dataset("rewards", data=episode.rewards.astype(np.float32, copy=False), chunks=True)
    group.create_dataset("terminated", data=episode.terminated.astype(np.bool_, copy=False), chunks=True)
    group.create_dataset("truncated", data=episode.truncated.astype(np.bool_, copy=False), chunks=True)
    group.create_dataset("timesteps", data=np.arange(t, dtype=np.int32), chunks=True)
    h5.flush()
    h5.move(f"episodes/{pending_name}", f"episodes/{name}")
    h5.flush()
    return name


class BoxingTransitionDataset(Dataset):
    """Expose episode storage as `(obs_t, ..., obs_t_plus_1)` transitions.

    The HDF5 handle is opened lazily, so separate DataLoader workers do not
    inherit the parent's HDF5 state.
    """

    def __init__(self, path: str | Path, episode_keys: Sequence[str] | None = None):
        self.path = str(Path(path).resolve())
        self._h5: h5py.File | None = None
        with h5py.File(self.path, "r") as h5:
            self.episode_keys = list(episode_keys) if episode_keys is not None else episode_names(h5)
            lengths = [int(h5["episodes"][key].attrs["episode_length"]) for key in self.episode_keys]
        self.cumulative_ends = np.cumsum(lengths, dtype=np.int64).tolist()

    def __len__(self) -> int:
        return self.cumulative_ends[-1] if self.cumulative_ends else 0

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r", swmr=True)
        return self._h5

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self.cumulative_ends, index)
        start = 0 if episode_index == 0 else self.cumulative_ends[episode_index - 1]
        timestep = index - start
        group = self._file()["episodes"][self.episode_keys[episode_index]]
        return {
            "observation": torch.from_numpy(group["observations"][timestep]),
            "action": torch.tensor(group["actions"][timestep], dtype=torch.long),
            "reward": torch.tensor(group["rewards"][timestep], dtype=torch.float32),
            "terminated": torch.tensor(group["terminated"][timestep], dtype=torch.bool),
            "truncated": torch.tensor(group["truncated"][timestep], dtype=torch.bool),
            "next_observation": torch.from_numpy(group["observations"][timestep + 1]),
            "episode_id": torch.tensor(group.attrs["episode_id"], dtype=torch.long),
            "timestep": torch.tensor(timestep, dtype=torch.long),
            "checkpoint_id": torch.tensor(group.attrs["checkpoint_id"], dtype=torch.long),
            "policy_train_step": torch.tensor(group.attrs["policy_train_step"], dtype=torch.long),
        }

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self):
        self.close()
