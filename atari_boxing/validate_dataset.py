#!/usr/bin/env python3
"""Strict schema/trajectory validation plus JSON statistics and sample videos."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import tyro

from boxing_dataset import DATASET_SHAPE, ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY
from boxing_dataset.storage import SCHEMA_VERSION, episode_names


@dataclass
class Args:
    dataset: Path = Path("datasets/boxing_rgb96_seed1.h5")
    report: Path | None = None
    video_dir: Path | None = None
    num_videos: int = 3
    max_video_frames: int = 750
    video_fps: int = 15


def human_bytes(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    raise AssertionError


def render_video(group: h5py.Group, output: Path, max_frames: int, fps: int) -> None:
    observations = group["observations"]
    actions = group["actions"]
    rewards = group["rewards"]
    count = min(len(actions), max_frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Upscale with nearest-neighbor only for playback. The HDF5 observations
    # remain the original lossless 96x96 RGB arrays. Baseline/avc1/yuv420p plus
    # a front-loaded moov atom maximizes compatibility with desktop players.
    writer_options = {
        "fps": fps,
        "codec": "libx264",
        "quality": 8,
        "pixelformat": "yuv420p",
        "macro_block_size": None,
        "output_params": [
            "-profile:v", "baseline",
            "-level:v", "3.0",
            "-tag:v", "avc1",
            "-movflags", "+faststart",
        ],
    }
    with imageio.get_writer(output, **writer_options) as writer:
        for t in range(count):
            frame = cv2.resize(observations[t], (384, 384), interpolation=cv2.INTER_NEAREST)
            text = f"t={t} a={int(actions[t])} r={float(rewards[t]):g}"
            cv2.putText(frame, text, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            writer.append_data(frame)
        final_frame = cv2.resize(observations[count], (384, 384), interpolation=cv2.INTER_NEAREST)
        cv2.putText(final_frame, "final observation", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        writer.append_data(final_frame)


def validate(path: Path, video_dir: Path | None, num_videos: int, max_video_frames: int, fps: int) -> dict[str, Any]:
    assert path.is_file(), path
    transitions_per_checkpoint: dict[int, int] = defaultdict(int)
    episodes_per_checkpoint: dict[int, int] = defaultdict(int)
    action_histogram: Counter[int] = Counter()
    reward_histogram: Counter[float] = Counter()
    returns: list[float] = []
    terminations = 0
    truncations = 0

    with h5py.File(path, "r") as h5:
        assert h5.attrs["schema_version"] == SCHEMA_VERSION
        assert h5.attrs["environment"] == ENV_ID
        assert int(h5.attrs["frameskip"]) == FRAME_SKIP
        assert float(h5.attrs["repeat_action_probability"]) == REPEAT_ACTION_PROBABILITY
        assert tuple(h5.attrs["observation_shape"]) == DATASET_SHAPE
        assert h5.attrs["observation_dtype"] == "uint8"
        assert h5.attrs["color_order"] == "RGB"
        names = episode_names(h5)
        assert names, "dataset has no episodes"
        seen_ids: set[int] = set()

        for name in names:
            group = h5["episodes"][name]
            required = {"observations", "actions", "rewards", "terminated", "truncated", "timesteps"}
            assert required.issubset(group.keys()), f"{name}: missing {required - set(group.keys())}"
            observations = group["observations"]
            actions = group["actions"][:]
            rewards = group["rewards"][:]
            terminated = group["terminated"][:]
            truncated = group["truncated"][:]
            timesteps = group["timesteps"][:]
            t = len(actions)
            assert observations.shape == (t + 1, *DATASET_SHAPE), (name, observations.shape)
            assert observations.dtype == np.uint8, (name, observations.dtype)
            assert rewards.shape == actions.shape == terminated.shape == truncated.shape == timesteps.shape
            assert np.array_equal(timesteps, np.arange(t, dtype=np.int32)), name
            assert np.all(np.isfinite(rewards)), f"{name}: non-finite reward"
            assert t == int(group.attrs["episode_length"])
            assert np.isclose(rewards.sum(dtype=np.float64), float(group.attrs["episode_return"]))
            assert t > 0
            assert bool(terminated[-1] or truncated[-1]), f"{name}: final transition has no end flag"
            assert not np.any(terminated[:-1] | truncated[:-1]), f"{name}: transition crosses an episode boundary"
            episode_id = int(group.attrs["episode_id"])
            assert episode_id not in seen_ids, episode_id
            seen_ids.add(episode_id)
            checkpoint_id = int(group.attrs["checkpoint_id"])
            assert int(group.attrs["policy_train_step"]) >= 0
            assert int(group.attrs["seed"]) >= 0
            transitions_per_checkpoint[checkpoint_id] += t
            episodes_per_checkpoint[checkpoint_id] += 1
            action_histogram.update(map(int, actions))
            reward_histogram.update(map(float, rewards))
            returns.append(float(rewards.sum(dtype=np.float64)))
            terminations += int(np.count_nonzero(terminated))
            truncations += int(np.count_nonzero(truncated))

        if video_dir is not None and num_videos > 0:
            indices = np.linspace(0, len(names) - 1, min(num_videos, len(names)), dtype=int)
            for video_index, episode_index in enumerate(indices):
                group = h5["episodes"][names[int(episode_index)]]
                cid = int(group.attrs["checkpoint_id"])
                eid = int(group.attrs["episode_id"])
                render_video(
                    group,
                    video_dir / f"sample_{video_index:02d}_checkpoint_{cid:02d}_episode_{eid:08d}.mp4",
                    max_video_frames,
                    fps,
                )

    disk_size = path.stat().st_size
    total_transitions = int(sum(transitions_per_checkpoint.values()))
    report = {
        "dataset": str(path.resolve()),
        "valid": True,
        "total_transitions": total_transitions,
        "total_episodes": len(returns),
        "transitions_per_checkpoint": dict(sorted(transitions_per_checkpoint.items())),
        "episodes_per_checkpoint": dict(sorted(episodes_per_checkpoint.items())),
        "episode_return": {
            "mean": float(np.mean(returns)),
            "std": float(np.std(returns)),
            "min": float(np.min(returns)),
            "max": float(np.max(returns)),
        },
        "reward_histogram": {str(key): count for key, count in sorted(reward_histogram.items())},
        "action_histogram": {str(key): count for key, count in sorted(action_histogram.items())},
        "termination_count": terminations,
        "truncation_count": truncations,
        "observation_shape": list(DATASET_SHAPE),
        "observation_dtype": "uint8",
        "color_order": "RGB",
        "disk_size_bytes": disk_size,
        "disk_size_human": human_bytes(disk_size),
    }
    return report


def main(args: Args) -> None:
    path = args.dataset.resolve()
    report_path = args.report.resolve() if args.report is not None else path.with_suffix(".validation.json")
    video_dir = args.video_dir.resolve() if args.video_dir is not None else path.parent / f"{path.stem}_videos"
    report = validate(path, video_dir, args.num_videos, args.max_video_frames, args.video_fps)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"VALIDATION PASSED; report={report_path}; videos={video_dir}")


if __name__ == "__main__":
    main(tyro.cli(Args))
