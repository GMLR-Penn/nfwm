#!/usr/bin/env python3
"""Collect complete ALE episodes from every PPO checkpoint into HDF5."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import tyro

from boxing_dataset import DATASET_SHAPE, ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY
from boxing_dataset.cleanrl_agent import Agent
from boxing_dataset.envs import make_collection_env, resize_dataset_observation
from boxing_dataset.storage import Episode, append_episode, checkpoint_counts, episode_names, initialize_file, next_episode_id


@dataclass
class Args:
    checkpoint_manifest: Path = Path("artifacts/boxing_ppo_seed1/checkpoint_manifest.json")
    output: Path = Path("datasets/boxing_rgb96_seed1.h5")
    transitions_per_checkpoint: int = 100_000
    collection_seed: int = 10_001
    cuda: bool = True
    torch_num_threads: int = 1
    compression: str = "lzf"
    chunk_frames: int = 32
    overwrite: bool = False
    max_episode_transitions: int = 200_000


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    assert manifest["environment"] == ENV_ID
    assert int(manifest["frameskip"]) == FRAME_SKIP
    assert float(manifest["repeat_action_probability"]) == REPEAT_ACTION_PROBABILITY
    checkpoints = manifest["checkpoints"]
    assert checkpoints, "manifest contains no checkpoints"
    ids = [int(item["checkpoint_id"]) for item in checkpoints]
    assert ids == list(range(len(ids))), f"checkpoint ids must be consecutive, got {ids}"
    for item in checkpoints:
        assert Path(item["path"]).is_file(), item["path"]
    return manifest


def checkpoint_episode_count(h5: h5py.File, checkpoint_id: int) -> int:
    return sum(
        int(h5["episodes"][name].attrs["checkpoint_id"]) == checkpoint_id
        for name in episode_names(h5)
    )


def collect_one_episode(
    env,
    tap,
    agent: Agent,
    device: torch.device,
    seed: int,
    episode_id: int,
    checkpoint_id: int,
    policy_train_step: int,
    max_steps: int,
) -> Episode:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    policy_obs, _ = env.reset(seed=seed)
    assert tap.last_observation is not None
    observations = [resize_dataset_observation(tap.last_observation)]
    actions: list[int] = []
    rewards: list[float] = []
    terminated_flags: list[bool] = []
    truncated_flags: list[bool] = []

    for _ in range(max_steps):
        obs_tensor = torch.as_tensor(policy_obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action_tensor, _, _, _ = agent.get_action_and_value(obs_tensor)
        action = int(action_tensor.item())
        policy_obs, reward, terminated, truncated, _ = env.step(action)
        assert tap.last_observation is not None
        assert tap.last_reward == float(reward), (tap.last_reward, reward)
        assert tap.last_terminated == bool(terminated)
        assert tap.last_truncated == bool(truncated)
        observations.append(resize_dataset_observation(tap.last_observation))
        actions.append(action)
        rewards.append(float(reward))
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
        if terminated or truncated:
            break
    else:
        raise RuntimeError(
            f"Episode {episode_id} exceeded {max_steps} transitions; refusing to cut a trajectory"
        )

    return Episode(
        observations=np.stack(observations),
        actions=np.asarray(actions, dtype=np.int16),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=np.bool_),
        truncated=np.asarray(truncated_flags, dtype=np.bool_),
        episode_id=episode_id,
        checkpoint_id=checkpoint_id,
        policy_train_step=policy_train_step,
        seed=seed,
    )


def main(args: Args) -> None:
    assert args.transitions_per_checkpoint > 0
    assert args.compression in {"lzf", "gzip", "none"}
    manifest_path = args.checkpoint_manifest.resolve()
    output = args.output.resolve()
    manifest = load_manifest(manifest_path)
    metadata = {
        "checkpoint_manifest": str(manifest_path),
        "checkpoint_manifest_contents": manifest,
        "collection_seed": args.collection_seed,
        "target_transitions_per_checkpoint": args.transitions_per_checkpoint,
        "observation_shape": DATASET_SHAPE,
        "policy_action_sampling": "Categorical.sample; no epsilon-greedy",
        "rewards": "original ALE/Gymnasium rewards; no clipping",
        "termination": "underlying Gymnasium/ALE terminated and TimeLimit truncated kept separate",
    }
    initialize_file(output, metadata=metadata, overwrite=args.overwrite)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    torch.set_num_threads(args.torch_num_threads)
    start = time.time()

    with h5py.File(output, "a", libver="latest") as h5:
        counts = checkpoint_counts(h5)
        current_episode_id = next_episode_id(h5)
        for item in manifest["checkpoints"]:
            checkpoint_id = int(item["checkpoint_id"])
            policy_train_step = int(item["global_step"])
            completed = counts.get(checkpoint_id, 0)
            if completed >= args.transitions_per_checkpoint:
                print(f"checkpoint {checkpoint_id:02d}: already has {completed:,} transitions; skipping")
                continue
            checkpoint = torch.load(item["path"], map_location="cpu", weights_only=False)
            assert checkpoint["env_id"] == ENV_ID
            assert int(checkpoint["frameskip"]) == FRAME_SKIP
            assert float(checkpoint["repeat_action_probability"]) == REPEAT_ACTION_PROBABILITY
            agent = Agent(int(checkpoint["num_actions"]))
            agent.load_state_dict(checkpoint["agent_state_dict"])
            agent.to(device).eval()
            env, tap = make_collection_env(args.collection_seed + checkpoint_id * 1_000_000)
            local_episode_index = checkpoint_episode_count(h5, checkpoint_id)
            try:
                while completed < args.transitions_per_checkpoint:
                    episode_seed = args.collection_seed + checkpoint_id * 1_000_000 + local_episode_index
                    episode = collect_one_episode(
                        env, tap, agent, device, episode_seed, current_episode_id,
                        checkpoint_id, policy_train_step, args.max_episode_transitions,
                    )
                    append_episode(h5, episode, compression=args.compression, chunk_frames=args.chunk_frames)
                    completed += len(episode.actions)
                    current_episode_id += 1
                    local_episode_index += 1
                    elapsed = time.time() - start
                    print(
                        f"checkpoint {checkpoint_id:02d}: {completed:,}/{args.transitions_per_checkpoint:,} "
                        f"transitions, episode_return={episode.rewards.sum():.1f}, "
                        f"episode_length={len(episode.actions)}, elapsed={elapsed:.0f}s",
                        flush=True,
                    )
            finally:
                env.close()
            counts[checkpoint_id] = completed
        h5.attrs["completed_unix"] = time.time()
        h5.attrs["total_transitions"] = sum(checkpoint_counts(h5).values())
        h5.flush()

    print(f"collection complete: {output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
