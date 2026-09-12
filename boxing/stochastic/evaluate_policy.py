#!/usr/bin/env python3
"""Evaluate a frozen-latent actor--critic in the real Atari environment.

At every decision the policy receives a freshly encoded real observation.  Its
context contains at most three real latent states and the actions that actually
connected them.  World-model prediction and reward heads are deliberately not
used to advance or score the episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.distributions import Categorical


ROOT = Path(__file__).resolve().parents[2]
WORLD_MODEL_REPO = ROOT
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(WORLD_MODEL_REPO))

from actor_critic.latent_actor_critic import LatentActorCritic
from boxing.stochastic.train_policy import FrozenWorldModel
from boxing.model_adapters import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=("boxing",), default="boxing")
    parser.add_argument(
        "--rom-opponent-noise-epsilon",
        type=float,
        default=None,
        help=(
            "For Boxing, evaluate in two-player mode against the state-bridged "
            "ROM CPU with this per-microframe Player-2 noise probability."
        ),
    )
    parser.add_argument(
        "--rom-opponent-rom-path",
        type=Path,
        default=None,
        help="Optional ROM path for the stochastic opponent runtime; otherwise resolve through ale_py. ROMs are not bundled.",
    )
    parser.add_argument("--model", choices=("lewm", "smwm", "nfwm"))
    parser.add_argument("--world-model-checkpoint", type=Path)
    parser.add_argument("--bundle", type=Path, help="Downloaded directory containing bundle.json")
    parser.add_argument("--reward-head", choices=("predictor",), default="predictor",
                        help="Which policy to load from --bundle; reward heads are not used during real-env evaluation.")
    actor_group = parser.add_mutually_exclusive_group()
    actor_group.add_argument("--actor-checkpoint", type=Path)
    actor_group.add_argument("--actor-run-dir", type=Path)
    parser.add_argument(
        "--checkpoint-spec",
        default="last",
        help="For --actor-run-dir: 'last', 'all', or comma-separated update numbers.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=13_020_001)
    parser.add_argument("--episode-batch-size", type=int, default=10)
    parser.add_argument("--policy", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--policy-seed", type=int, default=13_030_001)
    parser.add_argument("--max-episode-steps", type=int, default=25_000)
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument(
        "--selection-metric",
        choices=("mean_return", "iqm_return", "median_return"),
        default="mean_return",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.bundle is not None:
        from boxing.stochastic.checkpoint_bundle import load_bundle, bundle_file
        bundle = load_bundle(args.bundle)
        if args.actor_checkpoint is not None or args.actor_run_dir is not None or args.world_model_checkpoint is not None:
            parser.error("--bundle cannot be combined with explicit checkpoint paths")
        if args.model is not None and args.model != bundle['model']:
            parser.error("--model does not match bundle")
        args.model = bundle['model']
        args.world_model_checkpoint = bundle_file(args.bundle, bundle['world_model_checkpoint'])
        args.actor_checkpoint = bundle_file(args.bundle, bundle['policies'][args.reward_head])
        noise = bundle['environment']['rom_opponent_noise_epsilon']
        if args.rom_opponent_noise_epsilon is not None and args.rom_opponent_noise_epsilon != noise:
            parser.error("Noise setting differs from bundle environment")
        args.rom_opponent_noise_epsilon = noise
    elif (args.model is None or args.world_model_checkpoint is None
          or (args.actor_checkpoint is None and args.actor_run_dir is None)):
        parser.error("Supply --bundle, or --model + --world-model-checkpoint + an actor checkpoint/run directory")
    if args.rom_opponent_noise_epsilon is None:
        args.rom_opponent_noise_epsilon = 0.25
    return args


def configure_atari_environment(
    game: str,
    rom_opponent_noise_epsilon: float | None = None,
    rom_opponent_rom_path: Path | None = None,
) -> None:
    """Import the shared ALE factory after selecting its game configuration."""
    if game != "boxing":
        raise ValueError("This repository's actor--critic evaluator supports Boxing.")
    global make_collection_env, resize_dataset_observation, NoopResetEnv
    from boxing.envs import make_evaluation_env, resize_observation, NoopResetEnv as noop_wrapper

    def make_collection_env(seed: int):
        return make_evaluation_env(seed, noise_epsilon=rom_opponent_noise_epsilon,
                                   rom_path=rom_opponent_rom_path)

    NoopResetEnv = noop_wrapper
    resize_dataset_observation = resize_observation



def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def actor_checkpoint_paths(args: argparse.Namespace) -> list[Path]:
    if args.actor_checkpoint is not None:
        paths = [args.actor_checkpoint.resolve()]
    else:
        checkpoint_dir = args.actor_run_dir.resolve() / "checkpoints"
        if args.checkpoint_spec == "last":
            paths = [checkpoint_dir / "last.pt"]
        elif args.checkpoint_spec == "all":
            paths = sorted(checkpoint_dir.glob("actor_critic_update_*.pt"))
        else:
            updates = [int(item.strip()) for item in args.checkpoint_spec.split(",")]
            paths = [checkpoint_dir / f"actor_critic_update_{update:06d}.pt" for update in updates]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Actor checkpoints do not exist: {missing}")
    if not paths:
        raise FileNotFoundError("No actor checkpoints matched the requested specification")
    return paths


def actor_from_payload(
    payload: dict[str, Any], device: torch.device
) -> LatentActorCritic:
    config = payload["config"]
    state_shape = tuple(int(item) for item in payload["state_shape"])
    actor = LatentActorCritic(
        state_dim=state_shape[-1],
        num_actions=int(config["num_actions"]),
        context_size=int(config["context_size"]),
        hidden_dim=int(config["hidden_dim"]),
        depth=int(config["attention_layers"]),
        heads=int(config["attention_heads"]),
        mlp_dim=int(config["attention_mlp_dim"]),
        action_embedding_dim=int(config["action_embedding_dim"]),
        max_state_tokens=int(config["max_state_tokens"]),
        dropout=float(config["dropout"]),
    )
    actor.load_state_dict(payload["actor_critic_state_dict"], strict=True)
    return actor.to(device).eval().requires_grad_(False)


def set_noop_count(env, count: int) -> None:
    cursor = env
    while True:
        if hasattr(cursor, "override_num_noops"):
            cursor.override_num_noops = int(count)
            return
        if NoopResetEnv is not None and isinstance(cursor, NoopResetEnv):
            cursor.override_num_noops = int(count)
            return
        if not hasattr(cursor, "env"):
            break
        cursor = cursor.env
    raise RuntimeError("The collection environment has no NoopResetEnv wrapper")


def interquartile_mean(values: np.ndarray) -> float:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if len(ordered) < 4:
        return float(ordered.mean())
    trim = int(math.floor(0.25 * len(ordered)))
    return float(ordered[trim : len(ordered) - trim].mean())


def bootstrap_mean_interval(
    values: np.ndarray, samples: int, seed: int
) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 1 or samples <= 0:
        value = float(values.mean())
        return [value, value]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def summarize(
    records: Sequence[dict[str, Any]], bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    returns = np.asarray([item["return"] for item in records], dtype=np.float64)
    lengths = np.asarray([item["length"] for item in records], dtype=np.float64)
    action_counts = np.sum(
        np.asarray([item["action_counts"] for item in records], dtype=np.int64), axis=0
    )
    action_probabilities = action_counts / max(1, int(action_counts.sum()))
    nonzero = action_probabilities[action_probabilities > 0]
    empirical_action_entropy = float(-(nonzero * np.log(nonzero)).sum())
    total_steps = int(lengths.sum())
    weighted_policy_entropy = sum(
        float(item["policy_entropy_mean"]) * int(item["length"]) for item in records
    ) / max(1, total_steps)
    weighted_value = sum(
        float(item["value_mean"]) * int(item["length"]) for item in records
    ) / max(1, total_steps)
    return {
        "episodes": len(records),
        "mean_return": float(returns.mean()),
        "mean_return_bootstrap_95ci": bootstrap_mean_interval(
            returns, bootstrap_samples, seed
        ),
        "std_return": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "median_return": float(np.median(returns)),
        "iqm_return": interquartile_mean(returns),
        "min_return": float(returns.min()),
        "max_return": float(returns.max()),
        "positive_return_fraction": float((returns > 0).mean()),
        "zero_return_fraction": float((returns == 0).mean()),
        "mean_episode_length": float(lengths.mean()),
        "total_environment_steps": total_steps,
        "total_ale_frames": total_steps * 5,
        "policy_entropy_mean": float(weighted_policy_entropy),
        "critic_value_mean": float(weighted_value),
        "empirical_action_entropy": empirical_action_entropy,
        "action_counts": action_counts.tolist(),
        "action_probabilities": action_probabilities.tolist(),
    }


def evaluate_batch(
    world: FrozenWorldModel,
    actor: LatentActorCritic,
    episode_specs: Sequence[tuple[int, int, int]],
    device: torch.device,
    policy: str,
    policy_seed: int,
    max_episode_steps: int,
) -> list[dict[str, Any]]:
    """Run one synchronized environment batch until every real episode ends."""

    envs = []
    taps = []
    observations = []
    records: list[dict[str, Any]] = []
    for episode_index, env_seed, noop_count in episode_specs:
        env, tap = make_collection_env(env_seed)
        set_noop_count(env, noop_count)
        env.reset(seed=env_seed)
        if tap.last_observation is None:
            raise RuntimeError("Raw observation tap was empty after environment reset")
        envs.append(env)
        taps.append(tap)
        observations.append(resize_dataset_observation(tap.last_observation))
        records.append(
            {
                "episode_index": int(episode_index),
                "environment_seed": int(env_seed),
                "noop_count": int(noop_count),
                "return": 0.0,
                "length": 0,
                "terminated": False,
                "truncated": False,
                "action_counts": [0] * actor.num_actions,
                "reward_event_count": 0,
                "policy_entropy_sum": 0.0,
                "value_sum": 0.0,
            }
        )

    active_records = list(range(len(records)))
    state_history = [world.encode_one_frame(np.stack(observations))]
    action_history: list[torch.Tensor] = []
    generator_device = "cuda" if device.type == "cuda" else "cpu"
    policy_generator = torch.Generator(device=generator_device)
    # A checkpoint-independent random stream makes sampled-policy comparisons paired.
    policy_generator.manual_seed(policy_seed + episode_specs[0][0])

    try:
        while envs:
            with torch.inference_mode():
                logits, values = actor(state_history, action_history)
                distribution = Categorical(logits=logits)
                entropies = distribution.entropy()
                if policy == "greedy":
                    actions = logits.argmax(dim=-1)
                else:
                    actions = torch.multinomial(
                        distribution.probs, 1, generator=policy_generator
                    ).squeeze(-1)
            actions_cpu = actions.cpu().numpy()
            entropies_cpu = entropies.float().cpu().numpy()
            values_cpu = values.float().cpu().numpy()

            keep_positions: list[int] = []
            keep_envs = []
            keep_taps = []
            next_observations = []
            for position, (env, tap, action) in enumerate(
                zip(envs, taps, actions_cpu)
            ):
                record = records[active_records[position]]
                _, reward, terminated, truncated, _ = env.step(int(action))
                record["return"] += float(reward)
                record["length"] += 1
                record["action_counts"][int(action)] += 1
                record["reward_event_count"] += int(float(reward) != 0.0)
                record["policy_entropy_sum"] += float(entropies_cpu[position])
                record["value_sum"] += float(values_cpu[position])
                done = bool(terminated or truncated)
                if record["length"] >= max_episode_steps and not done:
                    raise RuntimeError(
                        f"Episode {record['episode_index']} exceeded "
                        f"--max-episode-steps={max_episode_steps}"
                    )
                if done:
                    record["terminated"] = bool(terminated)
                    record["truncated"] = bool(truncated)
                    env.close()
                else:
                    if tap.last_observation is None:
                        raise RuntimeError("Raw observation tap was empty after step")
                    keep_positions.append(position)
                    keep_envs.append(env)
                    keep_taps.append(tap)
                    next_observations.append(
                        resize_dataset_observation(tap.last_observation)
                    )

            if not keep_positions:
                envs = []
                break

            keep = torch.as_tensor(keep_positions, device=device, dtype=torch.long)
            state_history = [state.index_select(0, keep) for state in state_history]
            action_history = [action.index_select(0, keep) for action in action_history]
            executed_actions = actions.index_select(0, keep)
            next_state = world.encode_one_frame(np.stack(next_observations))
            state_history.append(next_state)
            action_history.append(executed_actions)
            if len(state_history) > actor.context_size:
                state_history = state_history[-actor.context_size :]
                action_history = action_history[-(actor.context_size - 1) :]
            active_records = [active_records[position] for position in keep_positions]
            envs = keep_envs
            taps = keep_taps
    finally:
        for env in envs:
            env.close()

    for record in records:
        length = max(1, int(record["length"]))
        record["policy_entropy_mean"] = record.pop("policy_entropy_sum") / length
        record["value_mean"] = record.pop("value_sum") / length
    return records


def evaluate_checkpoint(
    world: FrozenWorldModel,
    actor: LatentActorCritic,
    episode_specs: Sequence[tuple[int, int, int]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    started = time.time()
    for start in range(0, len(episode_specs), args.episode_batch_size):
        batch = episode_specs[start : start + args.episode_batch_size]
        records.extend(
            evaluate_batch(
                world,
                actor,
                batch,
                device,
                args.policy,
                args.policy_seed,
                args.max_episode_steps,
            )
        )
        partial = summarize(records, 0, args.policy_seed)
        print(
            f"episodes={len(records)}/{len(episode_specs)} "
            f"mean_return={partial['mean_return']:.3f} "
            f"mean_length={partial['mean_episode_length']:.1f} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    summary = summarize(records, args.bootstrap_samples, args.policy_seed)
    summary["elapsed_seconds"] = time.time() - started
    return sorted(records, key=lambda item: item["episode_index"]), summary


def nfwm_encoding_noise(payload: dict) -> bool:
    """Honor stored inference semantics; never silently alter legacy actors."""
    value = payload.get("config", {}).get("nfwm_encode_noise", False)
    if not isinstance(value, bool):
        raise ValueError("Invalid NFWM encoder-noise checkpoint metadata")
    return value


def main(args: argparse.Namespace) -> None:
    configure_atari_environment(
        args.game,
        args.rom_opponent_noise_epsilon,
        args.rom_opponent_rom_path,
    )
    if args.num_episodes <= 0 or args.episode_batch_size <= 0:
        raise ValueError("num-episodes and episode-batch-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    world_checkpoint = args.world_model_checkpoint.resolve()
    if not world_checkpoint.is_file():
        raise FileNotFoundError(world_checkpoint)
    actor_paths = actor_checkpoint_paths(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Non-empty output directory; pass --overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.policy_seed)
    np.random.seed(args.policy_seed)
    torch.manual_seed(args.policy_seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.policy_seed)

    world_hash = sha256(world_checkpoint)
    model, model_info = load_model(args.model, world_checkpoint, device)
    model.eval().requires_grad_(False)
    world = FrozenWorldModel(args.model, model, device)

    # Explicit and recorded no-op counts make starts exactly paired across models.
    episode_specs = []
    for episode_index in range(args.num_episodes):
        env_seed = args.seed_start + episode_index
        noop_rng = np.random.default_rng(env_seed ^ 0x5EED5EED)
        noop_count = int(noop_rng.integers(1, 31))
        episode_specs.append((episode_index, env_seed, noop_count))

    configuration = {
        "nfwm_encoding_noise_contract": "Use actor checkpoint config.nfwm_encode_noise; legacy missing field means clean encoding",
        "nfwm_encoding_noise_rng": "Reset per checkpoint to policy_seed; episode batching recorded for reproducibility",
        "schema_version": f"{args.game}-real-env-closed-loop-eval-v1",
        "game": args.game,
        "model": args.model,
        "world_model_checkpoint": str(world_checkpoint),
        "world_model_checkpoint_sha256": world_hash,
        "world_model_info": model_info,
        "actor_checkpoints": [str(path) for path in actor_paths],
        "environment": {
            "id": f"ALE/{args.game.title()}-v5",
            "frameskip": 5,
            "repeat_action_probability": 0.0,
            "full_action_space": args.rom_opponent_noise_epsilon is not None,
            "mode": (
                "Game 2 live + Game 1 ROM CPU state bridge"
                if args.rom_opponent_noise_epsilon is not None
                else "native single-player"
            ),
            "rom_opponent_noise_epsilon": args.rom_opponent_noise_epsilon,
            "reset": (
                "explicit paired 1..30 no-ops followed by FIRE reset"
                if args.game == "boxing"
                else "explicit paired 1..30 no-ops; FIRE remains a policy action"
            ),
            "observation": "raw ALE RGB resized directly to 96x96 with INTER_AREA",
            "reward": "unclipped immediate ALE rewards summed over the full real episode",
        },
        "closed_loop": (
            "Every action is followed by a real ALE transition and a newly encoded "
            "real observation; only the latest three real latents and two executed "
            "actions are retained. Predictor, reward head, and termination head are unused."
        ),
        "policy": args.policy,
        "episode_specs": [
            {"episode_index": index, "environment_seed": seed, "noop_count": noops}
            for index, seed, noops in episode_specs
        ],
        "selection_metric": args.selection_metric,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    atomic_json(output_dir / "config.json", configuration)

    checkpoint_results = []
    overall_started = time.time()
    for checkpoint_index, actor_path in enumerate(actor_paths, start=1):
        payload = torch.load(actor_path, map_location="cpu", weights_only=False)
        if payload.get("schema_version") != "frozen-world-model-latent-actor-critic-v1":
            raise ValueError(f"Unsupported actor checkpoint schema: {actor_path}")
        if payload["model_name"] != args.model:
            raise ValueError(f"Actor model mismatch in {actor_path}")
        if payload["world_model_checkpoint_sha256"] != world_hash:
            raise ValueError(f"Actor was trained with a different world model: {actor_path}")
        actor = actor_from_payload(payload, device)
        # New actors use the SAME noisy real encoder as head/BC/policy training.
        # Historical comparison actors retain their original clean-input contract.
        world.nfwm_encode_noise = nfwm_encoding_noise(payload)
        torch.manual_seed(args.policy_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.policy_seed)
        update = int(payload["update"])
        actor_hash = sha256(actor_path)
        del payload
        checkpoint_dir = output_dir / f"update_{update:06d}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{checkpoint_index}/{len(actor_paths)}] evaluating update={update} "
            f"checkpoint={actor_path}",
            flush=True,
        )
        records, summary = evaluate_checkpoint(
            world, actor, episode_specs, args, device
        )
        summary.update(
            {
                "model": args.model,
                "actor_update": update,
                "actor_checkpoint": str(actor_path),
                "actor_checkpoint_sha256": actor_hash,
                "nfwm_encode_noise": world.nfwm_encode_noise if args.model == "nfwm" else None,
                "policy": args.policy,
            }
        )
        with (checkpoint_dir / "episodes.jsonl").open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        atomic_json(checkpoint_dir / "summary.json", summary)
        checkpoint_results.append(summary)
        del actor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ranked = sorted(
        checkpoint_results,
        key=lambda item: (item[args.selection_metric], item["actor_update"]),
        reverse=True,
    )
    manifest = {
        "model": args.model,
        "selection_metric": args.selection_metric,
        "selected": ranked[0],
        "ranking": ranked,
        "total_elapsed_seconds": time.time() - overall_started,
    }
    atomic_json(output_dir / "results.json", manifest)
    (output_dir / "COMPLETE").write_text("complete\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(parse_args())
