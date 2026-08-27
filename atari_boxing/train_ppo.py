#!/usr/bin/env python3
"""CleanRL Atari PPO with exact ALE dynamics and ten distributed checkpoints.

The PPO rollout/update logic follows CleanRL's official ppo_atari.py at
fe8d8a03c41a7ef5b523e2e354bd01c363e786bb. The intentional environment
change is documented in boxing_dataset.envs: ALE performs frameskip=5, so the
upstream MaxAndSkipEnv(skip=4) is not applied.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from boxing_dataset import ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY
from boxing_dataset.cleanrl_agent import Agent
from boxing_dataset.envs import assert_exact_ale_configuration, make_training_env

CLEANRL_COMMIT = "fe8d8a03c41a7ef5b523e2e354bd01c363e786bb"


@dataclass
class Args:
    output_dir: Path = Path("artifacts/boxing_ppo_seed1")
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    torch_num_threads: int = 1
    total_timesteps: int = 10_000_000
    learning_rate: float = 2.5e-4
    num_envs: int = 8
    async_vector_env: bool = False
    num_steps: int = 128
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    num_checkpoints: int = 10
    use_episodic_life: bool = True
    overwrite: bool = False


def jsonable_args(args: Args) -> dict[str, Any]:
    result = asdict(args)
    result["output_dir"] = str(args.output_dir.resolve())
    return result


def episode_records(infos: dict[str, Any]) -> list[tuple[float, int]]:
    """Read RecordEpisodeStatistics under Gymnasium vector info conventions."""

    records: list[tuple[float, int]] = []
    if "final_info" in infos:
        final_info = infos["final_info"]
        if isinstance(final_info, dict):
            # Gymnasium 1.3 uses a vectorized dict-of-arrays for final_info.
            records.extend(episode_records(final_info))
        else:
            # Gymnasium <=0.29 used an object array/list of per-env dicts.
            mask = infos.get("_final_info", np.ones(len(final_info), dtype=bool))
            for valid, info in zip(mask, final_info):
                if valid and info is not None:
                    records.extend(episode_records(info))
    if "episode" in infos:
        episode = infos["episode"]
        if isinstance(episode, dict):
            returns = np.atleast_1d(episode["r"])
            lengths = np.atleast_1d(episode["l"])
            mask = np.atleast_1d(infos.get("_episode", np.ones_like(returns, dtype=bool)))
            records.extend(
                (float(ret), int(length)) for ret, length, valid in zip(returns, lengths, mask) if valid
            )
    return records


def save_checkpoint(
    path: Path,
    agent: Agent,
    optimizer: optim.Optimizer,
    args: Args,
    checkpoint_id: int,
    global_step: int,
    iteration: int,
    returns: deque[float],
    lengths: deque[int],
    action_count: int,
) -> dict[str, Any]:
    state = {
        "agent_state_dict": {key: value.detach().cpu() for key, value in agent.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "checkpoint_id": checkpoint_id,
        "global_step": global_step,
        "iteration": iteration,
        "seed": args.seed,
        "num_actions": action_count,
        "env_id": ENV_ID,
        "frameskip": FRAME_SKIP,
        "repeat_action_probability": REPEAT_ACTION_PROBABILITY,
        "cleanrl_commit": CLEANRL_COMMIT,
        "args": jsonable_args(args),
        "recent_episode_returns": list(returns),
        "recent_episode_lengths": list(lengths),
    }
    torch.save(state, path)
    return {
        "checkpoint_id": checkpoint_id,
        "global_step": global_step,
        "path": str(path.resolve()),
        "seed": args.seed,
        "recent_episode_return_mean": float(np.mean(returns)) if returns else None,
        "recent_episode_length_mean": float(np.mean(lengths)) if lengths else None,
        "episodes_in_window": len(returns),
    }


def main(args: Args) -> None:
    batch_size = args.num_envs * args.num_steps
    assert batch_size % args.num_minibatches == 0
    minibatch_size = batch_size // args.num_minibatches
    num_iterations = args.total_timesteps // batch_size
    assert num_iterations >= args.num_checkpoints, (
        f"Need at least {args.num_checkpoints} PPO iterations to create distinct checkpoints"
    )
    actual_total_steps = num_iterations * batch_size
    checkpoint_iterations = [math.ceil(num_iterations * i / args.num_checkpoints) for i in range(1, args.num_checkpoints + 1)]
    assert len(set(checkpoint_iterations)) == args.num_checkpoints

    output_dir = args.output_dir.resolve()
    checkpoint_dir = output_dir / "checkpoints"
    if checkpoint_dir.exists() and any(checkpoint_dir.glob("checkpoint_*.pt")) and not args.overwrite:
        raise FileExistsError(f"Checkpoints already exist in {checkpoint_dir}; pass --overwrite to replace the run")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for old_checkpoint in checkpoint_dir.glob("checkpoint_*.pt"):
            old_checkpoint.unlink()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_num_threads)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = not args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    vector_env_class = gym.vector.AsyncVectorEnv if args.async_vector_env else gym.vector.SyncVectorEnv
    try:
        autoreset_mode = gym.vector.AutoresetMode.SAME_STEP
        envs = vector_env_class(
            [lambda i=i: make_training_env(args.seed + i, args.use_episodic_life) for i in range(args.num_envs)],
            autoreset_mode=autoreset_mode,
        )
    except (AttributeError, TypeError):
        envs = vector_env_class(
            [lambda i=i: make_training_env(args.seed + i, args.use_episodic_life) for i in range(args.num_envs)]
        )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete)
    assert envs.single_observation_space.shape == (4, 84, 84)
    if hasattr(envs, "envs"):
        assert_exact_ale_configuration(envs.envs[0])
    action_count = int(envs.single_action_space.n)

    metadata = {
        "created_unix": time.time(),
        "device": str(device),
        "cleanrl_commit": CLEANRL_COMMIT,
        "actual_total_steps": actual_total_steps,
        "checkpoint_iterations": checkpoint_iterations,
        "args": jsonable_args(args),
    }
    (output_dir / "training_config.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    writer = SummaryWriter(output_dir / "tensorboard")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in jsonable_args(args).items()))
    metrics_file = (output_dir / "episodes.csv").open("w", newline="")
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=["global_step", "episodic_return", "episodic_length"])
    metrics_writer.writeheader()

    agent = Agent(action_count).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs), device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    start_time = time.time()
    next_obs_np, _ = envs.reset(seed=[args.seed + i for i in range(args.num_envs)])
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    recent_returns: deque[float] = deque(maxlen=100)
    recent_lengths: deque[int] = deque(maxlen=100)
    checkpoint_manifest: list[dict[str, Any]] = []
    checkpoint_by_iteration = {iteration: i for i, iteration in enumerate(checkpoint_iterations)}

    try:
        for iteration in range(1, num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate

            for step in range(args.num_steps):
                global_step += args.num_envs
                obs[step] = next_obs
                dones[step] = next_done
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values[step] = value.flatten()
                actions[step] = action
                logprobs[step] = logprob
                next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                next_done_np = np.logical_or(terminations, truncations)
                rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(next_done_np, dtype=torch.float32, device=device)
                for episodic_return, episodic_length in episode_records(infos):
                    recent_returns.append(episodic_return)
                    recent_lengths.append(episodic_length)
                    metrics_writer.writerow(
                        {"global_step": global_step, "episodic_return": episodic_return, "episodic_length": episodic_length}
                    )
                    writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                    writer.add_scalar("charts/episodic_length", episodic_length, global_step)

            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards)
                lastgaelam = 0.0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values

            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values.reshape(-1)
            b_inds = np.arange(batch_size)
            clipfracs: list[float] = []
            approx_kl = torch.tensor(0.0, device=device)
            old_approx_kl = torch.tensor(0.0, device=device)

            for _ in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                    mb_advantages = b_advantages[mb_inds]
                    if args.norm_adv:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    newvalue = newvalue.view(-1)
                    if args.clip_vloss:
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                        )
                        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - b_returns[mb_inds]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                    entropy_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                if args.target_kl is not None and approx_kl > args.target_kl:
                    break

            y_pred, y_true = b_values.detach().cpu().numpy(), b_returns.detach().cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            sps = int(global_step / max(time.time() - start_time, 1e-9))
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
            writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)), global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)

            if iteration in checkpoint_by_iteration:
                checkpoint_id = checkpoint_by_iteration[iteration]
                path = checkpoint_dir / f"checkpoint_{checkpoint_id:02d}_step_{global_step:09d}.pt"
                entry = save_checkpoint(
                    path, agent, optimizer, args, checkpoint_id, global_step, iteration,
                    recent_returns, recent_lengths, action_count,
                )
                checkpoint_manifest.append(entry)
                manifest = {
                    "environment": ENV_ID,
                    "frameskip": FRAME_SKIP,
                    "repeat_action_probability": REPEAT_ACTION_PROBABILITY,
                    "seed": args.seed,
                    "cleanrl_commit": CLEANRL_COMMIT,
                    "checkpoints": checkpoint_manifest,
                }
                (output_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
                print(f"saved checkpoint {checkpoint_id:02d} at step {global_step:,}; SPS={sps}", flush=True)
            elif iteration == 1 or iteration % max(1, num_iterations // 100) == 0:
                mean_return = float(np.mean(recent_returns)) if recent_returns else float("nan")
                print(
                    f"iteration={iteration}/{num_iterations} step={global_step:,} SPS={sps} "
                    f"recent_return={mean_return:.2f}", flush=True
                )
    finally:
        metrics_file.flush()
        metrics_file.close()
        writer.close()
        envs.close()

    assert len(checkpoint_manifest) == args.num_checkpoints
    print(f"training complete: {actual_total_steps:,} transitions, {len(checkpoint_manifest)} checkpoints")


if __name__ == "__main__":
    main(tyro.cli(Args))
