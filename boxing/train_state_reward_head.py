#!/usr/bin/env python3
"""Train a reward/termination probe on a frozen model's encoder-output latent."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from model_adapters import FrozenWorldModel, load_model
from state_reward_head import StateRewardTerminationHead


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("nfwm", "lewm", "smwm"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--val-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--reward-weight", type=float, default=1.0)
    parser.add_argument("--termination-weight", type=float, default=1.0)
    parser.add_argument("--termination-pos-weight", type=float, default=1000.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--natural-val-size", type=int, default=8192)
    parser.add_argument("--terminal-negative-ratio", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


class StateRewardTransitionDataset(Dataset):
    """Return (observation[t+1], reward[t], done[t]) and nothing action-related."""

    def __init__(self, path: Path, expected_split: str) -> None:
        self.path = path.resolve()
        self._h5: h5py.File | None = None
        with h5py.File(self.path, "r") as h5:
            if str(h5.attrs.get("schema_version")) != "boxing-rgb-episodes-v1":
                raise ValueError(f"Unsupported dataset: {h5.attrs.get('schema_version')}")
            if str(h5.attrs.get("split")) != expected_split:
                raise ValueError(f"Expected split={expected_split}, got {h5.attrs.get('split')}")
            if int(h5.attrs.get("frameskip", -1)) != 5:
                raise ValueError("State-head dataset must use frameskip=5")
            self.episode_names = sorted(h5["episodes"])
            self.lengths = np.asarray(
                [h5["episodes"][name]["actions"].shape[0] for name in self.episode_names],
                dtype=np.int64,
            )
        self.cumulative_ends = np.cumsum(self.lengths, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.cumulative_ends[-1])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(
                self.path, "r", swmr=True, rdcc_nbytes=256 * 1024 * 1024
            )
        return self._h5

    def locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.cumulative_ends, index)
        start = 0 if episode == 0 else int(self.cumulative_ends[episode - 1])
        return episode, int(index - start)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode, transition = self.locate(index)
        group = self._file()["episodes"][self.episode_names[episode]]
        done = bool(group["terminated"][transition] or group["truncated"][transition])
        return {
            "pixels": torch.from_numpy(group["observations"][transition + 1]).permute(2, 0, 1),
            "reward": torch.tensor(group["rewards"][transition], dtype=torch.float32),
            "termination": torch.tensor(done, dtype=torch.float32),
        }

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, torch.Tensor]]:
        locations = [self.locate(int(index)) for index in indices]
        results: list[dict[str, torch.Tensor] | None] = [None] * len(locations)
        by_episode: dict[int, list[tuple[int, int]]] = {}
        for position, (episode, transition) in enumerate(locations):
            by_episode.setdefault(episode, []).append((position, transition))
        h5 = self._file()
        for episode, members in by_episode.items():
            positions = [member[0] for member in members]
            transitions = np.asarray([member[1] for member in members], dtype=np.int64)
            group = h5["episodes"][self.episode_names[episode]]
            unique, inverse = np.unique(transitions, return_inverse=True)
            pixels_block = group["observations"][unique + 1]
            reward_block = group["rewards"][unique]
            done_block = np.logical_or(
                group["terminated"][unique], group["truncated"][unique]
            )
            pixels = torch.from_numpy(pixels_block[inverse]).permute(0, 3, 1, 2)
            rewards = torch.from_numpy(reward_block[inverse]).float()
            terminations = torch.from_numpy(done_block[inverse]).float()
            for local, position in enumerate(positions):
                results[position] = {
                    "pixels": pixels[local],
                    "reward": rewards[local],
                    "termination": terminations[local],
                }
        return results  # type: ignore[return-value]

    def terminal_indices(self) -> list[int]:
        result = []
        offset = 0
        with h5py.File(self.path, "r") as h5:
            for name, length in zip(self.episode_names, self.lengths):
                group = h5["episodes"][name]
                done = np.logical_or(group["terminated"][:], group["truncated"][:])
                result.extend(offset + int(index) for index in np.flatnonzero(done))
                offset += int(length)
        return result


class ShuffledContiguousBatchSampler(Sampler[list[int]]):
    def __init__(self, length: int, batch_size: int, seed: int) -> None:
        self.length = int(length)
        self.batch_size = int(batch_size)
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.length // self.batch_size

    def __iter__(self):
        batches = len(self)
        for batch_index in torch.randperm(batches, generator=self.generator).tolist():
            start = batch_index * self.batch_size
            yield list(range(start, start + self.batch_size))


class FixedBatchSampler(Sampler[list[int]]):
    def __init__(self, indices: Sequence[int], batch_size: int) -> None:
        ordered = sorted(int(index) for index in indices)
        self.batches = [
            ordered[start : start + batch_size]
            for start in range(0, len(ordered), batch_size)
        ]

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        yield from self.batches


def make_validation_indices(
    dataset: StateRewardTransitionDataset,
    natural_size: int,
    negative_ratio: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    natural = rng.choice(len(dataset), size=min(natural_size, len(dataset)), replace=False)
    positives = np.asarray(dataset.terminal_indices(), dtype=np.int64)
    positive_set = set(positives.tolist())
    negative_target = min(len(dataset) - len(positives), len(positives) * negative_ratio)
    negatives: set[int] = set()
    while len(negatives) < negative_target:
        candidates = rng.integers(0, len(dataset), size=max(negative_target * 2, 1))
        negatives.update(
            int(index)
            for index in candidates
            if int(index) not in positive_set
        )
    focused = np.concatenate([positives, np.asarray(sorted(negatives)[:negative_target])])
    rng.shuffle(focused)
    return natural.tolist(), focused.tolist()


def encode_batch(
    world: FrozenWorldModel,
    pixels: torch.Tensor,
) -> torch.Tensor:
    observations = pixels.permute(0, 2, 3, 1).contiguous().numpy()
    return world.encode_frames(observations[:, None])[0]


def binary_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    order = np.argsort(-probabilities)
    sorted_targets = targets[order]
    positives = int(targets.sum())
    negatives = len(targets) - positives
    if positives and negatives:
        ranks = np.empty(len(probabilities), dtype=np.float64)
        ranks[np.argsort(probabilities)] = np.arange(1, len(probabilities) + 1)
        rank_sum = ranks[targets.astype(bool)].sum()
        auroc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    else:
        auroc = math.nan
    if positives:
        precision_at_k = np.cumsum(sorted_targets) / np.arange(1, len(targets) + 1)
        average_precision = float((precision_at_k * sorted_targets).sum() / positives)
    else:
        average_precision = math.nan
    predicted = probabilities >= 0.5
    tp = int(np.logical_and(predicted, targets == 1).sum())
    fp = int(np.logical_and(predicted, targets == 0).sum())
    fn = int(np.logical_and(~predicted, targets == 1).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {
        "auroc": float(auroc),
        "average_precision": average_precision,
        "f1_at_0.5": float(f1),
        "mean_probability": float(probabilities.mean()),
        "positive_fraction": float(targets.mean()),
    }


@torch.no_grad()
def evaluate_loader(
    head: StateRewardTerminationHead,
    world: FrozenWorldModel,
    loader: DataLoader,
    device: torch.device,
    prefix: str,
    pos_weight: float,
) -> dict[str, float]:
    head.eval()
    rewards = []
    reward_targets = []
    logits = []
    termination_targets = []
    for batch in loader:
        state = encode_batch(world, batch["pixels"])
        prediction = head(state)
        rewards.append(prediction["reward"].float().cpu())
        reward_targets.append(batch["reward"].float().cpu())
        logits.append(prediction["termination_logit"].float().cpu())
        termination_targets.append(batch["termination"].float().cpu())
    predicted_reward = torch.cat(rewards)
    target_reward = torch.cat(reward_targets)
    termination_logit = torch.cat(logits)
    target_termination = torch.cat(termination_targets)
    error = predicted_reward - target_reward
    event = target_reward != 0
    metrics = {
        f"{prefix}_reward_smooth_l1": float(
            F.smooth_l1_loss(predicted_reward, target_reward)
        ),
        f"{prefix}_reward_mae": float(error.abs().mean()),
        f"{prefix}_reward_rmse": float(error.square().mean().sqrt()),
        f"{prefix}_reward_event_mae": (
            float(error[event].abs().mean()) if event.any() else math.nan
        ),
        f"{prefix}_reward_event_fraction": float(event.float().mean()),
        f"{prefix}_termination_bce": float(
            F.binary_cross_entropy_with_logits(
                termination_logit,
                target_termination,
                pos_weight=target_termination.new_tensor(pos_weight),
            )
        ),
    }
    for name, value in binary_metrics(
        termination_logit.numpy(), target_termination.numpy()
    ).items():
        metrics[f"{prefix}_termination_{name}"] = value
    head.train()
    return metrics


def checkpoint_payload(
    *,
    head: StateRewardTerminationHead,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    update: int,
    best_validation_objective: float,
    args: argparse.Namespace,
    state_shape: tuple[int, ...],
    world_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": "frozen-boxing-wm-state-reward-head-v1",
        "model_name": args.model,
        "update": update,
        "best_validation_objective": best_validation_objective,
        "world_model_checkpoint": str(args.checkpoint.resolve()),
        "world_model_checkpoint_sha256": world_hash,
        "train_dataset": str(args.train_dataset.resolve()),
        "val_dataset": str(args.val_dataset.resolve()),
        "state_shape": list(state_shape),
        "head_config": head.configuration(),
        "input_contract": (
            "model.encode(current_observation)['emb']; no transformer-layer hook, "
            "no action, and no state history"
        ),
        "target_alignment": (
            "model.encode(observation[t+1])['emb'] -> reward[t], termination[t]"
        ),
        "predictor_usage": "never called during state-head training",
        "head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "args": vars(args)
        | {
            "checkpoint": str(args.checkpoint.resolve()),
            "train_dataset": str(args.train_dataset.resolve()),
            "val_dataset": str(args.val_dataset.resolve()),
            "output_dir": str(args.output_dir.resolve()),
        },
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def main() -> None:
    args = parse_args()
    if args.updates <= 0 or args.batch_size <= 1:
        raise ValueError("updates must be positive and batch-size must exceed one")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    # load_model prepares a repository by changing the process working directory.
    # Resolve every user path before that side effect so relative CLI paths retain
    # their original meaning.
    args.checkpoint = args.checkpoint.resolve()
    args.train_dataset = args.train_dataset.resolve()
    args.val_dataset = args.val_dataset.resolve()
    args.output_dir = args.output_dir.resolve()
    device = torch.device(args.device)
    output_dir = args.output_dir
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "COMPLETE").exists() and not args.resume:
        raise FileExistsError(f"Completed state-head run exists: {output_dir}")
    if (output_dir / "metrics.jsonl").exists() and not args.resume:
        raise FileExistsError(f"State-head run exists; use --resume: {output_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    world_hash = sha256(args.checkpoint)
    model, model_info = load_model(args.model, args.checkpoint, device)
    model.eval().requires_grad_(False)
    frozen_parameters = list(model.parameters())
    world = FrozenWorldModel(args.model, model, device)
    train_set = StateRewardTransitionDataset(args.train_dataset, "train")
    val_set = StateRewardTransitionDataset(args.val_dataset, "test")
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_sampler=ShuffledContiguousBatchSampler(
            len(train_set), args.batch_size, args.seed
        ),
        **loader_kwargs,
    )
    natural_indices, focused_indices = make_validation_indices(
        val_set,
        args.natural_val_size,
        args.terminal_negative_ratio,
        args.seed + 1,
    )
    natural_loader = DataLoader(
        val_set,
        batch_sampler=FixedBatchSampler(natural_indices, args.batch_size),
        **loader_kwargs,
    )
    focused_loader = DataLoader(
        val_set,
        batch_sampler=FixedBatchSampler(focused_indices, args.batch_size),
        **loader_kwargs,
    )

    first_batch = next(iter(train_loader))
    first_state = encode_batch(world, first_batch["pixels"])
    state_shape = tuple(first_state.shape[1:])
    head = StateRewardTerminationHead(
        input_dim=int(first_state.shape[-1]), hidden_dim=args.head_hidden_dim
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.updates, eta_min=args.min_learning_rate
    )
    start_update = 1
    best_validation_objective = math.inf
    last_checkpoint = checkpoint_dir / "last.pt"
    if args.resume and last_checkpoint.is_file():
        payload = torch.load(last_checkpoint, map_location=device, weights_only=False)
        if payload["world_model_checkpoint_sha256"] != world_hash:
            raise ValueError("Resume state head belongs to a different world model")
        head.load_state_dict(payload["head_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        start_update = int(payload["update"]) + 1
        best_validation_objective = float(payload["best_validation_objective"])

    configuration = {
        "schema_version": "frozen-boxing-wm-state-reward-head-config-v1",
        "model_name": args.model,
        "world_model_checkpoint": str(args.checkpoint.resolve()),
        "world_model_checkpoint_sha256": world_hash,
        "world_model_info": model_info,
        "train_dataset": str(args.train_dataset.resolve()),
        "val_dataset": str(args.val_dataset.resolve()),
        "train_transitions": len(train_set),
        "val_transitions": len(val_set),
        "natural_validation_examples": len(natural_indices),
        "terminal_focused_validation_examples": len(focused_indices),
        "state_shape": list(state_shape),
        "head": head.configuration(),
        "head_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "world_model_parameters_frozen": sum(parameter.numel() for parameter in frozen_parameters),
        "optimizer_parameters": "state reward/termination head only",
        "predictor_usage": "never called during state-head training",
        "target_alignment": (
            "model.encode(observation[t+1])['emb'] -> reward[t], termination[t]"
        ),
        "latent_source": (
            "encoder output key 'emb'; no hook into a transformer hidden layer"
        ),
        "gradient_boundary": "world model inference_mode; state detached before probe",
        "args": vars(args)
        | {
            "checkpoint": str(args.checkpoint.resolve()),
            "train_dataset": str(args.train_dataset.resolve()),
            "val_dataset": str(args.val_dataset.resolve()),
            "output_dir": str(output_dir),
        },
    }
    atomic_json(output_dir / "config.json", configuration)
    print(json.dumps(configuration, indent=2, sort_keys=True), flush=True)

    metrics_path = output_dir / "metrics.jsonl"
    train_iterator = iter(train_loader)
    accumulator = {"loss": 0.0, "reward_loss": 0.0, "termination_loss": 0.0, "grad_norm": 0.0}
    accumulator_steps = 0
    started = time.time()
    last_update = start_update - 1
    try:
        for update in range(start_update, args.updates + 1):
            try:
                batch = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                batch = next(train_iterator)
            state = encode_batch(world, batch["pixels"])
            reward_target = batch["reward"].to(device, non_blocking=True)
            termination_target = batch["termination"].to(device, non_blocking=True)
            prediction = head(state)
            reward_loss = F.smooth_l1_loss(prediction["reward"], reward_target)
            termination_loss = F.binary_cross_entropy_with_logits(
                prediction["termination_logit"],
                termination_target,
                pos_weight=termination_target.new_tensor(args.termination_pos_weight),
            )
            loss = (
                args.reward_weight * reward_loss
                + args.termination_weight * termination_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            last_update = update
            accumulator["loss"] += float(loss.detach())
            accumulator["reward_loss"] += float(reward_loss.detach())
            accumulator["termination_loss"] += float(termination_loss.detach())
            accumulator["grad_norm"] += float(grad_norm)
            accumulator_steps += 1

            should_validate = (
                update == 1
                or update % args.validate_every == 0
                or update == args.updates
            )
            if should_validate:
                natural = evaluate_loader(
                    head,
                    world,
                    natural_loader,
                    device,
                    "natural_val",
                    args.termination_pos_weight,
                )
                focused = evaluate_loader(
                    head,
                    world,
                    focused_loader,
                    device,
                    "terminal_val",
                    args.termination_pos_weight,
                )
                objective = (
                    natural["natural_val_reward_smooth_l1"]
                    + natural["natural_val_termination_bce"]
                )
                metrics = {
                    "update": update,
                    "elapsed_seconds": time.time() - started,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train_loss": accumulator["loss"] / accumulator_steps,
                    "train_reward_loss": accumulator["reward_loss"] / accumulator_steps,
                    "train_termination_loss": accumulator["termination_loss"] / accumulator_steps,
                    "grad_norm": accumulator["grad_norm"] / accumulator_steps,
                    "validation_objective": objective,
                    "world_model_gradients": sum(
                        parameter.grad is not None for parameter in frozen_parameters
                    ),
                    **natural,
                    **focused,
                }
                if metrics["world_model_gradients"]:
                    raise RuntimeError("Detected gradients on frozen world-model parameters")
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(metrics, sort_keys=True) + "\n")
                atomic_json(output_dir / "latest_metrics.json", metrics)
                print(json.dumps(metrics, sort_keys=True), flush=True)
                accumulator = {key: 0.0 for key in accumulator}
                accumulator_steps = 0

                improved = objective < best_validation_objective
                if improved:
                    best_validation_objective = objective
                payload = checkpoint_payload(
                    head=head,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    update=update,
                    best_validation_objective=best_validation_objective,
                    args=args,
                    state_shape=state_shape,
                    world_hash=world_hash,
                )
                atomic_torch_save(last_checkpoint, payload)
                if improved:
                    atomic_torch_save(checkpoint_dir / "best.pt", payload)
                if update % args.checkpoint_every == 0 or update == args.updates:
                    atomic_torch_save(
                        checkpoint_dir / f"state_head_update_{update:06d}.pt", payload
                    )

        (output_dir / "COMPLETE").write_text(
            f"completed_update={args.updates}\n"
            f"best_validation_objective={best_validation_objective:.9f}\n"
            f"elapsed_seconds={time.time() - started:.6f}\n"
        )
    except BaseException:
        (output_dir / "FAILED").write_text(f"last_update={last_update}\n")
        raise


if __name__ == "__main__":
    main()
