#!/usr/bin/env python3
"""Train only predictor reward/termination outputs on the frozen final World Model."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
NFWM_DIR = REPO_ROOT / "nfwm"
for directory in (SCRIPT_DIR, REPO_ROOT, NFWM_DIR, REPO_ROOT / 'boxing'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from boxing_data import (  # noqa: E402
    BoxingDataset,
    LocalityBatchSampler,
    make_boxing_validation_loaders,
)
from boxing.stochastic.reward_heads import SCHEMA_VERSION, reset_predictor_head, predictor_head
from boxing.model_adapters import IMAGENET_MEAN, IMAGENET_STD, load_model
from boxing.stochastic.validation_partition import PARTITION_SEED, restrict_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("nfwm", "lewm", "smwm"), required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--val-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-learning-rate", type=float, default=5e-7)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--termination-pos-weight", type=float, default=1000.0)
    parser.add_argument(
        "--nfwm-noisy-frame-probability", type=float, default=1.0,
        help="Fraction of NFWM head-training frames encoded with the WM's pixel/register noise; 0 reproduces legacy clean-only heads.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--natural-val-size", type=int, default=1280)
    parser.add_argument("--terminal-negative-ratio", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--validation-partition-seed", type=int, default=PARTITION_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Testing-only cap applied independently in each epoch.",
    )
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


def validate_dataset(path: Path, split: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as h5:
        if str(h5.attrs.get("schema_version")) != "boxing-rgb-episodes-v1":
            raise ValueError(f"Unsupported Boxing dataset schema in {path}")
        if str(h5.attrs.get("split")) != split:
            raise ValueError(f"Expected split={split} for {path}")
        if int(h5.attrs.get("frameskip", -1)) != 5:
            raise ValueError(f"Expected frameskip=5 for {path}")


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def preprocess_pixels(
    model_name: str,
    pixels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    pixels = pixels.to(device, non_blocking=True)
    if model_name == "smwm":
        return pixels
    pixels = pixels.float().div_(255.0)
    if model_name == "lewm":
        mean = IMAGENET_MEAN.to(device=device, dtype=pixels.dtype).unsqueeze(1)
        std = IMAGENET_STD.to(device=device, dtype=pixels.dtype).unsqueeze(1)
        pixels = (pixels - mean) / std
    return pixels


def frozen_latents(
    model_name: str,
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    history_size: int,
    noisy_frame_probability: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    pixels = preprocess_pixels(model_name, batch["pixels"][:, :history_size], device)
    actions = batch["action"][:, :history_size].to(
        device=device, dtype=torch.long, non_blocking=True
    )
    with torch.inference_mode(), autocast_context(device):
        if model_name == "nfwm":
            encoded = model.encode({"pixels": pixels}, force_noise=noisy_frame_probability == 1.0)
            if 0 < noisy_frame_probability < 1:
                noisy = model.encode({"pixels": pixels}, force_noise=True)["emb"]
                mask = torch.rand(
                    *encoded["emb"].shape[:2], 1, 1, device=device
                ) < noisy_frame_probability
                # Both representations encode the same observed frame; only the
                # NFWM noise procedure changes, not the transition's labels.
                encoded["emb"] = torch.where(mask, noisy, encoded["emb"])
        else:
            encoded = model.encode({"pixels": pixels})
        embeddings = encoded["emb"]
        action_embeddings = model.action_encoder(actions)
    # Inference tensors cannot be saved for the probe's parameter gradients.
    return embeddings.clone(), action_embeddings.clone()


def predict_heads(
    model_name: str,
    model: torch.nn.Module,
    embeddings: torch.Tensor,
    action_embeddings: torch.Tensor,
) -> dict[str, dict[str, torch.Tensor]]:
    if model_name == "nfwm":
        predictor = model.predictor(embeddings, action_embeddings)
    else:
        _, predictor = model.predictor(
            embeddings, action_embeddings, return_aux=True
        )
    return {"predictor": predictor}


def losses_for_predictions(
    predictions: dict[str, dict[str, torch.Tensor]],
    reward_target: torch.Tensor,
    termination_target: torch.Tensor,
    pos_weight: float,
) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    for name, prediction in predictions.items():
        losses[f"{name}_reward"] = F.smooth_l1_loss(
            prediction["reward"].float(), reward_target
        )
        losses[f"{name}_termination"] = F.binary_cross_entropy_with_logits(
            prediction["termination_logit"].float(),
            termination_target,
            pos_weight=termination_target.new_tensor(pos_weight),
        )
    losses["total"] = sum(losses.values())
    return losses


def binary_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    logits = logits.float().reshape(-1).cpu()
    targets = targets.float().reshape(-1).cpu()
    probabilities = logits.sigmoid()
    positives = targets.bool()
    negatives = ~positives
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())

    if positive_count and negative_count:
        order = torch.argsort(probabilities)
        ranks = torch.empty_like(probabilities)
        ranks[order] = torch.arange(
            1, len(probabilities) + 1, dtype=probabilities.dtype
        )
        rank_sum = ranks[positives].sum()
        auroc = float(
            (rank_sum - positive_count * (positive_count + 1) / 2)
            / (positive_count * negative_count)
        )
    else:
        auroc = math.nan

    if positive_count:
        descending = targets[torch.argsort(probabilities, descending=True)]
        precision = descending.cumsum(0) / torch.arange(
            1, len(descending) + 1, dtype=descending.dtype
        )
        average_precision = float((precision * descending).sum() / positive_count)
    else:
        average_precision = math.nan

    predicted = probabilities >= 0.5
    tp = int((predicted & positives).sum())
    tn = int((~predicted & negatives).sum())
    fp = int((predicted & negatives).sum())
    fn = int((~predicted & positives).sum())
    return {
        "auroc": auroc,
        "average_precision": average_precision,
        "recall_at_0.5": tp / max(tp + fn, 1),
        "specificity_at_0.5": tn / max(tn + fp, 1),
        "positive_fraction": positive_count / max(len(targets), 1),
        "mean_probability": float(probabilities.mean()),
    }


@torch.no_grad()
def evaluate(
    *,
    model_name: str,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    history_size: int,
    pos_weight: float,
    prefix: str,
    noisy_frame_probability: float = 0.0,
    noise_seed: int = 20260908,
) -> dict[str, float]:
    outputs = {
        name: {"reward": [], "termination_logit": []}
        for name in ("predictor",)
    }
    reward_targets = []
    termination_targets = []
    for batch_index, batch in enumerate(loader):
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(noise_seed + batch_index)
            embeddings, action_embeddings = frozen_latents(
                model_name, model, batch, device, history_size, noisy_frame_probability
            )
        with autocast_context(device):
            predictions = predict_heads(
                model_name, model, embeddings, action_embeddings
            )
        reward_targets.append(batch["reward"][:, :history_size].float())
        termination_targets.append(batch["termination"][:, :history_size].float())
        for name in outputs:
            outputs[name]["reward"].append(predictions[name]["reward"].float().cpu())
            outputs[name]["termination_logit"].append(
                predictions[name]["termination_logit"].float().cpu()
            )

    reward_target = torch.cat(reward_targets)
    termination_target = torch.cat(termination_targets)
    metrics: dict[str, float] = {}
    for name, values in outputs.items():
        reward = torch.cat(values["reward"])
        termination_logit = torch.cat(values["termination_logit"])
        error = reward - reward_target
        event = reward_target != 0
        metrics.update(
            {
                f"{prefix}_{name}_reward_smooth_l1": float(
                    F.smooth_l1_loss(reward, reward_target)
                ),
                f"{prefix}_{name}_reward_mae": float(error.abs().mean()),
                f"{prefix}_{name}_reward_event_mae": (
                    float(error[event].abs().mean()) if event.any() else math.nan
                ),
                f"{prefix}_{name}_termination_bce": float(
                    F.binary_cross_entropy_with_logits(
                        termination_logit,
                        termination_target,
                        pos_weight=termination_target.new_tensor(pos_weight),
                    )
                ),
            }
        )
        for metric_name, value in binary_metrics(
            termination_logit, termination_target
        ).items():
            metrics[f"{prefix}_{name}_termination_{metric_name}"] = value
    return metrics


def checkpoint_payload(
    *,
    model_name: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_validation_objective: float,
    world_checkpoint: Path,
    world_hash: str,
    train_dataset: Path,
    val_dataset: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    head = predictor_head(model)
    return {
        "schema_version": SCHEMA_VERSION,
        "model_name": model_name,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_objective": float(best_validation_objective),
        "validation_partition": args.validation_partition,
        "world_model_checkpoint": str(world_checkpoint),
        "world_model_checkpoint_sha256": world_hash,
        "train_dataset": str(train_dataset),
        "val_dataset": str(val_dataset),
        "predictor_input_contract": (
            "frozen predictor hidden[t] conditioned on z[<=t] and action[<=t]"
        ),
        "target_alignment": "outputs[t] -> reward[t], terminated[t]",
        "truncation_target": "excluded; truncated[t] is not terminated[t]",
        "world_model_mode": "eval; frozen representation with explicit head-training noise augmentation",
        "nfwm_noisy_frame_probability": args.nfwm_noisy_frame_probability,
        "termination_probability_contract": "weighted logits require independently validated probability calibration",
        "optimizer_parameters": "predictor reward/termination output module only",
        "predictor_head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "args": vars(args)
        | {
            "world_model_checkpoint": str(world_checkpoint),
            "train_dataset": str(train_dataset),
            "val_dataset": str(val_dataset),
            "output_dir": str(args.output_dir.resolve()),
        },
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    if not 0 <= args.nfwm_noisy_frame_probability <= 1:
        raise ValueError("nfwm-noisy-frame-probability must be in [0, 1]")
    if args.history_size != 3:
        raise ValueError("This stochastic Boxing experiment uses history_size=3")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    # load_model changes cwd for repositories that use script-style imports.
    world_checkpoint = args.world_model_checkpoint.expanduser().resolve()
    train_dataset = args.train_dataset.expanduser().resolve()
    val_dataset = args.val_dataset.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    args.output_dir = output_dir
    if not world_checkpoint.is_file():
        raise FileNotFoundError(world_checkpoint)
    validate_dataset(train_dataset, "train")
    validate_dataset(val_dataset, "test")

    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "COMPLETE").exists() and not args.resume:
        raise FileExistsError(f"Completed reward-head run exists: {output_dir}")
    if (output_dir / "metrics.jsonl").exists() and not args.resume:
        raise FileExistsError(f"Reward-head run exists; pass --resume: {output_dir}")

    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    world_hash = sha256(world_checkpoint)
    model, model_info = load_model(args.model, world_checkpoint, device)
    model.eval().requires_grad_(False)
    frozen_parameters = list(model.parameters())
    head = reset_predictor_head(model)
    head.requires_grad_(True)
    trainable_parameters = list(head.parameters())
    trainable_ids = {id(parameter) for parameter in trainable_parameters}
    if any(
        parameter.requires_grad and id(parameter) not in trainable_ids
        for parameter in model.parameters()
    ):
        raise RuntimeError("A non-head world-model parameter is trainable")

    train_set = BoxingDataset(train_dataset, frameskip=5, num_steps=4)
    val_set = BoxingDataset(val_dataset, frameskip=5, num_steps=4)
    args.validation_partition = restrict_validation(val_set, args.validation_partition_seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_sampler=LocalityBatchSampler(
            train_set,
            args.batch_size,
            shuffle=True,
            drop_last=True,
            generator=generator,
        ),
        **loader_kwargs,
    )
    validation_kwargs = dict(loader_kwargs)
    validation_kwargs["num_workers"] = min(args.num_workers, 2)
    validation_kwargs["persistent_workers"] = validation_kwargs["num_workers"] > 0
    natural_loader, terminal_loader, validation_stats = make_boxing_validation_loaders(
        val_set,
        validation_kwargs,
        batch_size=args.batch_size,
        seed=args.seed + 1,
        natural_size=args.natural_val_size,
        terminal_negative_ratio=args.terminal_negative_ratio,
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )
    start_epoch = 1
    global_step = 0
    best_validation_objective = math.inf
    last_checkpoint = checkpoint_dir / "last.pt"
    if args.resume and last_checkpoint.is_file():
        payload = torch.load(last_checkpoint, map_location=device, weights_only=False)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Resume checkpoint has an unsupported schema")
        if payload["world_model_checkpoint_sha256"] != world_hash:
            raise ValueError("Resume checkpoint belongs to another world model")
        if payload.get("validation_partition") != args.validation_partition:
            raise ValueError("Cannot resume heads selected on a different validation partition")
        if args.model == "nfwm" and payload["args"].get("nfwm_noisy_frame_probability", 0.0) != args.nfwm_noisy_frame_probability:
            raise ValueError("Cannot resume with a different head-training noise distribution")
        head.load_state_dict(payload["predictor_head_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        start_epoch = int(payload["epoch"]) + 1
        global_step = int(payload["global_step"])
        best_validation_objective = float(payload["best_validation_objective"])
        torch.set_rng_state(payload["torch_rng_state"].cpu())
        if device.type == "cuda" and payload.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_state"]])
        if "loader_rng_state" in payload:
            generator.set_state(payload["loader_rng_state"].cpu())
        else:
            # Recover the legacy epoch-shuffle stream without reading the HDF5.
            for _ in range(start_epoch - 1):
                torch.randperm(len(train_loader), generator=generator)

    batches_per_epoch = len(train_loader)
    if args.max_train_batches is not None:
        batches_per_epoch = min(batches_per_epoch, args.max_train_batches)
    configuration = {
        "schema_version": "frozen-boxing-predictor-reward-head-config-v1",
        "model_name": args.model,
        "world_model_checkpoint": str(world_checkpoint),
        "world_model_checkpoint_sha256": world_hash,
        "world_model_info": model_info,
        "train_dataset": str(train_dataset),
        "val_dataset": str(val_dataset),
        "train_clips": len(train_set),
        "transitions_supervised_per_clip": args.history_size,
        "epochs": args.epochs,
        "batches_per_epoch": batches_per_epoch,
        "validation": validation_stats,
        "validation_partition": args.validation_partition,
        "predictor_input_contract": (
            "frozen predictor hidden[t] conditioned on z[<=t] and action[<=t]"
        ),
        "target_alignment": "outputs[t] -> reward[t], terminated[t]",
        "truncation_target": "excluded; truncated[t] is not terminated[t]",
        "world_model_mode": "eval; all non-head parameters frozen",
        "world_model_parameters": sum(p.numel() for p in frozen_parameters),
        "head_parameters": sum(p.numel() for p in trainable_parameters),
        "optimizer_parameters": "predictor reward and termination outputs only",
        "args": vars(args)
        | {
            "world_model_checkpoint": str(world_checkpoint),
            "train_dataset": str(train_dataset),
            "val_dataset": str(val_dataset),
            "output_dir": str(output_dir),
        },
    }
    atomic_json(output_dir / "config.json", configuration)
    print(json.dumps(configuration, indent=2, sort_keys=True), flush=True)

    metrics_path = output_dir / "metrics.jsonl"
    started = time.time()
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        head.train()
        sums = {
            "total": 0.0,
            "predictor_reward": 0.0,
            "predictor_termination": 0.0,
            "grad_norm": 0.0,
        }
        batch_count = 0
        for batch_index, batch in enumerate(train_loader, start=1):
            if args.max_train_batches is not None and batch_index > args.max_train_batches:
                break
            embeddings, action_embeddings = frozen_latents(
                args.model, model, batch, device, args.history_size,
                args.nfwm_noisy_frame_probability,
            )
            reward_target = batch["reward"][:, : args.history_size].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            termination_target = batch["termination"][:, : args.history_size].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with autocast_context(device):
                predictions = predict_heads(
                    args.model, model, embeddings, action_embeddings
                )
                losses = losses_for_predictions(
                    predictions,
                    reward_target,
                    termination_target,
                    args.termination_pos_weight,
                )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, args.max_grad_norm
            )
            optimizer.step()
            global_step += 1
            batch_count += 1
            for name in sums:
                sums[name] += (
                    float(grad_norm)
                    if name == "grad_norm"
                    else float(losses[name].detach())
                )
            if batch_index == 1 or batch_index % args.log_every == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": batches_per_epoch,
                            "global_step": global_step,
                            "loss": float(losses["total"].detach()),
                            "elapsed_seconds": time.time() - started,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        scheduler.step()
        if batch_count == 0:
            raise RuntimeError("Training loader yielded no batches")
        head.eval()
        natural_metrics = evaluate(
            model_name=args.model,
            model=model,
            loader=natural_loader,
            device=device,
            history_size=args.history_size,
            pos_weight=args.termination_pos_weight,
            prefix="natural",
            noisy_frame_probability=args.nfwm_noisy_frame_probability,
        )
        terminal_metrics = evaluate(
            model_name=args.model,
            model=model,
            loader=terminal_loader,
            device=device,
            history_size=args.history_size,
            pos_weight=args.termination_pos_weight,
            prefix="terminal_focused",
            noisy_frame_probability=args.nfwm_noisy_frame_probability,
        )
        noisy_metrics = {}
        if args.model == "nfwm" and 0 < args.nfwm_noisy_frame_probability < 1:
            # Use a repeatable validation-noise stream without perturbing training RNG.
            devices = [torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(args.seed + 17)
                noisy_metrics = evaluate(
                    model_name=args.model, model=model, loader=natural_loader,
                    device=device, history_size=args.history_size,
                    pos_weight=args.termination_pos_weight, prefix="noisy_natural",
                    noisy_frame_probability=1.0,
                )
        # Diagnostic reward-only best; final eligibility is enforced separately.
        validation_objective = natural_metrics["natural_predictor_reward_smooth_l1"]
        improved = validation_objective < best_validation_objective
        if improved:
            best_validation_objective = validation_objective

        row: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "epoch_seconds": time.time() - epoch_started,
            "elapsed_seconds": time.time() - started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation_objective": validation_objective,
            "best_validation_objective": best_validation_objective,
            "world_model_gradients": sum(
                parameter.grad is not None
                for parameter in model.parameters()
                if id(parameter) not in trainable_ids
            ),
        }
        row.update({f"train_{name}": value / batch_count for name, value in sums.items()})
        row.update(natural_metrics)
        row.update(terminal_metrics)
        row.update(noisy_metrics)
        if row["world_model_gradients"]:
            raise RuntimeError("A frozen world-model parameter received a gradient")
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, indent=2, sort_keys=True), flush=True)

        payload = checkpoint_payload(
            model_name=args.model,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_validation_objective=best_validation_objective,
            world_checkpoint=world_checkpoint,
            world_hash=world_hash,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            args=args,
        )
        payload["loader_rng_state"] = generator.get_state()
        atomic_torch_save(checkpoint_dir / f"heads_epoch_{epoch:03d}.pt", payload)
        atomic_torch_save(last_checkpoint, payload)
        if improved:
            atomic_torch_save(checkpoint_dir / "best_reward_unfiltered.pt", payload)
        last_epoch = epoch

    atomic_json(
        output_dir / "COMPLETE",
        {
            "model_name": args.model,
            "epoch": last_epoch,
            "global_step": global_step,
            "best_validation_objective": best_validation_objective,
            "world_model_checkpoint": str(world_checkpoint),
            "world_model_checkpoint_sha256": world_hash,
        },
    )


if __name__ == "__main__":
    main()
