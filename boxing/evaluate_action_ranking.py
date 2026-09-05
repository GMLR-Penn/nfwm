#!/usr/bin/env python3
"""Evaluate fixed action candidates with a trained Boxing world model.

The benchmark gives each model one 96x96 RGB frame and no past actions.  Each
candidate is rolled out open-loop, its predicted immediate rewards are summed,
and the resulting candidate ordering is compared with the true ALE returns
stored in the counterfactual benchmark HDF5 file.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr

from model_adapters import current_rollout_states, load_model, state_head_predictions
from frozen_dual_reward_heads import load_frozen_dual_reward_heads
from state_reward_head import load_state_reward_head

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
METRIC_FIELDS = (
    "spearman",
    "kendall_tau_b",
    "pearson",
    "pairwise_accuracy",
    "selected_true_return",
    "oracle_true_return",
    "reference_true_return",
    "random_candidate_mean_true_return",
    "regret",
    "gain_over_reference",
    "gain_over_random",
    "oracle_fraction",
    "top1_oracle_tie_aware",
    "candidate_return_mae",
    "candidate_return_rmse",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lewm", "smwm", "nfwm"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--reward-head",
        choices=("predictor", "encoder", "state"),
        default="predictor",
        help="Select a predictor/encoder post-hoc head or a separate legacy state probe.",
    )
    parser.add_argument(
        "--auxiliary-head-checkpoint",
        type=Path,
        help="Head-only checkpoint from train_frozen_dual_reward_heads.py.",
    )
    parser.add_argument(
        "--state-head-checkpoint",
        type=Path,
        help="Required when --reward-head=state.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--candidate-batch-size", type=int, default=64)
    parser.add_argument(
        "--stochastic-samples",
        type=int,
        default=None,
        help="NFWM Monte Carlo samples per candidate (default 32); deterministic models require 1.",
    )
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_metadata(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "sha256": sha256(path)}
    match = re.search(r"weights_epoch_(\d+)\.pt$", path.name)
    if match:
        result["epoch"] = int(match.group(1))
    if path.suffix == ".ckpt":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            if "epoch" in payload:
                result["epoch"] = int(payload["epoch"])
            if "global_step" in payload:
                result["global_step"] = int(payload["global_step"])
        del payload
    return result


def preprocess_observation(observation: np.ndarray, model_name: str) -> torch.Tensor:
    pixels = torch.from_numpy(np.asarray(observation)).permute(2, 0, 1).contiguous()
    if model_name == "smwm":
        return pixels
    pixels = pixels.float().div_(255.0)
    if model_name == "lewm":
        pixels = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return pixels


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def rollout_candidates(
    model,
    model_name: str,
    observation: np.ndarray,
    candidate_actions: np.ndarray,
    device: torch.device,
    samples: int,
    candidate_batch_size: int,
    state_head: torch.nn.Module | None,
    reward_head: str = "predictor",
) -> tuple[np.ndarray, np.ndarray]:
    num_candidates, horizon = candidate_actions.shape
    reward_samples = np.empty((num_candidates, samples, horizon), dtype=np.float32)
    termination_samples = np.empty_like(reward_samples)
    pixels = preprocess_observation(observation, model_name)
    # Model rollout APIs use (B, S, T_context, C, H, W).  The one frame is
    # encoded once and expanded internally across candidate/sample dimension S.
    pixels = pixels.unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        for start in range(0, num_candidates, candidate_batch_size):
            stop = min(start + candidate_batch_size, num_candidates)
            action_chunk = np.asarray(candidate_actions[start:stop], dtype=np.int64)
            expanded = np.repeat(action_chunk[:, None, :], samples, axis=1)
            expanded = expanded.reshape(1, (stop - start) * samples, horizon)
            action_tensor = torch.from_numpy(expanded).to(device=device, dtype=torch.long)
            info = {"pixels": pixels}
            with autocast_context(device):
                if model_name in {"lewm", "nfwm"}:
                    result = model.rollout(info, action_tensor, history_size=3)
                else:
                    result = model.rollout(info, action_tensor)
                if state_head is None and reward_head == "predictor":
                    auxiliary = {
                        "reward": result["predicted_reward"],
                        "termination_logit": result[
                            "predicted_termination_logit"
                        ],
                    }
                else:
                    current_states = current_rollout_states(result["predicted_emb"], horizon)
                    head = state_head if state_head is not None else model.predict_encoder_auxiliary
                    auxiliary = state_head_predictions(head, current_states)
            rewards = auxiliary["reward"].float().cpu().numpy()[0]
            terminations = (
                auxiliary["termination_logit"].float().cpu().numpy()[0]
            )
            reward_samples[start:stop] = rewards.reshape(stop - start, samples, horizon)
            termination_samples[start:stop] = terminations.reshape(
                stop - start, samples, horizon
            )
            del result, info, action_tensor
    return reward_samples, termination_samples


def finite_correlation(function, true: np.ndarray, predicted: np.ndarray) -> float:
    if np.ptp(true) == 0 or np.ptp(predicted) == 0:
        return math.nan
    result = function(true, predicted)
    value = result.statistic if hasattr(result, "statistic") else result[0]
    return float(value)


def pairwise_accuracy(true: np.ndarray, predicted: np.ndarray) -> tuple[float, int]:
    left, right = np.triu_indices(len(true), k=1)
    true_sign = np.sign(true[left] - true[right])
    predicted_sign = np.sign(predicted[left] - predicted[right])
    keep = true_sign != 0
    if not np.any(keep):
        return math.nan, 0
    agreement = np.where(
        predicted_sign[keep] == true_sign[keep],
        1.0,
        np.where(predicted_sign[keep] == 0, 0.5, 0.0),
    )
    return float(agreement.mean()), int(keep.sum())


def reference_metrics(
    reference_id: int,
    selection_kind: str,
    horizon: int,
    true: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, Any]:
    selected_index = int(np.argmax(predicted))
    oracle = float(np.max(true))
    selected = float(true[selected_index])
    random_mean = float(np.mean(true))
    denominator = oracle - random_mean
    pairwise, comparable_pairs = pairwise_accuracy(true, predicted)
    result: dict[str, Any] = {
        "reference_id": reference_id,
        "selection_kind": selection_kind,
        "horizon": horizon,
        "num_candidates": len(true),
        "num_unique_true_returns": int(len(np.unique(true))),
        "informative": int(np.ptp(true) > 0),
        "selected_candidate": selected_index,
        "predicted_best_return": float(predicted[selected_index]),
        "spearman": finite_correlation(spearmanr, true, predicted),
        "kendall_tau_b": finite_correlation(kendalltau, true, predicted),
        "pearson": finite_correlation(pearsonr, true, predicted),
        "pairwise_accuracy": pairwise,
        "comparable_true_pairs": comparable_pairs,
        "selected_true_return": selected,
        "oracle_true_return": oracle,
        "reference_true_return": float(true[0]),
        "random_candidate_mean_true_return": random_mean,
        "regret": oracle - selected,
        "gain_over_reference": selected - float(true[0]),
        "gain_over_random": selected - random_mean,
        "oracle_fraction": (
            (selected - random_mean) / denominator if denominator > 0 else math.nan
        ),
        "top1_oracle_tie_aware": float(selected == oracle),
        "candidate_return_mae": float(np.mean(np.abs(predicted - true))),
        "candidate_return_rmse": float(np.sqrt(np.mean(np.square(predicted - true)))),
        "true_return_min": float(np.min(true)),
        "true_return_max": float(np.max(true)),
        "predicted_return_min": float(np.min(predicted)),
        "predicted_return_max": float(np.max(predicted)),
    }
    return result


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, bootstrap_samples: int
) -> tuple[float, float, float, int]:
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan, math.nan, 0
    mean = float(values.mean())
    if len(values) == 1 or bootstrap_samples <= 0:
        return mean, math.nan, math.nan, int(len(values))
    sample_indices = rng.integers(0, len(values), size=(bootstrap_samples, len(values)))
    bootstrap_means = values[sample_indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return mean, float(low), float(high), int(len(values))


def aggregate_metrics(
    rows: list[dict[str, Any]], bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    horizons = sorted({int(row["horizon"]) for row in rows})
    for selection in ("all", "uniform", "reward_event"):
        output[selection] = {}
        for horizon in horizons:
            subset = [
                row
                for row in rows
                if int(row["horizon"]) == horizon
                and (selection == "all" or row["selection_kind"] == selection)
            ]
            summary: dict[str, Any] = {
                "references": len(subset),
                "informative_references": int(sum(int(row["informative"]) for row in subset)),
            }
            for field in METRIC_FIELDS:
                values = np.asarray([float(row[field]) for row in subset], dtype=np.float64)
                mean, low, high, valid = bootstrap_mean(values, rng, bootstrap_samples)
                summary[field] = {
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "valid_references": valid,
                }
            output[selection][str(horizon)] = summary
    return output


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.checkpoint.resolve()
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    state_head_path = (
        args.state_head_checkpoint.resolve()
        if args.state_head_checkpoint is not None
        else None
    )
    auxiliary_head_path = (
        args.auxiliary_head_checkpoint.resolve()
        if args.auxiliary_head_checkpoint is not None
        else None
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    if args.candidate_batch_size <= 0:
        raise ValueError("candidate_batch_size must be positive")
    if args.reward_head == "state" and args.state_head_checkpoint is None:
        raise ValueError("--state-head-checkpoint is required for --reward-head=state")
    if args.reward_head != "state" and args.state_head_checkpoint is not None:
        raise ValueError(
            "--state-head-checkpoint is only valid with --reward-head=state"
        )
    if args.reward_head == "state" and auxiliary_head_path is not None:
        raise ValueError("Use either --state-head-checkpoint or --auxiliary-head-checkpoint")
    if args.reward_head == "encoder" and auxiliary_head_path is None:
        raise ValueError("--reward-head=encoder requires --auxiliary-head-checkpoint")
    samples = args.stochastic_samples
    if samples is None:
        samples = 32 if args.model == "nfwm" else 1
    if samples <= 0:
        raise ValueError("stochastic_samples must be positive")
    if args.model != "nfwm" and samples != 1:
        raise ValueError("LeWM and SMWM are deterministic; use stochastic_samples=1")

    output_dir.mkdir(parents=True, exist_ok=True)
    final_predictions = output_dir / "predictions.h5"
    temporary_predictions = output_dir / "predictions.h5.tmp"
    final_summary = output_dir / "summary.json"
    final_rows = output_dir / "per_reference.csv"
    existing = [path for path in (final_predictions, final_summary, final_rows) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"evaluation outputs exist: {existing}; pass --overwrite")
    if temporary_predictions.exists():
        temporary_predictions.unlink()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but CUDA is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()
    checkpoint_info = checkpoint_metadata(checkpoint)
    dataset_hash = sha256(dataset)
    model, model_info = load_model(args.model, checkpoint, device)
    auxiliary_head_info = None
    if auxiliary_head_path is not None:
        head_payload = load_frozen_dual_reward_heads(
            auxiliary_head_path,
            model=model,
            expected_model=args.model,
            expected_world_model_sha256=checkpoint_info["sha256"],
        )
        auxiliary_head_info = {
            "checkpoint": checkpoint_metadata(auxiliary_head_path),
            "epoch": int(head_payload["epoch"]),
            "encoder_input_contract": head_payload["encoder_input_contract"],
            "predictor_input_contract": head_payload["predictor_input_contract"],
        }
    model.eval().requires_grad_(False)
    state_head = None
    state_head_info = None
    if args.reward_head == "state":
        state_head, state_payload = load_state_reward_head(
            state_head_path,
            device=device,
            expected_model=args.model,
            expected_world_model_sha256=checkpoint_info["sha256"],
        )
        if not state_payload.get("target_alignment", "").startswith(
            "model.encode(observation[t])"
        ):
            raise ValueError("State checkpoint uses an older reward alignment; retrain with z[t]")
        state_head_info = {
            "checkpoint": checkpoint_metadata(state_head_path),
            "update": int(state_payload["update"]),
            "head_config": state_payload["head_config"],
            "world_model_checkpoint_sha256": state_payload[
                "world_model_checkpoint_sha256"
            ],
        }
    if args.model == "nfwm":
        model.rollout_prior_generator.manual_seed(args.seed)
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    print(
        f"loaded {args.model}: parameters={parameter_count:,}, samples={samples}, "
        f"device={device}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    with h5py.File(dataset, "r") as source, h5py.File(
        temporary_predictions, "w", libver="latest"
    ) as predictions:
        if str(source.attrs["schema_version"]) != "boxing-counterfactual-action-ranking-v1":
            raise ValueError(f"unsupported benchmark schema: {source.attrs['schema_version']}")
        horizons = [int(value) for value in json.loads(source.attrs["horizons_json"])]
        predictions.attrs.update(
            schema_version="boxing-action-ranking-predictions-v1",
            model=args.model,
            checkpoint=str(checkpoint),
            checkpoint_sha256=checkpoint_info["sha256"],
            benchmark=str(dataset),
            benchmark_sha256=dataset_hash,
            seed=args.seed,
            stochastic_samples=samples,
            candidate_batch_size=args.candidate_batch_size,
            reward_head=args.reward_head,
            score="unmasked sum of predicted immediate rewards",
            input_context="one RGB frame; no action history",
            created_unix=time.time(),
        )
        prediction_root = predictions.create_group("references", track_order=True)
        reference_names = sorted(source["references"])
        for reference_number, reference_name in enumerate(reference_names, start=1):
            source_reference = source["references"][reference_name]
            output_reference = prediction_root.create_group(reference_name)
            for key, value in source_reference.attrs.items():
                output_reference.attrs[key] = value
            observation = source_reference["initial_observation"][:]
            for horizon in horizons:
                key = f"horizon_{horizon:04d}"
                source_horizon = source_reference[key]
                candidates = source_horizon["candidate_actions"][:]
                true_returns = source_horizon["true_returns"][:].astype(np.float64)
                reward_samples, termination_samples = rollout_candidates(
                    model,
                    args.model,
                    observation,
                    candidates,
                    device,
                    samples,
                    args.candidate_batch_size,
                    state_head,
                    args.reward_head,
                )
                return_samples = reward_samples.sum(axis=2, dtype=np.float32)
                predicted_rewards = reward_samples.mean(axis=1)
                predicted_terminations = termination_samples.mean(axis=1)
                predicted_returns = return_samples.mean(axis=1, dtype=np.float64)
                if not np.all(np.isfinite(predicted_returns)):
                    raise FloatingPointError(
                        f"non-finite predicted return at {reference_name}, horizon={horizon}"
                    )
                output_horizon = output_reference.create_group(key)
                output_horizon.create_dataset(
                    "predicted_reward_samples", data=reward_samples, compression="lzf", shuffle=True
                )
                output_horizon.create_dataset(
                    "predicted_termination_logit_samples",
                    data=termination_samples,
                    compression="lzf",
                    shuffle=True,
                )
                output_horizon.create_dataset(
                    "predicted_return_samples", data=return_samples, compression="lzf", shuffle=True
                )
                output_horizon.create_dataset(
                    "predicted_rewards", data=predicted_rewards, compression="lzf", shuffle=True
                )
                output_horizon.create_dataset(
                    "predicted_termination_logits",
                    data=predicted_terminations,
                    compression="lzf",
                    shuffle=True,
                )
                output_horizon.create_dataset("predicted_returns", data=predicted_returns)
                output_horizon.create_dataset("true_returns", data=true_returns)
                rows.append(
                    reference_metrics(
                        int(source_reference.attrs["reference_id"]),
                        str(source_reference.attrs["selection_kind"]),
                        horizon,
                        true_returns,
                        predicted_returns,
                    )
                )
            predictions.flush()
            print(
                f"[{reference_number:02d}/{len(reference_names)}] {reference_name} complete",
                flush=True,
            )
        predictions.attrs["completed_unix"] = time.time()
        predictions.attrs["elapsed_seconds"] = time.time() - started
        predictions.flush()

    os.replace(temporary_predictions, final_predictions)
    write_csv(final_rows, rows)
    summary = {
        "schema_version": "boxing-action-ranking-evaluation-v1",
        "model": args.model,
        "checkpoint": checkpoint_info,
        "benchmark": {"path": str(dataset), "sha256": dataset_hash},
        "model_info": model_info,
        "reward_head": args.reward_head,
        "state_head": state_head_info,
        "auxiliary_heads": auxiliary_head_info,
        "parameters": parameter_count,
        "device": str(device),
        "seed": args.seed,
        "stochastic_samples": samples,
        "candidate_batch_size": args.candidate_batch_size,
        "score": "unmasked sum of predicted immediate rewards",
        "input_context": "one RGB frame; no action history",
        "elapsed_seconds": time.time() - started,
        "outputs": {
            "predictions": str(final_predictions),
            "per_reference": str(final_rows),
        },
        "metrics": aggregate_metrics(rows, args.bootstrap_samples, args.seed + 17),
    }
    final_summary.write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n")
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True), flush=True)
    return summary


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
