#!/usr/bin/env python3
"""Train a latent actor--critic against a frozen Atari world model."""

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
from torch import nn
from torch.distributions import Categorical


ROOT = Path(__file__).resolve().parents[2]
WORLD_MODEL_REPO = ROOT
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(WORLD_MODEL_REPO))

from actor_critic.latent_actor_critic import LatentActorCritic
from boxing.stochastic.policy_support import RNG_VERSION, stream_seed, encoding_rng, tensor_digest, gradient_diagnostics, check_resume_protocol
from boxing.stochastic.bc_reference import setup_bc_reference, set_critic_warmup, conditional_kl, actor_digest
from boxing.model_adapters import load_model
from boxing.stochastic.reward_heads import load_predictor_head
from boxing.stochastic.termination_calibration import calibrated_logits, load_calibration


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=("boxing",), default="boxing")
    parser.add_argument("--model", choices=("lewm", "smwm", "nfwm"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--auxiliary-head-checkpoint",
        type=Path,
        default=None,
        help=(
            "Post-hoc predictor reward/termination checkpoint to overlay "
            "on the frozen world model before policy training."
        ),
    )
    parser.add_argument(
        "--reward-head",
        choices=("predictor",),
        default="predictor",
        help="Detached in-checkpoint head used to score imagined transitions.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--nfwm-encode-noise", action=argparse.BooleanOptionalAction, default=True,
                        help="Match NFWM WM-training pixel/register noise at every real-observation encoding; --no-nfwm-encode-noise is legacy only.")
    parser.add_argument("--imagined-policy-input", choices=("sample", "mu"), default="sample",
                        help="NFWM-only mu ablation: actor/critic read conditional means during imagination; dynamics and rewards keep the sampled trajectory.")
    parser.add_argument("--termination-calibration", default=None,
                        help="Independently audited calibration JSON for the exact frozen head weights.")
    parser.add_argument("--allow-uncalibrated-termination", action="store_true",
                        help="Explicit legacy reproduction only; not permitted in corrected runs.")
    parser.add_argument(
        "--training-mode",
        choices=("actor_critic", "bc_only"),
        default="actor_critic",
        help=(
            "actor_critic uses imagined REINFORCE/value losses and optional BC; "
            "bc_only skips imagination entirely and optimizes supervised action "
            "cross-entropy on real dataset clips."
        ),
    )
    parser.add_argument("--updates", type=int, default=21000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--episodes-per-batch", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--context-size", type=int, default=3)
    parser.add_argument("--num-actions", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--attention-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--attention-mlp-dim", type=int, default=1024)
    parser.add_argument("--action-embedding-dim", type=int, default=32)
    parser.add_argument("--max-state-tokens", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.985)
    parser.add_argument("--lambda-return", type=float, default=0.95)
    parser.add_argument("--entropy-coefficient", type=float, default=1e-3)
    parser.add_argument(
        "--advantage-normalization",
        choices=("zscore", "dreamer3_return_range"),
        default="zscore",
        help=(
            "zscore reproduces the existing per-update advantage standardization; "
            "dreamer3_return_range divides the raw advantage by an EMA of the "
            "5th-to-95th percentile lambda-return range with a floor of one."
        ),
    )
    parser.add_argument("--return-range-ema-rate", type=float, default=0.01)
    parser.add_argument("--return-range-low-percentile", type=float, default=5.0)
    parser.add_argument("--return-range-high-percentile", type=float, default=95.0)
    parser.add_argument("--return-range-min-scale", type=float, default=1.0)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--behavior-cloning-coefficient", type=float, default=0.5)
    parser.add_argument("--action-prior-kl-coefficient", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202609301)
    parser.add_argument("--gradient-diagnostics-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize-from-bc", default=None)
    parser.add_argument("--bc-reference-checkpoint", default=None)
    parser.add_argument("--bc-reference-kl-coefficient", type=float, default=0.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--scratch-bc-run-id", default=None,
                        help="BC starts randomly; resumption allowed only from checkpoints with this exact run ID")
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


class InitialObservationSampler:
    """Sample one real training frame while keeping HDF5 reads episode-local."""

    def __init__(
        self,
        path: Path,
        seed: int,
        num_actions: int,
        game: str,
        episodes_per_batch: int = 8,
    ) -> None:
        self.path = path.resolve()
        self.rng = np.random.default_rng(seed)
        self.episodes_per_batch = int(episodes_per_batch)
        self.h5 = h5py.File(self.path, "r", swmr=True, rdcc_nbytes=512 * 1024 * 1024)
        expected_schema = f"{game}-rgb-episodes-v1"
        if str(self.h5.attrs.get("schema_version")) != expected_schema:
            raise ValueError(f"Unsupported dataset schema: {self.h5.attrs.get('schema_version')}")
        if str(self.h5.attrs.get("split")) != "train":
            raise ValueError(f"Actor training requires the train split, got {self.h5.attrs.get('split')}")
        if int(self.h5.attrs.get("frameskip", -1)) != 5:
            raise ValueError("Expected an Atari dataset collected with frameskip=5")
        self.episode_names = sorted(self.h5["episodes"])
        self.lengths = np.asarray(
            [self.h5["episodes"][name]["actions"].shape[0] for name in self.episode_names],
            dtype=np.int64,
        )
        self.probabilities = self.lengths / self.lengths.sum()
        self.action_counts = np.zeros(num_actions, dtype=np.int64)
        for episode_name in self.episode_names:
            actions = self.h5["episodes"][episode_name]["actions"][:]
            if actions.size and int(actions.max()) >= num_actions:
                raise ValueError("Dataset action exceeds --num-actions")
            self.action_counts += np.bincount(actions, minlength=num_actions)
        self.action_probabilities = self.action_counts / self.action_counts.sum()

    @property
    def num_transitions(self) -> int:
        return int(self.lengths.sum())

    def sample(self, batch_size: int, context_length: int = 1) -> dict[str, np.ndarray]:
        if not 1 <= context_length <= 3:
            raise ValueError("Behavior context_length must be in [1, 3]")
        episode_count = min(self.episodes_per_batch, batch_size, len(self.episode_names))
        chosen = self.rng.choice(
            len(self.episode_names),
            size=episode_count,
            replace=False,
            p=self.probabilities,
        )
        counts = np.full(episode_count, batch_size // episode_count, dtype=np.int64)
        counts[: batch_size % episode_count] += 1
        frame_clips: list[np.ndarray] = []
        action_histories: list[np.ndarray] = []
        target_actions: list[np.ndarray] = []
        for episode_index, count in zip(chosen, counts):
            length = int(self.lengths[episode_index])
            current = self.rng.integers(
                context_length - 1,
                length,
                size=int(count),
                endpoint=False,
            )
            group = self.h5["episodes"][self.episode_names[int(episode_index)]]
            observation_indices = current[:, None] - np.arange(
                context_length - 1, -1, -1, dtype=np.int64
            )[None, :]
            unique_observations, observation_inverse = np.unique(
                observation_indices,
                return_inverse=True,
            )
            observation_block = group["observations"][unique_observations]
            frame_clips.append(
                observation_block[observation_inverse].reshape(
                    int(count), context_length, *observation_block.shape[1:]
                )
            )

            if context_length > 1:
                history_indices = current[:, None] - np.arange(
                    context_length - 1, 0, -1, dtype=np.int64
                )[None, :]
                unique_history, history_inverse = np.unique(
                    history_indices,
                    return_inverse=True,
                )
                history_block = group["actions"][unique_history]
                action_histories.append(
                    history_block[history_inverse].reshape(
                        int(count), context_length - 1
                    )
                )
            else:
                action_histories.append(np.empty((int(count), 0), dtype=np.int64))

            unique_targets, target_inverse = np.unique(current, return_inverse=True)
            target_block = group["actions"][unique_targets]
            target_actions.append(target_block[target_inverse])

        frames = np.concatenate(frame_clips, axis=0)
        histories = np.concatenate(action_histories, axis=0)
        targets = np.concatenate(target_actions, axis=0)
        order = self.rng.permutation(len(frames))
        return {
            "observations": np.ascontiguousarray(frames[order]),
            "action_history": np.ascontiguousarray(histories[order]),
            "target_action": np.ascontiguousarray(targets[order]),
        }

    def close(self) -> None:
        self.h5.close()

    def advance_rng(self, batch_size: int, context_length: int) -> None:
        """Replay a legacy sample's random draws without reading any images."""
        episode_count = min(self.episodes_per_batch, batch_size, len(self.episode_names))
        chosen = self.rng.choice(
            len(self.episode_names), size=episode_count, replace=False,
            p=self.probabilities,
        )
        counts = np.full(episode_count, batch_size // episode_count, dtype=np.int64)
        counts[: batch_size % episode_count] += 1
        for episode_index, count in zip(chosen, counts):
            self.rng.integers(context_length - 1, int(self.lengths[episode_index]),
                              size=int(count), endpoint=False)
        self.rng.permutation(batch_size)


class FrozenWorldModel:
    """Uniform one-frame encode and closed-loop imagination API."""

    def __init__(
        self,
        model_name: str,
        model: nn.Module,
        device: torch.device,
        reward_head: str = "predictor",
        nfwm_encode_noise: bool = False,
    ) -> None:
        self.model_name = model_name
        self.model = model
        self.device = device
        self.reward_head = reward_head
        self.nfwm_encode_noise = bool(nfwm_encode_noise)
        if reward_head != "predictor":
            raise ValueError("This workflow only supports predictor reward")

    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def preprocess(self, observations: np.ndarray) -> torch.Tensor:
        pixels = torch.from_numpy(observations).permute(0, 3, 1, 2).contiguous()
        if self.model_name == "smwm":
            return pixels.to(self.device, non_blocking=True)
        pixels = pixels.to(self.device, non_blocking=True).float().div_(255.0)
        if self.model_name == "lewm":
            mean = IMAGENET_MEAN.to(device=self.device, dtype=pixels.dtype)
            std = IMAGENET_STD.to(device=self.device, dtype=pixels.dtype)
            pixels = (pixels - mean) / std
        return pixels

    @staticmethod
    def _regular_tensor(tensor: torch.Tensor) -> torch.Tensor:
        # Clone outside inference mode so policy layers can safely save it for backward.
        return tensor.detach().float().clone()

    def encode_frames(self, observations: np.ndarray) -> list[torch.Tensor]:
        if observations.ndim != 5:
            raise ValueError(
                f"Expected observations (B,T,H,W,C), got {observations.shape}"
            )
        batch_size, time_size = observations.shape[:2]
        flat_observations = observations.reshape(
            batch_size * time_size, *observations.shape[2:]
        )
        pixels = self.preprocess(flat_observations).reshape(
            batch_size, time_size, 3, observations.shape[2], observations.shape[3]
        )
        with torch.inference_mode(), self._autocast():
            if self.model_name == "nfwm":
                output = self.model.encode({"pixels": pixels}, force_noise=self.nfwm_encode_noise)
            else:
                output = self.model.encode({"pixels": pixels})
            states = output["emb"]
        states = self._regular_tensor(states)
        return [states[:, index] for index in range(time_size)]

    def encode_one_frame(self, observations: np.ndarray) -> torch.Tensor:
        return self.encode_frames(observations[:, None])[0]

    def step(
        self,
        state_history: list[torch.Tensor],
        action_context: list[torch.Tensor],
        *,
        return_policy_mean: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if return_policy_mean and self.model_name != "nfwm":
            raise ValueError("Conditional-mean policy input is only defined for NFWM")
        if len(state_history) != len(action_context):
            raise ValueError("Each state in the predictor context needs one selected action")
        states = torch.stack(state_history, dim=1)
        actions = torch.stack(action_context, dim=1)
        with torch.inference_mode(), self._autocast():
            action_embeddings = self.model.action_encoder(actions)
            if self.model_name == "nfwm":
                prediction = self.model.predict(states, action_embeddings)
                next_state, predicted_mu = self.model._sample_prior(prediction)
                next_state = next_state[:, -1]
                reward = prediction["reward"][:, -1]
                termination_logit = prediction["termination_logit"][:, -1]
            else:
                predicted_states, auxiliary = self.model.predict(states, action_embeddings, return_aux=True)
                next_state = predicted_states[:, -1]
                reward = auxiliary["reward"][:, -1]
                termination_logit = auxiliary["termination_logit"][:, -1]
        result = (
            self._regular_tensor(next_state),
            self._regular_tensor(reward),
            self._regular_tensor(termination_logit),
        )
        if return_policy_mean:
            return (*result, self._regular_tensor(predicted_mu[:, -1]))
        return result


def lambda_returns(
    rewards: torch.Tensor,
    continuations: torch.Tensor,
    values: torch.Tensor,
    final_value: torch.Tensor,
    gamma: float,
    lambda_: float,
) -> torch.Tensor:
    horizon = rewards.shape[1]
    result = torch.empty_like(rewards)
    next_return = final_value.detach()
    for step in reversed(range(horizon)):
        next_value = final_value.detach() if step == horizon - 1 else values[:, step + 1].detach()
        bootstrap = (1.0 - lambda_) * next_value + lambda_ * next_return
        next_return = rewards[:, step] + gamma * continuations[:, step] * bootstrap
        result[:, step] = next_return
    return result


def discount_weights(continuations: torch.Tensor, gamma: float) -> torch.Tensor:
    weights = torch.ones_like(continuations)
    for step in range(1, continuations.shape[1]):
        weights[:, step] = weights[:, step - 1] * gamma * continuations[:, step - 1]
    return weights.detach()


def checkpoint_payload(
    actor_critic: LatentActorCritic,
    optimizer: torch.optim.Optimizer,
    update: int,
    args: argparse.Namespace,
    state_shape: tuple[int, ...],
    world_model_checkpoint_hash: str,
    auxiliary_head_checkpoint_hash: str | None,
    return_range_ema: float,
    sampler: InitialObservationSampler,
    world_model: nn.Module,
) -> dict[str, Any]:
    return {
        "schema_version": "frozen-world-model-latent-actor-critic-v1",
        "update": int(update),
        "model_name": args.model,
        "world_model_checkpoint": str(args.checkpoint.resolve()),
        "world_model_checkpoint_sha256": world_model_checkpoint_hash,
        "auxiliary_head_checkpoint_sha256": auxiliary_head_checkpoint_hash,
        "return_range_ema": float(return_range_ema),
        "dataset": str(args.dataset.resolve()),
        "state_shape": list(state_shape),
        "actor_critic_state_dict": actor_critic.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": vars(args) | {
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset": str(args.dataset.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "auxiliary_head_checkpoint": (
                str(args.auxiliary_head_checkpoint.resolve())
                if args.auxiliary_head_checkpoint is not None
                else None
            ),
        },
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler_rng_state": sampler.rng.bit_generator.state,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "rollout_prior_rng_state": (
            world_model.rollout_prior_generator.get_state()
            if hasattr(world_model, "rollout_prior_generator") else None
        ),
    }


def train(args: argparse.Namespace) -> None:
    if args.scratch_bc_run_id and (args.training_mode != 'bc_only' or args.initialize_from_bc):
        raise ValueError('Scratch BC cannot load an initialization policy or use RL mode')
    if args.bc_reference_kl_coefficient < 0 or args.critic_warmup_updates < 0:
        raise ValueError('Reference KL and critic warmup must be nonnegative')
    if args.imagined_policy_input == "mu" and (args.model != "nfwm" or args.training_mode != "actor_critic"):
        raise ValueError("--imagined-policy-input=mu requires NFWM actor_critic training")
    expected_actions = 18
    if args.num_actions is None:
        args.num_actions = expected_actions
    elif args.num_actions != expected_actions:
        raise ValueError(
            f"--game={args.game} requires --num-actions={expected_actions}"
        )
    if args.updates <= 0 or args.batch_size <= 0 or args.horizon <= 0:
        raise ValueError("updates, batch-size, and horizon must be positive")
    if args.context_size != 3:
        raise ValueError("This experiment is fixed to context_size=3")
    if not (0.0 <= args.lambda_return <= 1.0):
        raise ValueError("lambda-return must be in [0, 1]")
    if not (0.0 < args.return_range_ema_rate <= 1.0):
        raise ValueError("return-range-ema-rate must be in (0, 1]")
    if not (
        0.0
        <= args.return_range_low_percentile
        < args.return_range_high_percentile
        <= 100.0
    ):
        raise ValueError(
            "return-range percentiles must satisfy 0 <= low < high <= 100"
        )
    if args.return_range_min_scale <= 0.0:
        raise ValueError("return-range-min-scale must be positive")
    if args.behavior_cloning_coefficient < 0.0:
        raise ValueError("behavior-cloning-coefficient must be non-negative")
    if args.action_prior_kl_coefficient < 0.0:
        raise ValueError("action-prior-kl-coefficient must be non-negative")
    if args.training_mode == "bc_only":
        if args.behavior_cloning_coefficient <= 0.0:
            raise ValueError("bc_only requires a positive behavior-cloning-coefficient")
        if args.value_coefficient != 0.0:
            raise ValueError("bc_only requires --value-coefficient=0")
        if args.entropy_coefficient != 0.0:
            raise ValueError("bc_only requires --entropy-coefficient=0")
        if args.action_prior_kl_coefficient != 0.0:
            raise ValueError("bc_only requires --action-prior-kl-coefficient=0")
    if not args.checkpoint.is_file() or not args.dataset.is_file():
        raise FileNotFoundError("World-model checkpoint or training dataset does not exist")
    if (
        args.auxiliary_head_checkpoint is not None
        and not args.auxiliary_head_checkpoint.is_file()
    ):
        raise FileNotFoundError(args.auxiliary_head_checkpoint)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    output_dir = args.output_dir.resolve()
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "COMPLETE").exists() and not args.resume:
        raise FileExistsError(f"Completed actor run already exists: {output_dir}")
    if (output_dir / "metrics.jsonl").exists() and not args.resume:
        raise FileExistsError(f"Run outputs already exist; pass --resume: {output_dir}")

    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    args.dataset_sha256 = sha256(args.dataset.resolve())
    checkpoint_hash = sha256(args.checkpoint.resolve())
    model, model_info = load_model(args.model, args.checkpoint.resolve(), device)
    auxiliary_head_payload = None
    auxiliary_head_hash = None
    if args.auxiliary_head_checkpoint is not None:
        auxiliary_head_path = args.auxiliary_head_checkpoint.resolve()
        auxiliary_head_hash = sha256(auxiliary_head_path)
        auxiliary_head_payload = load_predictor_head(
            auxiliary_head_path,
            model=model,
            expected_model=args.model,
            expected_world_model_sha256=checkpoint_hash,
        )
    termination_parameters = None
    args.termination_calibration_sha256 = None
    if args.training_mode == "actor_critic":
        if args.termination_calibration is not None:
            if auxiliary_head_hash is None:
                raise ValueError("Audited calibration requires a post-hoc predictor checkpoint")
            calibration_path = Path(args.termination_calibration).resolve()
            calibration = load_calibration(
                calibration_path, model=args.model, world_sha256=checkpoint_hash,
                heads_sha256=auxiliary_head_hash,
            )
            if args.model == "nfwm" and calibration.get("nfwm_encode_noise") != args.nfwm_encode_noise:
                raise ValueError("Calibration and actor use different real-latent noise contracts")
            args.termination_calibration = str(calibration_path)
            args.termination_calibration_sha256 = sha256(calibration_path)
            termination_parameters = calibration["heads"][args.reward_head]["parameters"]
        elif not args.allow_uncalibrated_termination:
            raise ValueError("Actor-critic requires --termination-calibration; --allow-uncalibrated-termination is legacy reproduction only")
    model.eval()
    model.requires_grad_(False)
    frozen_parameters = list(model.parameters())
    world_model_parameter_count = sum(parameter.numel() for parameter in frozen_parameters)
    if args.model == "nfwm":
        model.rollout_prior_generator.manual_seed(args.seed)
        if args.imagined_policy_input == "mu" and (
            not model.rollout_sample_prior or model.rollout_prior_noise_scale <= 0
        ):
            raise ValueError("The mu policy ablation must retain stochastic world-model rollout")
    world = FrozenWorldModel(args.model, model, device, nfwm_encode_noise=args.nfwm_encode_noise)
    sampler = InitialObservationSampler(
        args.dataset,
        args.seed,
        args.num_actions,
        args.game,
        args.episodes_per_batch,
    )

    initial_clip = sampler.sample(args.batch_size, context_length=1)
    args.paired_rng_version = RNG_VERSION
    with encoding_rng(device, args.seed, 0):
        initial_state = world.encode_frames(initial_clip["observations"])[0]
    state_dim = int(initial_state.shape[-1])
    state_tokens = int(initial_state.shape[-2]) if initial_state.ndim == 3 else 1
    if state_tokens > args.max_state_tokens:
        raise ValueError(
            f"World-model state has {state_tokens} tokens; increase --max-state-tokens"
        )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(stream_seed(args.seed, 0, "actor_initialization"))
        actor_critic = LatentActorCritic(
            state_dim=state_dim,
            num_actions=args.num_actions,
            context_size=args.context_size,
            hidden_dim=args.hidden_dim,
            depth=args.attention_layers,
            heads=args.attention_heads,
            mlp_dim=args.attention_mlp_dim,
            action_embedding_dim=args.action_embedding_dim,
            max_state_tokens=args.max_state_tokens,
            dropout=args.dropout,
        ).to(device)
    bc_reference = setup_bc_reference(actor_critic, args, checkpoint_hash,
                                      tuple(initial_state.shape[1:]), sha256)
    initial_actor_digest = actor_digest(actor_critic)
    args.actor_initial_sha256 = tensor_digest(sorted(actor_critic.state_dict().items()))
    # Register inside the loaded agent for inference convenience. The optimizer
    # below still contains actor--critic parameters only.
    model.actor_critic = actor_critic
    actor_critic.train()
    optimizer = torch.optim.AdamW(
        actor_critic.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    start_update = 1
    return_range_ema = 0.0
    last_checkpoint = checkpoint_dir / "last.pt"
    if args.resume and last_checkpoint.is_file():
        payload = torch.load(last_checkpoint, map_location=device, weights_only=False)
        if payload["world_model_checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Resume checkpoint belongs to a different world model")
        if payload.get("auxiliary_head_checkpoint_sha256") != auxiliary_head_hash:
            raise ValueError("Resume checkpoint uses different auxiliary reward heads")
        if args.model == "nfwm" and payload["config"].get("nfwm_encode_noise", False) != args.nfwm_encode_noise:
            raise ValueError("Cannot resume an actor with a different real-latent noise distribution")
        if payload["config"].get("termination_calibration_sha256") != args.termination_calibration_sha256:
            raise ValueError("Cannot resume actor/critic with different termination calibration")
        check_resume_protocol(payload["config"], vars(args))
        actor_critic.load_state_dict(payload["actor_critic_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        return_range_ema = float(payload.get("return_range_ema", 0.0))
        start_update = int(payload["update"]) + 1
        torch.set_rng_state(payload["torch_rng_state"].cpu())
        if device.type == "cuda" and payload.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_state"]])
        if "sampler_rng_state" in payload:
            sampler.rng.bit_generator.state = payload["sampler_rng_state"]
        else:
            # The initialization sample has already been drawn. Legacy runs
            # saved no sampler RNG; replay only the subsequent training draws.
            for previous_update in range(1, start_update):
                context = (1 + ((previous_update - 1) % args.context_size)
                           if args.behavior_cloning_coefficient > 0 else 1)
                sampler.advance_rng(args.batch_size, context)
            print("Restored legacy data-sampler stream by replaying random draws.", flush=True)
        if "python_rng_state" in payload:
            random.setstate(payload["python_rng_state"])
            np.random.set_state(payload["numpy_rng_state"])
        if hasattr(model, "rollout_prior_generator"):
            if payload.get("rollout_prior_rng_state") is not None:
                model.rollout_prior_generator.set_state(payload["rollout_prior_rng_state"].cpu())
            else:
                # The old separate NFWM generator was never saved. Its exact
                # stream cannot be recovered: use a recorded independent stream
                # once, then persist it at every new checkpoint.
                resumed_prior_seed = args.seed + start_update
                model.rollout_prior_generator.manual_seed(resumed_prior_seed)
                print(f"Legacy NFWM prior RNG missing; migration seed={resumed_prior_seed}; "
                      "not a bitwise continuation of the old random stream.", flush=True)

    configuration = {
        "policy_initialization": ("BC checkpoint" if args.initialize_from_bc else "random"),
        "start_update_this_process": start_update,
        "optimizer_state_entries_at_start": len(optimizer.state),
        "scratch_bc_run_id": args.scratch_bc_run_id,
        "nfwm_real_latent_noise": args.nfwm_encode_noise if args.model == "nfwm" else None,
        "nfwm_encoder_noise_seed": args.seed if args.model == "nfwm" else None,
        "termination_calibration_parameters": termination_parameters,
        "termination_calibration_sha256": args.termination_calibration_sha256,
        "schema_version": "frozen-world-model-latent-actor-critic-config-v3",
        "game": args.game,
        "imagined_reward_head": "unused_bc_only" if args.training_mode == "bc_only" else "predictor",
        "args": vars(args) | {
            "checkpoint": str(args.checkpoint.resolve()),
            "dataset": str(args.dataset.resolve()),
            "output_dir": str(output_dir),
            "auxiliary_head_checkpoint": (
                str(args.auxiliary_head_checkpoint.resolve())
                if args.auxiliary_head_checkpoint is not None
                else None
            ),
        },
        "world_model": model_info,
        "world_model_checkpoint_sha256": checkpoint_hash,
        "auxiliary_head_checkpoint": (
            str(args.auxiliary_head_checkpoint.resolve())
            if args.auxiliary_head_checkpoint is not None
            else None
        ),
        "auxiliary_head_checkpoint_sha256": auxiliary_head_hash,
        "auxiliary_head_training_epoch": (
            int(auxiliary_head_payload["epoch"])
            if auxiliary_head_payload is not None
            else None
        ),
        "auxiliary_head_selected_epochs": (
            auxiliary_head_payload.get("selected_epochs") if auxiliary_head_payload is not None else None
        ),
        "auxiliary_head_selected_epoch": (
            auxiliary_head_payload.get("selected_epochs", {}).get(args.reward_head)
            if auxiliary_head_payload is not None else None
        ),
        "world_model_parameters": world_model_parameter_count,
        "actor_critic_parameters": sum(parameter.numel() for parameter in actor_critic.parameters()),
        "initial_state_shape": list(initial_state.shape[1:]),
        "dataset_transitions": sampler.num_transitions,
        "gradient_boundary": "all world-model inference runs under torch.inference_mode; latent tensors cloned and detached",
        "one_frame_start": args.training_mode == "actor_critic",
        "policy_training_input": (
            "real dataset latent contexts of length 1, 2, and 3"
            if args.training_mode == "bc_only"
            else "one real latent followed by imagined transitions"
        ),
        "return_estimator": (
            "unused; supervised behavior cloning only"
            if args.training_mode == "bc_only"
            else "REINFORCE actor with critic baseline and lambda returns"
        ),
        "offline_regularization": (
            "none"
            if args.behavior_cloning_coefficient == 0.0
            and args.action_prior_kl_coefficient == 0.0
            and args.bc_reference_kl_coefficient == 0.0
            else {
                "behavior_cloning_coefficient": args.behavior_cloning_coefficient,
                "action_prior_kl_coefficient": args.action_prior_kl_coefficient,
                "bc_reference_kl_coefficient": args.bc_reference_kl_coefficient,
                "bc_reference_kl_direction": "D(current_policy || frozen_BC_policy), same latent/action history",
            }
        ),
        "reward_source": "unused_bc_only" if args.training_mode == "bc_only" else "predictor final-hidden auxiliary head",
        "empirical_action_probabilities": sampler.action_probabilities.tolist(),
    }
    atomic_json(output_dir / "config.json", configuration)
    print(json.dumps(configuration, indent=2, sort_keys=True), flush=True)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    except Exception as error:  # pragma: no cover - optional monitoring only
        print(f"TensorBoard disabled: {error}", flush=True)

    metrics_path = output_dir / "metrics.jsonl"
    started = time.time()
    last_metrics: dict[str, Any] = {}
    try:
        for update in range(start_update, args.updates + 1):
            update_started = time.time()
            critic_warmup = args.training_mode == 'actor_critic' and update <= args.critic_warmup_updates
            if bc_reference is not None:
                set_critic_warmup(actor_critic, critic_warmup)
            # These streams do not depend on reward head, BC coefficient or earlier
            # imagination calls. The sampler owns a separate NumPy generator.
            torch.manual_seed(stream_seed(args.seed, update, "policy_actions"))
            if hasattr(model, "rollout_prior_generator"):
                model.rollout_prior_generator.manual_seed(stream_seed(args.seed, update, "world_prior"))
            diagnostics = {}
            behavior_cloning_enabled = args.behavior_cloning_coefficient > 0.0
            behavior_context_length = (
                1 + ((update - 1) % args.context_size)
                if behavior_cloning_enabled
                else 1
            )
            training_clip = sampler.sample(
                args.batch_size,
                context_length=behavior_context_length,
            )
            with encoding_rng(device, args.seed, update):
                real_state_history = world.encode_frames(training_clip["observations"])
            if update <= 3 or (args.gradient_diagnostics_every > 0 and update % args.gradient_diagnostics_every == 0):
                diagnostics["training_clip_sha256"] = tensor_digest([(key, torch.from_numpy(value)) for key, value in sorted(training_clip.items())])
                diagnostics["real_latent_sha256"] = tensor_digest(list(enumerate(real_state_history)))
            if behavior_cloning_enabled:
                real_action_history_tensor = torch.from_numpy(
                    training_clip["action_history"]
                ).to(device=device, dtype=torch.long)
                real_action_history = [
                    real_action_history_tensor[:, index]
                    for index in range(real_action_history_tensor.shape[1])
                ]
                behavior_target = torch.from_numpy(training_clip["target_action"]).to(
                    device=device,
                    dtype=torch.long,
                )
                behavior_logits, _ = actor_critic(
                    real_state_history,
                    real_action_history,
                )
                behavior_cloning_loss = F.cross_entropy(
                    behavior_logits,
                    behavior_target,
                    label_smoothing=0.01,
                )
                behavior_cloning_accuracy = float(
                    (behavior_logits.argmax(dim=-1) == behavior_target)
                    .float()
                    .mean()
                )
            else:
                behavior_cloning_loss = real_state_history[-1].new_zeros(())
                behavior_cloning_accuracy = 0.0

            if args.training_mode == "bc_only":
                # Strict ablation: do not call the predictor, reward head, or
                # termination head, and do not construct actor/value returns.
                loss = args.behavior_cloning_coefficient * behavior_cloning_loss
                if args.gradient_diagnostics_every > 0 and (update == 1 or update % args.gradient_diagnostics_every == 0):
                    diagnostics.update(gradient_diagnostics({"bc": loss}, actor_critic.parameters()))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    actor_critic.parameters(), args.max_grad_norm
                )
                optimizer.step()

                if not math.isfinite(float(loss.detach())):
                    raise FloatingPointError(f"Non-finite BC loss at update {update}")
                frozen_gradients = sum(
                    parameter.grad is not None for parameter in frozen_parameters
                )
                if frozen_gradients:
                    raise RuntimeError(
                        f"Detected gradients on {frozen_gradients} frozen "
                        "world-model parameters"
                    )

                with torch.no_grad():
                    behavior_distribution = Categorical(logits=behavior_logits)
                    predicted_actions = behavior_logits.argmax(dim=-1)
                    action_frequencies = torch.bincount(
                        predicted_actions, minlength=args.num_actions
                    ).float()
                    action_frequencies /= action_frequencies.sum().clamp_min(1.0)
                    target_action_frequencies = torch.bincount(
                        behavior_target, minlength=args.num_actions
                    ).float()
                    target_action_frequencies /= target_action_frequencies.sum().clamp_min(1.0)

                last_metrics = {
                    **diagnostics,
                    "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                    "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None,
                    "update": update,
                    "elapsed_seconds": time.time() - started,
                    "update_seconds": time.time() - update_started,
                    "training_mode": "bc_only",
                    "loss": float(loss.detach()),
                    "policy_loss": 0.0,
                    "value_loss": 0.0,
                    "behavior_cloning_loss": float(behavior_cloning_loss.detach()),
                    "behavior_cloning_accuracy": behavior_cloning_accuracy,
                    "behavior_cloning_enabled": True,
                    "behavior_context_length": behavior_context_length,
                    "action_prior_kl": 0.0,
                    "action_prior_kl_enabled": False,
                    "grad_norm": float(grad_norm),
                    "imagined_return_t0": None,
                    "predicted_reward_mean": None,
                    "predicted_reward_std": None,
                    "predicted_termination_probability": None,
                    "policy_entropy": float(behavior_distribution.entropy().mean()),
                    "action_frequency_max": float(action_frequencies.max()),
                    "action_frequency_min": float(action_frequencies.min()),
                    "action_frequencies": action_frequencies.cpu().tolist(),
                    "target_action_frequencies": target_action_frequencies.cpu().tolist(),
                    "value_mean": None,
                    "advantage_normalization": None,
                    "advantage_mean": None,
                    "advantage_std": None,
                    "normalized_advantage_mean": None,
                    "normalized_advantage_std": None,
                    "advantage_scale": None,
                    "return_percentile_low": None,
                    "return_percentile_high": None,
                    "return_range_batch": None,
                    "return_range_ema": None,
                    "world_model_gradients": frozen_gradients,
                }

                if update == 1 or update % args.log_every == 0 or update == args.updates:
                    with metrics_path.open("a") as handle:
                        handle.write(json.dumps(last_metrics, sort_keys=True) + "\n")
                    print(json.dumps(last_metrics, sort_keys=True), flush=True)
                    atomic_json(output_dir / "latest_metrics.json", last_metrics)
                    if writer is not None:
                        for key, value in last_metrics.items():
                            if (
                                key not in {"update", "elapsed_seconds"}
                                and isinstance(value, (int, float))
                            ):
                                writer.add_scalar(key, value, update)
                        writer.flush()

                if update % args.checkpoint_every == 0 or update == args.updates:
                    payload = checkpoint_payload(
                        actor_critic,
                        optimizer,
                        update,
                        args,
                        tuple(initial_state.shape[1:]),
                        checkpoint_hash,
                        auxiliary_head_hash,
                        return_range_ema,
                        sampler,
                        model,
                    )
                    numbered = checkpoint_dir / f"actor_critic_update_{update:06d}.pt"
                    atomic_torch_save(numbered, payload)
                    atomic_torch_save(last_checkpoint, payload)
                    atomic_json(output_dir / "checkpoint_progress.json", {"update": update})
                continue

            # Imagined control always starts from exactly the final real frame,
            # with no action history, even when the auxiliary BC context is longer.
            initial_state = real_state_history[-1]
            state_history = [initial_state]
            # The first imagined state is a real encoding. Subsequent policy
            # states may be means; dynamics ALWAYS retain the sampled history.
            use_policy_mean = args.imagined_policy_input == "mu"
            policy_state_history = [initial_state]
            policy_world_squared_gaps = []
            action_history: list[torch.Tensor] = []
            log_probabilities: list[torch.Tensor] = []
            policy_logits: list[torch.Tensor] = []
            reference_logits: list[torch.Tensor] = []
            entropies: list[torch.Tensor] = []
            values: list[torch.Tensor] = []
            rewards: list[torch.Tensor] = []
            termination_logits: list[torch.Tensor] = []
            sampled_actions: list[torch.Tensor] = []

            for _ in range(args.horizon):
                logits, value = actor_critic(
                    policy_state_history if use_policy_mean else state_history,
                    action_history,
                )
                if bc_reference is not None:
                    with torch.no_grad():
                        ref_logits, _ = bc_reference(
                            policy_state_history if use_policy_mean else state_history, action_history)
                    reference_logits.append(ref_logits)
                distribution = Categorical(logits=logits)
                action = distribution.sample()
                log_probabilities.append(distribution.log_prob(action))
                policy_logits.append(logits)
                entropies.append(distribution.entropy())
                values.append(value)
                sampled_actions.append(action.detach())

                predictor_actions = [*action_history, action]
                if use_policy_mean:
                    next_state, reward, termination_logit, next_policy_state = world.step(
                        state_history, predictor_actions, return_policy_mean=True,
                    )
                    policy_state_history.append(next_policy_state)
                    policy_world_squared_gaps.append((next_state - next_policy_state).square().mean())
                else:
                    next_state, reward, termination_logit = world.step(
                        state_history, predictor_actions,
                    )
                rewards.append(reward)
                termination_logits.append(termination_logit)
                state_history.append(next_state)
                action_history.append(action.detach())
                if len(state_history) > args.context_size:
                    state_history = state_history[-args.context_size :]
                    if use_policy_mean:
                        policy_state_history = policy_state_history[-args.context_size :]
                    action_history = action_history[-(args.context_size - 1) :]

            with torch.no_grad():
                _, final_value = actor_critic(
                    policy_state_history if use_policy_mean else state_history,
                    action_history,
                )

            log_probability_tensor = torch.stack(log_probabilities, dim=1)
            policy_logit_tensor = torch.stack(policy_logits, dim=1)
            entropy_tensor = torch.stack(entropies, dim=1)
            value_tensor = torch.stack(values, dim=1)
            reward_tensor = torch.stack(rewards, dim=1)
            termination_tensor = torch.stack(termination_logits, dim=1)
            termination_probability = (
                calibrated_logits(termination_tensor, termination_parameters).sigmoid()
                if termination_parameters is not None else termination_tensor.sigmoid()
            )
            continuation_tensor = (1.0 - termination_probability).clamp(0.0, 1.0)
            return_tensor = lambda_returns(
                reward_tensor,
                continuation_tensor,
                value_tensor,
                final_value,
                args.gamma,
                args.lambda_return,
            )
            weight_tensor = discount_weights(continuation_tensor, args.gamma)
            weight_sum = weight_tensor.sum().clamp_min(1.0)
            raw_advantage = return_tensor.detach() - value_tensor.detach()
            flat_returns = return_tensor.detach().float().flatten()
            return_percentile_low = torch.quantile(
                flat_returns,
                args.return_range_low_percentile / 100.0,
            )
            return_percentile_high = torch.quantile(
                flat_returns,
                args.return_range_high_percentile / 100.0,
            )
            return_range_batch = float(
                (return_percentile_high - return_percentile_low).detach()
            )
            if args.advantage_normalization == "dreamer3_return_range":
                return_range_ema = (
                    (1.0 - args.return_range_ema_rate) * return_range_ema
                    + args.return_range_ema_rate * return_range_batch
                )
                advantage_scale = max(
                    args.return_range_min_scale,
                    return_range_ema,
                )
                # Dreamer 3 scales raw advantages without centering them. The
                # floor prevents sparse, noisy return differences from being
                # amplified to unit variance.
                advantage = raw_advantage / advantage_scale
            else:
                advantage_scale = float(raw_advantage.std(unbiased=False).detach()) + 1e-8
                advantage = (raw_advantage - raw_advantage.mean()) / advantage_scale

            policy_loss = -(
                weight_tensor
                * (log_probability_tensor * advantage + args.entropy_coefficient * entropy_tensor)
            ).sum() / weight_sum
            value_loss_elements = F.smooth_l1_loss(
                value_tensor,
                return_tensor.detach(),
                reduction="none",
            )
            value_loss = (weight_tensor * value_loss_elements).sum() / weight_sum
            if args.action_prior_kl_coefficient > 0.0:
                policy_log_probabilities = F.log_softmax(policy_logit_tensor, dim=-1)
                policy_probabilities = policy_log_probabilities.exp()
                empirical_action_prior = torch.as_tensor(
                    sampler.action_probabilities,
                    device=device,
                    dtype=policy_log_probabilities.dtype,
                ).clamp_min(1e-8)
                action_prior_kl_elements = (
                    policy_probabilities
                    * (policy_log_probabilities - empirical_action_prior.log())
                ).sum(dim=-1)
                action_prior_kl = (
                    weight_tensor * action_prior_kl_elements
                ).sum() / weight_sum
            else:
                action_prior_kl = policy_loss.new_zeros(())
            reference_kl = (conditional_kl(policy_logit_tensor, torch.stack(reference_logits, dim=1), weight_tensor)
                            if bc_reference is not None else policy_loss.new_zeros(()))
            loss = (
                policy_loss
                + args.value_coefficient * value_loss
                + args.behavior_cloning_coefficient * behavior_cloning_loss
                + args.action_prior_kl_coefficient * action_prior_kl
                + args.bc_reference_kl_coefficient * reference_kl
            )
            if critic_warmup:
                loss = args.value_coefficient * value_loss

            if args.gradient_diagnostics_every > 0 and (update == 1 or update % args.gradient_diagnostics_every == 0):
                diagnostics.update(gradient_diagnostics({
                    "policy": policy_loss,
                    "critic": args.value_coefficient * value_loss,
                    "bc": args.behavior_cloning_coefficient * behavior_cloning_loss,
                    "kl": args.action_prior_kl_coefficient * action_prior_kl,
                    "bc_reference_kl": args.bc_reference_kl_coefficient * reference_kl,
                }, actor_critic.parameters()))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                actor_critic.parameters(), args.max_grad_norm
            )
            optimizer.step()

            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError(f"Non-finite actor loss at update {update}")
            frozen_gradients = sum(parameter.grad is not None for parameter in frozen_parameters)
            if frozen_gradients:
                raise RuntimeError(f"Detected gradients on {frozen_gradients} frozen world-model parameters")
            if bc_reference is not None and any(p.grad is not None for p in bc_reference.parameters()):
                raise RuntimeError('Frozen BC reference received gradients')
            if critic_warmup and (update == args.critic_warmup_updates or update % args.checkpoint_every == 0):
                if actor_digest(actor_critic) != initial_actor_digest:
                    raise RuntimeError('Critic warmup changed actor/shared weights')

            action_tensor = torch.stack(sampled_actions, dim=1)
            action_frequencies = torch.bincount(
                action_tensor.flatten(), minlength=args.num_actions
            ).float()
            action_frequencies /= action_frequencies.sum().clamp_min(1.0)
            last_metrics = {
                **diagnostics,
                "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None,
                "update": update,
                "elapsed_seconds": time.time() - started,
                "update_seconds": time.time() - update_started,
                "loss": float(loss.detach()),
                "imagined_policy_input": args.imagined_policy_input,
                "phase": "critic_warmup" if critic_warmup else "imagination_rl",
                "actor_updates": max(0, update - args.critic_warmup_updates),
                "bc_reference_kl": float(reference_kl.detach()),
                "weighted_bc_reference_kl": args.bc_reference_kl_coefficient * float(reference_kl.detach()),
                "bc_reference_gradients": 0,
                "bc_reference_sha256": args.bc_reference_sha256,
                "policy_world_latent_rms_gap": (
                    float(torch.stack(policy_world_squared_gaps).mean().sqrt())
                    if use_policy_mean else 0.0
                ),
                "policy_loss": float(policy_loss.detach()),
                "value_loss": float(value_loss.detach()),
                "behavior_cloning_loss": float(behavior_cloning_loss.detach()),
                "behavior_cloning_accuracy": behavior_cloning_accuracy,
                "behavior_cloning_enabled": behavior_cloning_enabled,
                "behavior_context_length": behavior_context_length,
                "action_prior_kl": float(action_prior_kl.detach()),
                "action_prior_kl_enabled": args.action_prior_kl_coefficient > 0.0,
                "grad_norm": float(grad_norm),
                "imagined_return_t0": float(return_tensor[:, 0].mean()),
                "predicted_reward_mean": float(reward_tensor.mean()),
                "predicted_reward_std": float(reward_tensor.std(unbiased=False)),
                "predicted_termination_probability": float(termination_probability.mean()),
                "raw_predicted_termination_score": float(termination_tensor.sigmoid().mean()),
                "imagined_discount_weight_sum": float(weight_tensor.sum(dim=1).mean()),
                "policy_entropy": float(entropy_tensor.mean().detach()),
                "action_frequency_max": float(action_frequencies.max()),
                "action_frequency_min": float(action_frequencies.min()),
                "action_frequencies": action_frequencies.cpu().tolist(),
                "value_mean": float(value_tensor.mean().detach()),
                "advantage_normalization": args.advantage_normalization,
                "advantage_mean": float(raw_advantage.mean()),
                "advantage_std": float(raw_advantage.std(unbiased=False)),
                "normalized_advantage_mean": float(advantage.mean()),
                "normalized_advantage_std": float(advantage.std(unbiased=False)),
                "advantage_scale": float(advantage_scale),
                "return_percentile_low": float(return_percentile_low),
                "return_percentile_high": float(return_percentile_high),
                "return_range_batch": return_range_batch,
                "return_range_ema": float(return_range_ema),
                "world_model_gradients": frozen_gradients,
            }

            if update == 1 or update % args.log_every == 0 or update == args.updates:
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(last_metrics, sort_keys=True) + "\n")
                print(json.dumps(last_metrics, sort_keys=True), flush=True)
                atomic_json(output_dir / "latest_metrics.json", last_metrics)
                if writer is not None:
                    for key, value in last_metrics.items():
                        if key not in {"update", "elapsed_seconds"} and isinstance(value, (int, float)):
                            writer.add_scalar(key, value, update)
                    writer.flush()

            if update % args.checkpoint_every == 0 or update == args.updates:
                payload = checkpoint_payload(
                    actor_critic,
                    optimizer,
                    update,
                    args,
                    tuple(initial_state.shape[1:]),
                    checkpoint_hash,
                    auxiliary_head_hash,
                    return_range_ema,
                    sampler,
                    model,
                )
                numbered = checkpoint_dir / f"actor_critic_update_{update:06d}.pt"
                atomic_torch_save(numbered, payload)
                atomic_torch_save(last_checkpoint, payload)
                atomic_json(output_dir / "checkpoint_progress.json", {"update": update})

        (output_dir / "FAILED").unlink(missing_ok=True)
        (output_dir / "COMPLETE").write_text(
            f"completed_update={args.updates}\nelapsed_seconds={time.time() - started:.6f}\n"
        )
    except BaseException:
        (output_dir / "FAILED").write_text(
            f"last_update={last_metrics.get('update', start_update - 1)}\n"
        )
        raise
    finally:
        sampler.close()
        if writer is not None:
            writer.close()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
