import argparse
import csv
import gc
import hashlib
import json
import os
import re
import time
import types
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from sklearn import preprocessing
from stable_worldmodel.solver import CEMSolver
from torchvision.transforms import v2 as transforms

from checkpoint import load_nfwm


TASKS = {
    "pusht": {
        "title": "PushT",
        "dataset": "pusht_expert_val",
        "process_keys": ["action", "proprio", "state"],
        "world": {"env_name": "swm/PushT-v1"},
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {
                "method": "_set_goal_state",
                "args": {"goal_state": {"value": "goal_state"}},
            },
        ],
    },
    "reacher": {
        "title": "Reacher",
        "dataset": "reacher",
        "process_keys": ["action"],
        "world": {
            "env_name": "swm/ReacherDMControl-v0",
            "task": "qpos_match",
        },
        "callables": [
            {
                "method": "set_state",
                "args": {
                    "qpos": {"value": "qpos"},
                    "qvel": {"value": "qvel"},
                },
            },
            {
                "method": "set_target_qpos",
                "args": {"target_qpos": {"value": "goal_qpos"}},
            },
        ],
    },
    "cube": {
        "title": "Cube",
        "dataset": "ogbench/cube_single_expert",
        "process_keys": ["action"],
        "world": {
            "env_name": "swm/OGBCube-v0",
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
        "callables": [
            {
                "method": "set_state",
                "args": {
                    "qpos": {"value": "qpos"},
                    "qvel": {"value": "qvel"},
                },
            },
            {
                "method": "set_target_pos",
                "args": {
                    "cube_id": {"value": 0, "in_dataset": False},
                    "target_pos": {"value": "goal_privileged_block_0_pos"},
                    "target_quat": {"value": "goal_privileged_block_0_quat"},
                },
            },
        ],
    },
    "tworoom": {
        "title": "TwoRoom",
        "dataset": "tworoom",
        "process_keys": ["action", "proprio"],
        "world": {"env_name": "swm/TwoRoom-v1"},
        "callables": [
            {
                "method": "_set_state",
                "args": {"state": {"value": "proprio"}},
            },
            {
                "method": "_set_goal_state",
                "args": {"goal_state": {"value": "goal_proprio"}},
            },
        ],
    },
    "tworoom_teleport": {
        "title": "TwoRoom Teleport V5",
        "dataset": "teleport/tworoom_teleport_v5_exactgoal_eval",
        "process_keys": ["action", "proprio"],
        "world": {"env_name": "nfwm/TwoRoomTeleport-v0"},
        "callables": [
            {
                "method": "_set_state",
                "args": {"state": {"value": "proprio"}},
            },
            {
                "method": "_set_goal_state",
                "args": {"goal_state": {"value": "goal_proprio"}},
            },
            {
                "method": "_set_teleport_episode",
                "args": {"episode_idx": {"value": "ep_idx"}},
            },
        ],
    },
}


def register_tworoom_teleport_env() -> None:
    env_id = TASKS["tworoom_teleport"]["world"]["env_name"]
    if env_id not in gym.registry:
        gym.register(
            id=env_id,
            entry_point=("teleport_env:TeleportTwoRoomEnv"),
        )


class DeterministicGaussianNoise:
    """Apply a reproducible corruption determined by the image contents."""

    def __init__(self, std: float, seed: int):
        self.std = float(std)
        self.seed = int(seed)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return image

        image_cpu = image.detach().to(device="cpu").contiguous()
        digest = hashlib.blake2b(
            image_cpu.numpy().tobytes(),
            digest_size=8,
            person=b"nfwm-eval-noise",
        ).digest()
        content_seed = int.from_bytes(digest, byteorder="little", signed=False)
        noise_seed = (self.seed ^ content_seed) & ((1 << 63) - 1)
        generator = torch.Generator(device="cpu").manual_seed(noise_seed)
        noise = torch.randn(
            image_cpu.shape,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        ).to(device=image.device, dtype=image.dtype)
        return image + self.std * noise


def image_transform(
    img_size: int,
    preprocess: str,
    *,
    noise_std: float = 0.0,
    noise_seed: int = 0,
):
    steps = [
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
    ]
    if preprocess == "imagenet":
        steps.append(transforms.Normalize(**spt.data.dataset_stats.ImageNet))
    elif preprocess != "raw":
        raise ValueError(f"Unknown image preprocessing: {preprocess}")
    steps.append(transforms.Resize(size=img_size))
    if noise_std > 0:
        # Training injects pixel noise after resize/normalization as well.
        steps.append(DeterministicGaussianNoise(noise_std, noise_seed))
    return transforms.Compose(steps)


def episode_positions_for_rows(dataset, rows):
    """Return episode ids, local steps, and lengths for flattened dataset rows."""
    rows = np.asarray(rows, dtype=np.int64)
    column_names = set(dataset.column_names)
    episode_key = None
    if "episode_idx" in column_names:
        episode_key = "episode_idx"
    elif "ep_idx" in column_names:
        episode_key = "ep_idx"

    if episode_key is not None and "step_idx" in column_names:
        row_data = dataset.get_row_data(rows)
        episode_ids = np.asarray(row_data[episode_key])
        starts = np.asarray(row_data["step_idx"])
        episode_lengths = {
            episode_id: length
            for episode_id, length in zip(
                np.unique(dataset.get_col_data(episode_key)),
                dataset.lengths,
                strict=True,
            )
        }
        lengths = np.asarray(
            [episode_lengths[episode_id] for episode_id in episode_ids]
        )
        return episode_ids, starts, lengths

    offsets = np.asarray(dataset.offsets, dtype=np.int64)
    all_lengths = np.asarray(dataset.lengths, dtype=np.int64)
    episode_ids = np.searchsorted(offsets, rows, side="right") - 1
    if np.any(episode_ids < 0):
        raise ValueError("Dataset rows precede the first episode offset")
    starts = rows - offsets[episode_ids]
    lengths = all_lengths[episode_ids]
    if np.any(starts < 0) or np.any(starts >= lengths):
        raise ValueError("Dataset rows do not map to valid episode-local steps")
    return episode_ids, starts, lengths


def build_eval_subset(dataset, num_eval: int, goal_offset: int, seed: int):
    valid_counts = np.maximum(np.asarray(dataset.lengths) - goal_offset, 0)
    valid_rows = np.concatenate(
        [
            np.arange(offset, offset + count, dtype=np.int64)
            for offset, count in zip(dataset.offsets, valid_counts, strict=True)
            if count > 0
        ]
    )
    if len(valid_rows) < num_eval:
        raise ValueError(f"Only {len(valid_rows)} valid starts for num_eval={num_eval}")

    generator = np.random.default_rng(seed)
    selected = generator.choice(len(valid_rows) - 1, size=num_eval, replace=False)
    selected = np.sort(valid_rows[selected])
    episode_ids, starts, _ = episode_positions_for_rows(dataset, selected)
    return selected, episode_ids, starts


def load_eval_subset(dataset, path: str, num_eval: int, goal_offset: int):
    manifest_path = Path(path)
    with manifest_path.open() as handle:
        payload = json.load(handle)
    selected = np.asarray(
        payload["eval_rows"] if isinstance(payload, dict) else payload,
        dtype=np.int64,
    )
    if selected.ndim != 1 or len(selected) != num_eval:
        raise ValueError(
            f"{manifest_path} must contain exactly {num_eval} one-dimensional eval rows"
        )
    if len(np.unique(selected)) != len(selected):
        raise ValueError(f"{manifest_path} contains duplicate eval rows")
    if selected.min() < 0 or selected.max() >= len(dataset):
        raise ValueError(f"{manifest_path} contains rows outside the dataset")

    episode_ids, starts, episode_lengths = episode_positions_for_rows(dataset, selected)
    invalid = [
        int(row)
        for row, start, episode_length in zip(
            selected, starts, episode_lengths, strict=True
        )
        if int(start) + goal_offset >= int(episode_length)
    ]
    if invalid:
        raise ValueError(
            f"{manifest_path} has starts without a {goal_offset}-step goal: {invalid}"
        )
    return selected, episode_ids, starts


def validate_teleport_eval_subset(dataset, episodes, starts, goal_offset):
    chunks = dataset.load_chunk(
        np.asarray(episodes),
        np.asarray(starts),
        np.asarray(starts) + goal_offset + 1,
    )
    branch_counts = {"upper": 0, "lower": 0}
    crossing_steps = []
    for episode, start, chunk in zip(episodes, starts, chunks, strict=True):
        positions = np.asarray(chunk["proprio"])
        jump_steps = np.flatnonzero(
            np.linalg.norm(np.diff(positions, axis=0), axis=1) > 20.0
        )
        if len(jump_steps) != 1:
            raise ValueError(
                "TwoRoom Teleport evaluation slice must contain exactly one "
                f"teleport transition: episode={int(episode)} "
                f"start={int(start)} jumps={jump_steps.tolist()}"
            )
        branch = "upper" if int(episode) % 2 == 0 else "lower"
        branch_counts[branch] += 1
        crossing_steps.append(int(jump_steps[0]))
    return {
        "verified_slices": len(chunks),
        "branch_counts": branch_counts,
        "crossing_steps_within_slice": crossing_steps,
    }


def build_processors(dataset, keys):
    processors = {}
    for key in keys:
        values = dataset.get_col_data(key)
        if values.ndim == 1:
            values = values[:, None]
        values = values[np.isfinite(values).all(axis=1)]
        scaler = preprocessing.StandardScaler().fit(values)
        processors[key] = scaler
        if key != "action":
            processors[f"goal_{key}"] = scaler
    return processors


def available_epochs(run_dir: Path):
    epochs = []
    for path in run_dir.glob("weights_epoch_*.pt"):
        match = re.fullmatch(r"weights_epoch_(\d+)\.pt", path.name)
        if match:
            epochs.append(int(match.group(1)))
    return sorted(set(epochs))


def resolve_epochs(run_dir: Path, spec: str):
    available = available_epochs(run_dir)
    if not available:
        raise FileNotFoundError(f"No epoch checkpoints found in {run_dir}")
    if spec.strip().lower() == "all":
        return available

    selected = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        epoch = available[-1] if item == "last" else int(item)
        if epoch not in available:
            raise ValueError(f"Epoch {epoch} is unavailable; choices are {available}")
        if epoch not in selected:
            selected.append(epoch)
    return selected


def completed_epochs(path: Path):
    if not path.exists():
        return set()
    completed = set()
    with path.open() as handle:
        for line in handle:
            if line.strip():
                completed.add(int(json.loads(line)["epoch"]))
    return completed


def read_rows(path: Path):
    rows = {}
    if path.exists():
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows[int(row["epoch"])] = row
    return [rows[epoch] for epoch in sorted(rows)]


def validate_resume_protocol(args, rows, result_path: Path) -> None:
    if not rows:
        return
    required = {
        "eval_input_noise_std",
        "eval_input_noise_seed",
        "eval_register_noise",
        "eval_register_noise_seed",
    }
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise RuntimeError(
            f"Refusing to mix legacy clean-input results in {result_path}; "
            f"missing metadata: {missing}. Use a new output directory."
        )
    for row in rows:
        if int(row["eval_input_noise_seed"]) != args.eval_input_noise_seed:
            raise RuntimeError(
                f"Noise seed mismatch in {result_path}: "
                f"stored={row['eval_input_noise_seed']} requested={args.eval_input_noise_seed}"
            )
        if bool(row["eval_register_noise"]) != bool(args.eval_register_noise):
            raise RuntimeError(f"Register-noise mismatch in {result_path}")
        if int(row["eval_register_noise_seed"]) != args.eval_register_noise_seed:
            raise RuntimeError(f"Register-noise seed mismatch in {result_path}")
        if args.eval_input_noise_std is not None and not np.isclose(
            float(row["eval_input_noise_std"]), args.eval_input_noise_std
        ):
            raise RuntimeError(
                f"Input-noise mismatch in {result_path}: "
                f"stored={row['eval_input_noise_std']} "
                f"requested={args.eval_input_noise_std}"
            )


def write_outputs(args, rows, output_dir: Path):
    stem = f"cem_{args.cem_num_samples}_{args.cem_n_steps}_{args.cem_topk}"
    csv_path = output_dir / f"{stem}_metrics.csv"
    fields = [
        "task",
        "label",
        "run_id",
        "epoch",
        "success_rate",
        "evaluation_time",
        "checkpoint",
        "dataset",
        "num_eval",
        "seed",
        "goal_offset_steps",
        "eval_budget",
        "plan_horizon",
        "receding_horizon",
        "action_block",
        "cem_num_samples",
        "cem_n_steps",
        "cem_topk",
        "cem_batch_size",
        "cost_particles",
        "cost_mode",
        "rollout_mode",
        "eval_input_noise_std",
        "eval_input_noise_seed",
        "eval_register_noise",
        "eval_register_noise_seed",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=180)
    ax.plot(
        [row["epoch"] for row in rows],
        [row["success_rate"] for row in rows],
        marker="o",
        markersize=3.5,
        linewidth=1.8,
        label=rows[0]["label"],
    )
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"{TASKS[args.task]['title']} CEM evaluation over training")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    plot_path = output_dir / f"{stem}_success_by_epoch.png"
    fig.savefig(plot_path)
    plt.close(fig)
    return csv_path, plot_path


def serializable_metrics(metrics):
    out = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def install_average_sample_cost(model, num_particles: int, *, stochastic: bool) -> None:
    """Average stochastic costs, reusing one cost for deterministic models."""
    if num_particles < 1:
        raise ValueError(f"cost_particles must be positive, got {num_particles}")
    if num_particles == 1 or not stochastic:
        if num_particles > 1:
            print(
                "deterministic particle equivalence: "
                f"requested={num_particles} effective_unique_particles=1",
                flush=True,
            )
        return

    single_sample_get_cost = model.get_cost

    def average_get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        del self
        cost_sum = None
        output_dtype = None
        for _ in range(num_particles):
            particle_cost = single_sample_get_cost(info_dict, action_candidates)
            output_dtype = particle_cost.dtype
            particle_cost = particle_cost.float()
            cost_sum = particle_cost if cost_sum is None else cost_sum + particle_cost
        return (cost_sum / num_particles).to(dtype=output_dtype)

    model.get_cost = types.MethodType(average_get_cost, model)


def evaluate_checkpoint(
    args, task_spec, dataset, processors, episodes, starts, checkpoint
):
    checkpoint_path = Path(args.cache_dir, "checkpoints", checkpoint)
    model = load_nfwm(checkpoint_path)
    if hasattr(model, "rollout_sample_prior"):
        model.rollout_sample_prior = args.rollout_mode == "sample"
    if hasattr(model, "rollout_prior_noise_scale"):
        model.rollout_prior_noise_scale = 1.0
    if hasattr(model, "planning_token_cost_mode"):
        model.planning_token_cost_mode = args.cost_mode

    if args.eval_input_noise_std is None:
        eval_input_noise_std = float(getattr(model, "noise_std", 0.0))
    else:
        eval_input_noise_std = float(args.eval_input_noise_std)
    if eval_input_noise_std < 0:
        raise ValueError(
            f"eval_input_noise_std must be non-negative, got {eval_input_noise_std}"
        )
    model.eval_register_noise = bool(args.eval_register_noise)
    model.eval_register_noise_seed = int(args.eval_register_noise_seed)
    model._eval_register_noise_cache = {}

    pixel_transform = image_transform(
        args.img_size,
        args.image_preprocess,
        noise_std=eval_input_noise_std,
        noise_seed=args.eval_input_noise_seed,
    )
    goal_transform = image_transform(
        args.img_size,
        args.image_preprocess,
        noise_std=eval_input_noise_std,
        noise_seed=args.eval_input_noise_seed + 1,
    )

    model = model.to(args.device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    install_average_sample_cost(
        model,
        args.cost_particles,
        stochastic=args.rollout_mode == "sample",
    )

    plan_config = swm.PlanConfig(
        horizon=args.plan_horizon,
        receding_horizon=args.receding_horizon,
        action_block=args.action_block,
    )
    solver = CEMSolver(
        model=model,
        batch_size=args.cem_batch_size,
        num_samples=args.cem_num_samples,
        var_scale=args.cem_var_scale,
        n_steps=args.cem_n_steps,
        topk=args.cem_topk,
        device=args.device,
        seed=args.seed,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_config,
        process=processors,
        transform={"pixels": pixel_transform, "goal": goal_transform},
    )

    world_kwargs = dict(task_spec["world"])
    world = swm.World(
        **world_kwargs,
        num_envs=args.num_eval,
        max_episode_steps=2 * args.eval_budget,
        image_shape=(224, 224),
    )
    world.set_policy(policy)
    start_time = time.time()
    try:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=starts.tolist(),
            goal_offset=args.goal_offset_steps,
            eval_budget=args.eval_budget,
            episodes_idx=episodes.tolist(),
            callables=task_spec["callables"],
            video=None,
        )
    finally:
        world.close()
    return metrics, time.time() - start_time, eval_input_noise_std


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", default="all")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument(
        "--processor-dataset-name",
        default="",
        help="Optional full training dataset used to fit action/state scalers.",
    )
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-rows-file", default="")
    parser.add_argument(
        "--skip-teleport-slice-validation",
        action="store_true",
        help="Use for a synthetic paired eval dataset whose middle frames are unused.",
    )
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument(
        "--image-preprocess", choices=["raw", "imagenet"], default="raw"
    )
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--cem-num-samples", type=int, default=300)
    parser.add_argument("--cem-n-steps", type=int, default=30)
    parser.add_argument("--cem-topk", type=int, default=30)
    parser.add_argument("--cem-var-scale", type=float, default=1.0)
    parser.add_argument("--cem-batch-size", type=int, default=1)
    parser.add_argument(
        "--cost-particles",
        type=int,
        default=1,
        help="Independent stochastic model rollouts averaged per CEM action candidate.",
    )
    parser.add_argument(
        "--cost-mode",
        choices=["all_tokens", "patches_only", "registers_only"],
        default="all_tokens",
    )
    parser.add_argument("--rollout-mode", choices=["sample", "mu"], default="sample")
    parser.add_argument(
        "--eval-input-noise-std",
        type=float,
        default=None,
        help=(
            "Gaussian pixel noise used for NFWM observations and goals. "
            "The default reads the training noise_std from each checkpoint."
        ),
    )
    parser.add_argument("--eval-input-noise-seed", type=int, default=42017)
    parser.add_argument(
        "--eval-register-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Match encoder register noise to training by default. "
            "Use --no-eval-register-noise only for a clean-register diagnostic."
        ),
    )
    parser.add_argument("--eval-register-noise-seed", type=int, default=42019)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    if args.task == "tworoom_teleport":
        register_tworoom_teleport_env()
    task_spec = TASKS[args.task]
    dataset_name = args.dataset_name or task_spec["dataset"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results.jsonl"

    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=task_spec["process_keys"],
        cache_dir=args.cache_dir,
    )
    processor_dataset = dataset
    if args.processor_dataset_name:
        processor_dataset = swm.data.HDF5Dataset(
            args.processor_dataset_name,
            keys_to_cache=task_spec["process_keys"],
            cache_dir=args.cache_dir,
        )
    processors = build_processors(processor_dataset, task_spec["process_keys"])
    if args.eval_rows_file:
        selected_rows, episodes, starts = load_eval_subset(
            dataset,
            args.eval_rows_file,
            args.num_eval,
            args.goal_offset_steps,
        )
    else:
        selected_rows, episodes, starts = build_eval_subset(
            dataset, args.num_eval, args.goal_offset_steps, args.seed
        )
    teleport_validation = None
    if args.task == "tworoom_teleport" and not args.skip_teleport_slice_validation:
        teleport_validation = validate_teleport_eval_subset(
            dataset, episodes, starts, args.goal_offset_steps
        )
    run_dir = Path(args.cache_dir, "checkpoints", args.run_id)
    epochs = resolve_epochs(run_dir, args.epochs)
    done = completed_epochs(result_path)
    validate_resume_protocol(args, read_rows(result_path), result_path)

    print(f"task={args.task} run={args.run_id} epochs={epochs}", flush=True)
    print(f"dataset={dataset_name} selected_rows={selected_rows.tolist()}", flush=True)
    if teleport_validation is not None:
        print(f"teleport_validation={teleport_validation}", flush=True)
    print(
        "eval_setting=",
        {
            "num_eval": args.num_eval,
            "seed": args.seed,
            "goal_offset": args.goal_offset_steps,
            "eval_budget": args.eval_budget,
            "plan": [args.plan_horizon, args.receding_horizon, args.action_block],
            "cem": [args.cem_num_samples, args.cem_n_steps, args.cem_topk],
            "cem_batch_size": args.cem_batch_size,
            "cost_particles": args.cost_particles,
            "img_size": args.img_size,
            "image_preprocess": args.image_preprocess,
            "cost_mode": args.cost_mode,
            "rollout_mode": args.rollout_mode,
            "eval_input_noise_std": (
                "checkpoint_training_noise"
                if args.eval_input_noise_std is None
                else args.eval_input_noise_std
            ),
            "eval_input_noise_seed": args.eval_input_noise_seed,
            "eval_register_noise": args.eval_register_noise,
            "eval_register_noise_seed": args.eval_register_noise_seed,
            "eval_rows_file": args.eval_rows_file or None,
            "processor_dataset_name": args.processor_dataset_name or dataset_name,
            "skip_teleport_slice_validation": args.skip_teleport_slice_validation,
        },
        flush=True,
    )

    for epoch in epochs:
        if epoch in done:
            print(f"skip_existing epoch={epoch}", flush=True)
            continue
        checkpoint = f"{args.run_id}/weights_epoch_{epoch}.pt"
        print(f"eval_start epoch={epoch} checkpoint={checkpoint}", flush=True)
        metrics, elapsed, eval_input_noise_std = evaluate_checkpoint(
            args,
            task_spec,
            dataset,
            processors,
            episodes,
            starts,
            checkpoint,
        )
        serial_metrics = serializable_metrics(metrics)
        row = {
            "task": args.task,
            "label": args.label,
            "run_id": args.run_id,
            "epoch": epoch,
            "success_rate": float(serial_metrics["success_rate"]),
            "evaluation_time": float(elapsed),
            "checkpoint": checkpoint,
            "dataset": dataset_name,
            "num_eval": args.num_eval,
            "seed": args.seed,
            "goal_offset_steps": args.goal_offset_steps,
            "eval_budget": args.eval_budget,
            "plan_horizon": args.plan_horizon,
            "receding_horizon": args.receding_horizon,
            "action_block": args.action_block,
            "cem_num_samples": args.cem_num_samples,
            "cem_n_steps": args.cem_n_steps,
            "cem_topk": args.cem_topk,
            "cem_batch_size": args.cem_batch_size,
            "cost_particles": args.cost_particles,
            "cost_mode": args.cost_mode,
            "rollout_mode": args.rollout_mode,
            "eval_input_noise_std": eval_input_noise_std,
            "eval_input_noise_seed": args.eval_input_noise_seed,
            "eval_register_noise": bool(args.eval_register_noise),
            "eval_register_noise_seed": args.eval_register_noise_seed,
            "episode_successes": serial_metrics.get("episode_successes"),
            "eval_rows": selected_rows.tolist(),
        }
        with result_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        rows = read_rows(result_path)
        csv_path, plot_path = write_outputs(args, rows, output_dir)
        print(
            f"eval_done epoch={epoch} success_rate={row['success_rate']} "
            f"elapsed={elapsed:.1f}s plot={plot_path}",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    rows = read_rows(result_path)
    csv_path, plot_path = write_outputs(args, rows, output_dir)
    print(f"final_csv={csv_path}", flush=True)
    print(f"final_plot={plot_path}", flush=True)


if __name__ == "__main__":
    main()
