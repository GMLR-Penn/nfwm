#!/usr/bin/env python
"""Closed-loop CEM evaluation on fixed LIBERO intermediate visual goals."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium.spaces import Box
import stable_worldmodel as swm
from stable_worldmodel.solver import CEMSolver

from libero_eval_utils import (
    ClampedCostModel,
    action_for_environment,
    action_statistics,
    annotate,
    display_frame,
    display_model_frame,
    imagine_plan,
    make_generator,
    preprocess_image,
)
from checkpoint import load_nfwm
from libero_uniform import (
    BASE_XY,
    OBJECTS,
    is_valid,
    joint_pose,
    set_joint_pose,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--action-stats-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-eval", type=int)
    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=1)
    parser.add_argument("--cem-num-samples", type=int, default=300)
    parser.add_argument("--cem-n-steps", type=int, default=30)
    parser.add_argument("--cem-topk", type=int, default=30)
    parser.add_argument("--cem-var-scale", type=float, default=1.0)
    parser.add_argument("--rollout-mode", choices=["sample", "mu"], default="sample")
    parser.add_argument(
        "--cost-mode",
        choices=["patches_only", "all_tokens", "registers_only"],
        default="all_tokens",
    )
    parser.add_argument("--eval-register-noise", action="store_true")
    parser.add_argument("--eval-input-noise-std", type=float, default=0.0)
    parser.add_argument("--eval-input-noise-seed", type=int, default=42017)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mug-position-tolerance", type=float, default=0.02)
    parser.add_argument("--mug-angle-tolerance-deg", type=float, default=15.0)
    parser.add_argument("--eef-position-tolerance", type=float, default=0.03)
    parser.add_argument("--eef-angle-tolerance-deg", type=float, default=20.0)
    parser.add_argument("--gripper-tolerance", type=float, default=0.02)
    return parser.parse_args()


def quaternion_error_degrees(value: np.ndarray, target: np.ndarray) -> float:
    value = np.asarray(value, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    value = value / max(float(np.linalg.norm(value)), 1e-12)
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    cosine = float(np.clip(abs(np.dot(value, target)), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(cosine))


def feature_dict(vector: np.ndarray) -> dict[str, np.ndarray]:
    vector = np.asarray(vector, dtype=np.float64)
    expected = 23
    if vector.shape != (expected,):
        raise ValueError(
            f"Expected a {expected}D task feature vector, got {vector.shape}"
        )
    return {
        "porcelain_mug_1_pos": vector[0:3],
        "porcelain_mug_1_quat": vector[3:7],
        "plate_1_pos": vector[7:10],
        "plate_1_quat": vector[10:14],
        "robot0_eef_pos": vector[14:17],
        "robot0_eef_quat": vector[17:21],
        "robot0_gripper_qpos": vector[21:23],
    }


def add_eval_input_noise(
    image: torch.Tensor,
    *,
    noise_std: float,
    seed: int,
) -> torch.Tensor:
    """Apply fixed evaluation noise without perturbing the rendered environment video."""
    if noise_std <= 0:
        return image
    generator = torch.Generator(device=image.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        image.shape,
        generator=generator,
        device=image.device,
        dtype=image.dtype,
    )
    return image + float(noise_std) * noise


def state_metrics(
    observation: dict[str, np.ndarray],
    goal: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, float | bool]:
    mug_pos = np.asarray(observation["porcelain_mug_1_pos"], dtype=np.float64)
    goal_mug_pos = np.asarray(goal["porcelain_mug_1_pos"], dtype=np.float64)
    plate_pos = np.asarray(observation["plate_1_pos"], dtype=np.float64)
    goal_plate_pos = np.asarray(goal["plate_1_pos"], dtype=np.float64)
    eef_pos = np.asarray(observation["robot0_eef_pos"], dtype=np.float64)
    goal_eef_pos = np.asarray(goal["robot0_eef_pos"], dtype=np.float64)
    gripper = np.asarray(observation["robot0_gripper_qpos"], dtype=np.float64)
    goal_gripper = np.asarray(goal["robot0_gripper_qpos"], dtype=np.float64)

    mug_position_error = float(np.linalg.norm(mug_pos - goal_mug_pos))
    mug_relative_position_error = float(
        np.linalg.norm((mug_pos - plate_pos) - (goal_mug_pos - goal_plate_pos))
    )
    mug_angle_error = quaternion_error_degrees(
        observation["porcelain_mug_1_quat"], goal["porcelain_mug_1_quat"]
    )
    eef_position_error = float(np.linalg.norm(eef_pos - goal_eef_pos))
    eef_angle_error = quaternion_error_degrees(
        observation["robot0_eef_quat"], goal["robot0_eef_quat"]
    )
    gripper_error = float(np.linalg.norm(gripper - goal_gripper))

    object_success = bool(
        mug_relative_position_error <= args.mug_position_tolerance
        and mug_angle_error <= args.mug_angle_tolerance_deg
    )
    strict_state_success = bool(
        object_success
        and eef_position_error <= args.eef_position_tolerance
        and eef_angle_error <= args.eef_angle_tolerance_deg
        and gripper_error <= args.gripper_tolerance
    )
    return {
        "mug_position_error_m": mug_position_error,
        "mug_relative_position_error_m": mug_relative_position_error,
        "mug_angle_error_deg": mug_angle_error,
        "eef_position_error_m": eef_position_error,
        "eef_angle_error_deg": eef_angle_error,
        "gripper_error": gripper_error,
        "object_success": object_success,
        "strict_state_success": strict_state_success,
    }


def set_delta_control(env) -> None:
    for robot in env.robots:
        robot.controller.use_delta = True


def reset_uniform_episode(
    env,
    *,
    episode_seed: int,
    perturbation_d: float,
    settle_steps: int,
    max_sampling_attempts: int = 100,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(episode_seed)
    rejection_reasons = []
    for _ in range(max_sampling_attempts):
        env.seed(episode_seed)
        raw_observation = env.reset()
        reset_pose = {name: joint_pose(env, name) for name in OBJECTS}
        base = {name: pose.copy() for name, pose in reset_pose.items()}
        for name in OBJECTS:
            base[name][:2] = BASE_XY[name]
        offsets = {
            name: rng.uniform(-perturbation_d, perturbation_d, size=2)
            for name in OBJECTS
        }
        requested = {name: pose.copy() for name, pose in base.items()}
        for name in OBJECTS:
            requested[name][:2] += offsets[name]
            set_joint_pose(env, name, requested[name])
        env.sim.forward()
        for _ in range(settle_steps):
            raw_observation, _, _, _ = env.step(
                np.asarray([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
            )
        settled = {name: joint_pose(env, name) for name in OBJECTS}
        valid, reason = is_valid(env, requested, settled)
        if valid:
            set_delta_control(env)
            return raw_observation
        rejection_reasons.append(reason)
    raise RuntimeError(
        f"Could not reproduce episode seed={episode_seed}; "
        f"rejections={rejection_reasons}"
    )


def main() -> None:
    args = parse_args()
    for path in (args.checkpoint, args.manifest, args.action_stats_dataset):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    state_path = Path(manifest["state_file"])
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state_data = np.load(state_path)
    rows = manifest["rows"]
    if args.num_eval is not None:
        rows = rows[: args.num_eval]
    if not rows:
        raise ValueError("The intermediate-goal manifest contains no samples")

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    model = load_nfwm(args.checkpoint, device=device).eval().requires_grad_(False)
    model.rollout_sample_prior = args.rollout_mode == "sample"
    model.rollout_prior_noise_scale = 1.0
    model.planning_token_cost_mode = args.cost_mode
    model.eval_register_noise = bool(args.eval_register_noise)

    action_mean, action_std, action_min, action_max = action_statistics(
        args.action_stats_dataset
    )
    normalized_low = (action_min - action_mean) / action_std
    normalized_high = (action_max - action_mean) / action_std
    block_low = torch.from_numpy(np.tile(normalized_low, args.action_block)).to(
        device=device, dtype=torch.float32
    )
    block_high = torch.from_numpy(np.tile(normalized_high, args.action_block)).to(
        device=device, dtype=torch.float32
    )
    cost_model = ClampedCostModel(model, block_low, block_high).to(device).eval()
    plan_config = swm.PlanConfig(
        horizon=args.plan_horizon,
        receding_horizon=args.receding_horizon,
        action_block=args.action_block,
    )
    solver = CEMSolver(
        model=cost_model,
        batch_size=1,
        num_samples=args.cem_num_samples,
        var_scale=args.cem_var_scale,
        n_steps=args.cem_n_steps,
        topk=args.cem_topk,
        device=device,
        seed=args.seed,
    )
    solver.configure(
        action_space=Box(
            low=-1.0,
            high=1.0,
            shape=(1, len(action_mean)),
            dtype=np.float32,
        ),
        n_envs=1,
        config=plan_config,
    )

    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=manifest["bddl"],
        camera_names=["agentview"],
        camera_heights=manifest["image_size"],
        camera_widths=manifest["image_size"],
        control_freq=20,
        horizon=500,
    )
    result_rows = []
    try:
        with h5py.File(manifest["dataset"], "r") as dataset:
            for local_index, row in enumerate(rows):
                sample_id = int(row["sample_id"])
                goal_observation = feature_dict(state_data["goal_features"][sample_id])
                goal_image = np.asarray(dataset["pixels"][int(row["goal_row"])])
                observation = reset_uniform_episode(
                    env,
                    episode_seed=int(row["episode_seed"]),
                    perturbation_d=float(manifest["perturbation_d"]),
                    settle_steps=int(manifest["settle_steps"]),
                )
                replay_actions = np.asarray(
                    dataset["action"][
                        int(row["episode_offset"]) : int(row["start_row"])
                    ],
                    dtype=np.float32,
                )
                for replay_step, action in enumerate(replay_actions):
                    observation, _, terminated, _ = env.step(
                        action_for_environment(action)
                    )
                    if terminated:
                        raise RuntimeError(
                            f"Episode {row['episode_index']} terminated while replaying "
                            f"to start_step={row['start_step']} at replay_step={replay_step}"
                        )
                dataset_start = np.asarray(
                    dataset["pixels"][int(row["start_row"])], dtype=np.float32
                )
                replay_start = np.asarray(
                    observation["agentview_image"], dtype=np.float32
                )
                replay_start_mae = float(np.mean(np.abs(replay_start - dataset_start)))
                if replay_start_mae > 2.0:
                    raise RuntimeError(
                        f"Start replay mismatch for sample={sample_id}: "
                        f"mae={replay_start_mae:.3f}"
                    )

                sample_noise_seed = args.eval_input_noise_seed + sample_id * 1000
                goal_tensor = add_eval_input_noise(
                    preprocess_image(goal_image, args.image_size, device),
                    noise_std=args.eval_input_noise_std,
                    seed=sample_noise_seed + 999,
                )
                frames = [
                    display_frame(observation["agentview_image"], args.render_size)
                ]
                comparison_frames = []
                solve_times = []
                model.rollout_prior_generator = make_generator(
                    device, args.seed + sample_id
                )
                step = 0
                start_time = time.time()
                while step < int(manifest["goal_offset"]):
                    current = add_eval_input_noise(
                        preprocess_image(
                            observation["agentview_image"], args.image_size, device
                        ),
                        noise_std=args.eval_input_noise_std,
                        seed=sample_noise_seed + step,
                    )
                    info = {
                        "pixels": current.unsqueeze(1),
                        "goal": goal_tensor.unsqueeze(1),
                    }
                    solve_start = time.time()
                    solution = solver.solve(info)
                    solve_times.append(time.time() - solve_start)
                    normalized_plan = solution["actions"][0].to(device)
                    normalized_plan = normalized_plan.clamp(block_low, block_high)
                    imagination = imagine_plan(model, current, normalized_plan)
                    execute = normalized_plan[: args.receding_horizon]
                    normalized = (
                        execute.reshape(args.receding_horizon * args.action_block, -1)
                        .cpu()
                        .numpy()
                    )
                    raw_actions = np.clip(
                        normalized * action_std + action_mean,
                        action_min,
                        action_max,
                    )
                    block_start = step
                    for action in raw_actions:
                        if step >= int(manifest["goal_offset"]):
                            break
                        observation, _, _, _ = env.step(action_for_environment(action))
                        step += 1
                        frames.append(
                            display_frame(
                                observation["agentview_image"], args.render_size
                            )
                        )
                    predicted = display_model_frame(imagination[0], args.render_size)
                    actual = display_frame(
                        observation["agentview_image"], args.render_size
                    )
                    comparison_frames.append(
                        np.concatenate(
                            [
                                annotate(
                                    predicted,
                                    f"imagination | step={block_start + args.action_block}",
                                ),
                                annotate(actual, f"environment | step={step}"),
                            ],
                            axis=1,
                        )
                    )

                final_raw = env.env._get_observations()
                metrics = state_metrics(final_raw, goal_observation, args)
                final_image = np.asarray(
                    observation["agentview_image"], dtype=np.float32
                )
                goal_render = np.asarray(goal_image, dtype=np.float32)
                metrics["pixel_mse"] = float(
                    np.mean(np.square(final_image - goal_render))
                )
                metrics["native_task_success"] = bool(env.check_success())

                stem = f"sample_{sample_id:03d}_ep{int(row['episode_index']):05d}_s{int(row['start_step']):03d}"
                env_video = args.output_dir / f"{stem}_env.mp4"
                compare_video = args.output_dir / f"{stem}_imagination_vs_env.mp4"
                with imageio.get_writer(
                    env_video, fps=20, codec="libx264", quality=8
                ) as writer:
                    for frame_index, frame in enumerate(frames):
                        writer.append_data(annotate(frame, f"step={frame_index}"))
                with imageio.get_writer(
                    compare_video, fps=4, codec="libx264", quality=8
                ) as writer:
                    for frame in comparison_frames:
                        writer.append_data(frame)

                result = {
                    **row,
                    **metrics,
                    "evaluation_start_pixel_mae": replay_start_mae,
                    "env_steps": step,
                    "evaluation_time_seconds": time.time() - start_time,
                    "mean_cem_solve_seconds": float(np.mean(solve_times)),
                    "environment_video": str(env_video),
                    "imagination_vs_environment_video": str(compare_video),
                }
                result_rows.append(result)
                (args.output_dir / "results.json").write_text(
                    json.dumps(result_rows, indent=2) + "\n", encoding="utf-8"
                )
                print(json.dumps(result), flush=True)
    finally:
        env.close()

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "manifest": str(args.manifest.resolve()),
        "evaluation": "fixed-state intermediate visual-goal closed-loop CEM",
        "num_eval": len(result_rows),
        "object_success_rate": float(
            np.mean([row["object_success"] for row in result_rows])
        ),
        "strict_state_success_rate": float(
            np.mean([row["strict_state_success"] for row in result_rows])
        ),
        "native_task_success_rate": float(
            np.mean([row["native_task_success"] for row in result_rows])
        ),
        "goal_offset_env_steps": manifest["goal_offset"],
        "plan_horizon": args.plan_horizon,
        "action_block": args.action_block,
        "receding_horizon": args.receding_horizon,
        "cem": [args.cem_num_samples, args.cem_n_steps, args.cem_topk],
        "rollout_mode": args.rollout_mode,
        "cost_mode": args.cost_mode,
        "eval_register_noise": args.eval_register_noise,
        "eval_input_noise_std": args.eval_input_noise_std,
        "eval_input_noise_seed": args.eval_input_noise_seed,
        "thresholds": {
            "mug_position_m": args.mug_position_tolerance,
            "mug_angle_deg": args.mug_angle_tolerance_deg,
            "eef_position_m": args.eef_position_tolerance,
            "eef_angle_deg": args.eef_angle_tolerance_deg,
            "gripper": args.gripper_tolerance,
        },
        "rows": result_rows,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
