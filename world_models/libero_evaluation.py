"""Action selection from the released, fixed pi0.5 candidate pool."""

from pathlib import Path
import json
import time

import h5py
import numpy as np
import torch

from .libero_images import preprocess_image, add_eval_input_noise


def pad_actions(actions, block):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
        raise ValueError("Expected a nonempty sequence of 7D actions")
    count = (-len(actions)) % block
    hold = np.zeros((count, 7), dtype=np.float32)
    hold[:, -1] = actions[-1, -1]
    return np.concatenate([actions, hold])


def terminal_goal(data, group):
    required = (
        "episode_goal_pixels", "terminal_goal_complete", "episode_seed",
        "ep_offset", "ep_len",
    )
    if any(key not in data for key in required):
        raise ValueError("LIBERO test data must include per-episode terminal goals")
    if not bool(data.attrs.get("terminal_goals_complete", False)):
        raise ValueError("LIBERO terminal goals are incomplete")
    index = int(group.attrs["episode_index"])
    count = len(data["episode_seed"])
    goals = data["episode_goal_pixels"]
    if goals.shape != (count, *data["pixels"].shape[1:]) or goals.dtype != np.uint8:
        raise ValueError("Invalid LIBERO terminal goal image layout")
    if not 0 <= index < count:
        raise ValueError("Candidate episode index is outside the test dataset")
    for key, attr in (
        ("episode_seed", "episode_seed"),
        ("ep_offset", "episode_offset"),
        ("ep_len", "episode_length"),
    ):
        if int(data[key][index]) != int(group.attrs[attr]):
            raise ValueError(f"Candidate episode does not match test data: {attr}")
    if not bool(data["terminal_goal_complete"][index]):
        raise ValueError(f"Incomplete terminal goal for episode {index}")
    return np.asarray(goals[index])


@torch.inference_mode()
def evaluate(model, bundle, data_root, protocol, device, output):
    cfg = bundle["config"]
    if cfg["task"] != "libero":
        raise ValueError("LIBERO evaluation requires a LIBERO checkpoint")
    if not 1 <= protocol["num_eval"] <= 50:
        raise ValueError(
            "The released pool contains 50 cases; num_eval must be in [1, 50]"
        )
    root = Path(data_root) / protocol["pool"]
    from .download import verify_file

    for name, digest in protocol["sha256"].items():
        verify_file(root / name, digest)
    mean = np.asarray(bundle["statistics"]["action"]["mean"], dtype=np.float32)
    std = np.maximum(
        np.asarray(bundle["statistics"]["action"]["std"], dtype=np.float32), 1e-6
    )
    block = protocol["action_block"]
    model.eval().requires_grad_(False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    from libero.libero.envs import OffScreenRenderEnv
    from .envs.libero_uniform import reset_uniform_episode

    env = OffScreenRenderEnv(
        bddl_file_name=str(root / "put_the_white_mug_on_the_plate_two_objects.bddl"),
        camera_names=["agentview"],
        camera_heights=protocol["camera_size"],
        camera_widths=protocol["camera_size"],
        control_freq=protocol["control_freq"],
        horizon=protocol["env_horizon"],
    )

    started = time.monotonic()
    results = []
    try:
        with h5py.File(root / "test_success50.h5", "r") as data, h5py.File(
            root / "pi05_noisy_candidates.h5", "r"
        ) as pool, h5py.File(root / "candidate_outcomes_tailpad5.h5", "r") as outcomes:
            if int(outcomes.attrs["action_block"]) != block:
                raise ValueError("Outcome cache uses a different action-block protocol")
            groups = sorted(pool.keys())[: protocol["num_eval"]]
            for sample_id, name in enumerate(groups):
                group, truth = pool[name], outcomes[name]
                episode_seed = int(group.attrs["episode_seed"])
                if (
                    int(truth.attrs["episode_seed"]) != episode_seed
                    or not truth.attrs["complete"]
                ):
                    raise ValueError(f"Incomplete or mismatched outcomes: {name}")
                goal_pixels = terminal_goal(data, group)
                start = np.asarray(data["pixels"][int(group.attrs["episode_offset"])])
                observation = reset_uniform_episode(
                    env,
                    episode_seed=episode_seed,
                    perturbation_d=protocol["perturbation_d"],
                    settle_steps=protocol["settle_steps"],
                )
                actual = np.asarray(observation["agentview_image"])
                mae = float(np.abs(actual.astype(float) - start.astype(float)).mean())
                if mae > 2.0:
                    raise RuntimeError(
                        f"{name}: environment reset mismatch (MAE={mae:.3f})"
                    )
                start = actual
                current = preprocess_image(start, cfg["image_size"], device)
                goal = preprocess_image(
                    goal_pixels,
                    cfg["image_size"],
                    device,
                )
                if cfg["model"] == "nfwm":
                    current = add_eval_input_noise(
                        current,
                        noise_std=cfg["architecture"]["noise_std"],
                        seed=protocol["input_noise_seed"] + 1000 * sample_id,
                    )
                elif cfg["model"] == "lewm":
                    rgb_mean = current.new_tensor([0.485, 0.456, 0.406]).view(
                        1, 3, 1, 1
                    )
                    rgb_std = current.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    current, goal = (current - rgb_mean) / rgb_std, (
                        goal - rgb_mean
                    ) / rgb_std
                lengths = np.asarray(group["lengths"])
                if len(lengths) != protocol["num_candidates"]:
                    raise ValueError(f"{name}: unexpected candidate count")
                all_actions = np.asarray(group["actions"], dtype=np.float32)
                labels = np.asarray(truth["native_success"], dtype=bool)
                if labels.shape != lengths.shape:
                    raise ValueError(f"{name}: outcome shape mismatch")
                costs = []
                plans = []
                for candidate, length in enumerate(lengths):
                    actions = pad_actions(all_actions[candidate, : int(length)], block)
                    plans.append(actions)
                    normalized = (
                        ((actions - mean) / std)
                        .reshape(-1, block * 7)
                        .astype(np.float32)
                    )
                    tensor = torch.from_numpy(normalized).to(device)[None, None]
                    seed = protocol["seed"] + sample_id * 1009
                    torch.manual_seed(seed)
                    model.rollout_prior_generator = torch.Generator(
                        device=device
                    ).manual_seed(seed + 1)
                    info = dict(
                        pixels=current[:, None, None],
                        goal=goal[:, None, None],
                        action=tensor,
                    )
                    costs.append(float(model.get_cost(info, tensor)[0, 0]))
                if not np.isfinite(costs).all():
                    raise FloatingPointError(f"{name}: nonfinite candidate cost")
                selected = int(np.argmin(costs))
                reset_uniform_episode(
                    env,
                    episode_seed=episode_seed,
                    perturbation_d=protocol["perturbation_d"],
                    settle_steps=protocol["settle_steps"],
                )
                success = False
                for action in plans[selected]:
                    env.step(action)
                    success = bool(env.check_success()) or success
                results.append(
                    dict(
                        case=name,
                        episode_seed=episode_seed,
                        selected=selected,
                        success=success,
                        cached_success=bool(labels[selected]),
                        costs=costs,
                        candidate_success_rate=float(labels.mean()),
                        oracle_success=bool(labels.any()),
                    )
                )
                partial = dict(
                    model=cfg["model"],
                    epoch=bundle["provenance"]["epoch"],
                    success_rate=float(np.mean([r["success"] for r in results])),
                    completed=len(results),
                    seconds=time.monotonic() - started,
                    protocol=protocol,
                    results=results,
                    checkpoint_provenance=bundle["provenance"],
                )
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(json.dumps(partial, indent=2) + "\n")
                print(f"{name}: selected={selected}, success={success}", flush=True)
    finally:
        env.close()
    print(f'Success rate: {partial["success_rate"]:.1%}', flush=True)
    return partial
