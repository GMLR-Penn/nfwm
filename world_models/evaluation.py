"""CEM planning on the released, fixed evaluation manifests."""

from pathlib import Path
import json
import time

import gymnasium as gym
import hdf5plugin
import numpy as np
import torch
import stable_worldmodel as swm
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as T

from .image_noise import DeterministicGaussianNoise


def processors(statistics):
    result = {}
    for key, stats in statistics.items():
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(stats["std"], dtype=np.float64)
        scaler.var_ = scaler.scale_**2
        scaler.n_features_in_ = len(scaler.mean_)
        result[key] = scaler
        if key != "action":
            result["goal_" + key] = scaler
    return result


def image_transform(model, size, noise=0.0, seed=0):
    steps = [T.ToImage()]
    if model != "smwm":
        steps.append(T.ToDtype(torch.float32, scale=True))
        if model == "lewm":
            steps.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    steps.append(T.Resize(size))
    if noise:
        steps.append(DeterministicGaussianNoise(noise, seed))
    return T.Compose(steps)


@torch.inference_mode()
def evaluate(model, bundle, data_root, planning, tasks, device, output):
    cfg = bundle["config"]
    task = cfg["task"]
    tele = task == "teleport"
    protocol = dict(planning)
    tele_cfg = protocol.pop("teleport")
    if tele:
        protocol.update(tele_cfg)
    seed = protocol["seed"]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.eval().requires_grad_(False)
    if cfg["model"] == "nfwm":
        model.rollout_prior_generator = torch.Generator(device=device).manual_seed(seed)
    spec = tasks[task]
    if tele and spec["world"]["env_name"] not in gym.registry:
        gym.register(
            spec["world"]["env_name"],
            entry_point="world_models.envs.compact_environment:CompactTeleportTwoRoomEnv",
        )
    data_path = Path(data_root) / cfg["data"].get(
        "evaluation", cfg["data"]["validation"]
    )
    manifest = json.loads((Path(data_root) / cfg["data"]["manifest"]).read_text())
    rows = np.asarray(manifest["eval_rows"][: protocol["num_eval"]], dtype=np.int64)
    dataset = swm.data.HDF5Dataset(
        str(data_path.with_suffix("")), keys_to_cache=spec["process_keys"]
    )
    import h5py

    with h5py.File(data_path, "r") as h:
        offsets = h["ep_offset"][:]
        episodes = np.searchsorted(offsets, rows, side="right") - 1
        starts = rows - offsets[episodes]
        assert np.all(starts + protocol["goal_offset"] < h["ep_len"][:][episodes])
    wrapped = dataset
    if tele:
        from .envs.canonical_goal import CanonicalTeleportGoalDataset

        wrapped = CanonicalTeleportGoalDataset(dataset, "compact_v5")
    noise = cfg["architecture"]["noise_std"] if cfg["model"] == "nfwm" else 0.0
    transforms = {
        "pixels": image_transform(
            cfg["model"],
            cfg["image_size"],
            noise,
            protocol.get("input_noise_seed", seed + 17),
        ),
        "goal": image_transform(cfg["model"], cfg["image_size"]),
    }
    solver = swm.solver.CEMSolver(
        model=model,
        batch_size=protocol["batch_size"],
        num_samples=protocol["num_samples"],
        var_scale=protocol["var_scale"],
        n_steps=protocol["n_steps"],
        topk=protocol["topk"],
        device=device,
        seed=seed,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(
            horizon=protocol["horizon"],
            receding_horizon=protocol["receding_horizon"],
            action_block=protocol["action_block"],
        ),
        process=processors(bundle["statistics"]),
        transform=transforms,
    )
    world = swm.World(
        **spec["world"],
        num_envs=len(rows),
        max_episode_steps=2 * protocol["eval_budget"],
        image_shape=(224, 224)
    )
    world.set_policy(policy)
    started = time.monotonic()
    try:
        metrics = world.evaluate(
            dataset=wrapped,
            start_steps=starts.tolist(),
            episodes_idx=episodes.tolist(),
            goal_offset=protocol["goal_offset"],
            eval_budget=protocol["eval_budget"],
            callables=spec["callables"],
            video=None,
        )
    finally:
        world.close()
        if wrapped is not dataset:
            wrapped.close()
        if hasattr(dataset, "close"):
            dataset.close()

    def serializable(v):
        if isinstance(v, dict):
            return {k: serializable(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [serializable(x) for x in v]
        if torch.is_tensor(v):
            return v.detach().cpu().tolist()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        return v

    result = dict(
        task=task,
        model=cfg["model"],
        epoch=bundle["provenance"]["epoch"],
        seed=seed,
        eval_rows=rows.tolist(),
        metrics=serializable(metrics),
        seconds=time.monotonic() - started,
        protocol=protocol,
        checkpoint_provenance=bundle["provenance"],
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
