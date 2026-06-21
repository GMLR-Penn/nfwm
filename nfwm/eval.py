import os

os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path

import hydra
import imageio.v2 as imageio
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn import preprocessing
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


class RecordingWorldModelPolicy(swm.policy.WorldModelPolicy):
    """World-model policy that records inputs needed for imagination videos."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_pixels = None
        self.executed_actions = []

    def get_action(self, info_dict: dict, **kwargs):
        if self.initial_pixels is None and "pixels" in info_dict:
            self.initial_pixels = np.asarray(info_dict["pixels"]).copy()
        action = super().get_action(info_dict, **kwargs)
        self.executed_actions.append(np.asarray(action).copy())
        return action


def img_transform(cfg):
    image_preprocess = cfg.get(
        "image_preprocess", cfg.eval.get("image_preprocess", "imagenet")
    )
    steps = [
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
    ]
    if image_preprocess == "imagenet":
        steps.append(transforms.Normalize(**spt.data.dataset_stats.ImageNet))
    elif image_preprocess != "raw":
        raise ValueError(f"Unknown image_preprocess={image_preprocess}")
    steps.append(transforms.Resize(size=cfg.eval.img_size))
    transform = transforms.Compose(steps)
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


def _initial_pixels_to_tensor(raw_pixels, pixel_transform, device):
    pixels = np.asarray(raw_pixels)
    if pixels.ndim == 5:
        pixels = pixels[:, -1]
    if pixels.ndim != 4:
        raise ValueError(f"Expected initial pixels as (B,H,W,C), got {pixels.shape}")

    if pixels.shape[-1] in (1, 3):
        pixels = np.transpose(pixels, (0, 3, 1, 2))
    elif pixels.shape[1] not in (1, 3):
        raise ValueError(f"Could not infer channel dimension from {pixels.shape}")

    frames = [pixel_transform(tv_tensors.Image(x)) for x in pixels]
    return torch.stack(frames).to(device)


def _normalize_action_blocks(raw_actions, process, action_block):
    actions = np.asarray(raw_actions, dtype=np.float32)
    if actions.ndim != 3:
        raise ValueError(f"Expected actions as (B,T,A), got {actions.shape}")

    usable_steps = (actions.shape[1] // action_block) * action_block
    if usable_steps == 0:
        raise ValueError(
            f"Need at least {action_block} executed actions, got {actions.shape[1]}"
        )
    actions = np.nan_to_num(actions[:, :usable_steps], nan=0.0)

    batch, steps, action_dim = actions.shape
    if "action" in process:
        flat = actions.reshape(-1, action_dim)
        actions = process["action"].transform(flat).reshape(batch, steps, action_dim)

    return actions.reshape(batch, usable_steps // action_block, action_block * action_dim)


def _tensor_to_uint8_video(frames, display_size):
    if frames.ndim != 4:
        raise ValueError(f"Expected frames as (T,C,H,W), got {frames.shape}")
    frames = frames.detach().float().clamp(0.0, 1.0)
    if display_size and frames.shape[-1] != display_size:
        frames = torch.nn.functional.interpolate(
            frames,
            size=(display_size, display_size),
            mode="bilinear",
            align_corners=False,
        )
    frames = frames.permute(0, 2, 3, 1).mul(255.0).round()
    frames = frames.nan_to_num(nan=0.0, posinf=255.0, neginf=0.0)
    return frames.byte().cpu().numpy()


@torch.no_grad()
def save_imagination_videos(policy, model, process, transform, output_dir, cfg):
    if not cfg.eval.get("save_imagination", True):
        return
    if policy.initial_pixels is None:
        raise RuntimeError("No initial pixels were recorded during evaluation.")
    if not policy.executed_actions:
        raise RuntimeError("No executed actions were recorded during evaluation.")
    if not hasattr(model, "encoder") or not hasattr(model.encoder, "reverse"):
        raise TypeError("Model does not expose an invertible encoder.reverse decoder.")

    device = next(model.parameters()).device
    raw_actions = np.stack(policy.executed_actions, axis=1)
    action_blocks = _normalize_action_blocks(
        raw_actions, process, cfg.plan_config.action_block
    )
    num_blocks = action_blocks.shape[1]

    pixels = _initial_pixels_to_tensor(policy.initial_pixels, transform["pixels"], device)
    info = {"pixels": pixels.unsqueeze(1).unsqueeze(1)}
    action_sequence = torch.from_numpy(action_blocks.astype(np.float32)).to(device)
    action_sequence = action_sequence.unsqueeze(1)

    model.eval()
    out = model.rollout(
        info,
        action_sequence,
        history_size=1,
        force_noise=bool(cfg.eval.get("imagination_force_noise", False)),
    )
    pred = out["predicted_emb"][:, 0, 1 : 1 + num_blocks]
    batch, steps, num_patches, patch_dim = pred.shape

    flat = pred.reshape(batch * steps, num_patches, patch_dim)
    chunk_size = int(cfg.eval.get("imagination_decode_batch_size", 64))
    decoded_chunks = []
    for chunk in flat.split(chunk_size, dim=0):
        decoded_chunks.append(model.encoder.reverse(chunk).clamp(0.0, 1.0).cpu())
    decoded = torch.cat(decoded_chunks, dim=0).reshape(
        batch, steps, *decoded_chunks[0].shape[1:]
    )

    videos = torch.cat([pixels.detach().cpu().unsqueeze(1), decoded], dim=1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = int(cfg.eval.get("imagination_fps", 5))
    display_size = int(cfg.eval.get("imagination_display_size", 224))
    for env_idx, frames in enumerate(videos):
        frames_np = _tensor_to_uint8_video(frames, display_size)
        imageio.mimsave(output_dir / f"env_{env_idx}.mp4", frames_np, fps=fps)

    with (output_dir / "summary.txt").open("w") as f:
        f.write(f"num_envs: {batch}\n")
        f.write(f"num_future_blocks: {steps}\n")
        f.write(f"action_block: {cfg.plan_config.action_block}\n")
        f.write(f"source_policy: {cfg.policy}\n")
        f.write(f"force_noise: {bool(cfg.eval.get('imagination_force_noise', False))}\n")


@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht_nfwm")
def run(cfg: DictConfig):
    """Run NFWM CEM evaluation on PushT."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    policy = cfg.policy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = swm.wm.utils.load_pretrained(policy, cache_dir=cfg.cache_dir)
    model = model.to(device)
    model = model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    config = swm.PlanConfig(**cfg.plan_config)
    with open_dict(cfg):
        cfg.solver.device = device
    solver = hydra.utils.instantiate(cfg.solver, model=model)
    policy = RecordingWorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform
    )

    run_path = Path(
        swm.data.utils.get_cache_dir(cfg.cache_dir, sub_folder="checkpoints"), cfg.policy
    ).parent
    eval_name = Path(cfg.output.filename).stem
    results_path = run_path / "evaluations" / eval_name
    environment_dir = results_path / "environment"

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row episode id to its maximum valid start index.
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)
    environment_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=environment_dir,
    )
    end_time = time.time()

    imagination_dir = results_path / "imagination"
    save_imagination_videos(policy, model, process, transform, imagination_dir, cfg)
    
    print(metrics)
    print(f"standard_videos: {environment_dir}")
    print(f"imagination_videos: {imagination_dir}")

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")
        f.write(f"standard_videos: {environment_dir}\n")
        f.write(f"imagination_videos: {imagination_dir}\n")


if __name__ == "__main__":
    run()
