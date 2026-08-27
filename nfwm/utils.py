import numpy as np
import torch
import torch.nn.functional as F
import h5py
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback
from PIL import Image, ImageDraw


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


def get_raw_img_preprocessor(source: str, target: str, img_size: int = 96):
    to_image = dt.transforms.ToImage(source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer that uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(
        ZScoreNormalizer(mean, std), source=source, target=target
    )


class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1, epoch_offset: int = 0):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval
        self.epoch_offset = int(epoch_offset)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(
                    pl_module.model, trainer.current_epoch + 1 + self.epoch_offset
                )

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(
                    pl_module.model, trainer.current_epoch + 1 + self.epoch_offset
                )

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained

        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f"weights_epoch_{epoch}.pt",
        )


class NFWMRolloutVizCallback(Callback):
    """Save a fixed rollout grid that starts from one observed frame."""

    def __init__(
        self,
        *,
        dataset,
        train_dataset,
        output_dir,
        every_n_epochs=1,
        horizon=5,
        frameskip=5,
        history_size=3,
        img_size=96,
        display_size=224,
        display_flip_vertical=False,
        episode_index=None,
        start_step=None,
        seed=42,
        epoch_offset=0,
    ):
        self.dataset = str(dataset)
        self.train_dataset = str(train_dataset)
        self.output_dir = str(output_dir)
        self.every_n_epochs = int(every_n_epochs)
        self.horizon = int(horizon)
        self.frameskip = int(frameskip)
        self.history_size = int(history_size)
        self.img_size = int(img_size)
        self.display_size = int(display_size)
        self.display_flip_vertical = bool(display_flip_vertical)
        self.episode_index = episode_index
        self.start_step = start_step
        self.seed = int(seed)
        self.epoch_offset = int(epoch_offset)
        self._action_stats = None
        self._trajectory = None

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        epoch = int(trainer.current_epoch) + 1 + self.epoch_offset
        if self.every_n_epochs <= 0 or epoch % self.every_n_epochs != 0:
            return

        model = pl_module.model
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()

        try:
            traj = self._get_trajectory()
            action_stats = self._get_action_stats()
            action_blocks = self._normalize_actions(traj["raw_actions"], action_stats)
            gt_pixels = self._preprocess_pixels(traj["future_pixels"], device)

            labels = [f"+{(i + 1) * self.frameskip}" for i in range(self.horizon)]
            if action_stats.get("discrete", False):
                mean_latents = self._rollout_latents(
                    model,
                    traj["start_pixel"],
                    action_blocks,
                    device,
                    force_noise=False,
                    sample_prior=False,
                )
                sampled_latents = self._rollout_latents(
                    model,
                    traj["start_pixel"],
                    action_blocks,
                    device,
                    force_noise=True,
                    sample_prior=True,
                )
                with torch.no_grad():
                    mean_images = self._decode_full(model.encoder, mean_latents)
                    sampled_images = self._decode_full(
                        model.encoder, sampled_latents
                    )
                image = self._draw_grid(
                    labels,
                    ["GT rollout", "mean rollout", "sampled rollout"],
                    [gt_pixels.cpu(), mean_images.cpu(), sampled_images.cpu()],
                )
            else:
                sampled_latents = self._rollout_latents(
                    model,
                    traj["start_pixel"],
                    action_blocks,
                    device,
                    force_noise=True,
                    sample_prior=None,
                )
                with torch.no_grad():
                    sampled_images = self._decode_full(
                        model.encoder, sampled_latents
                    )
                image = self._draw_grid(
                    labels,
                    ["GT rollout", "noise init"],
                    [gt_pixels.cpu(), sampled_images.cpu()],
                )
            output_path = self._save_image(image, epoch)
            self._log_wandb(trainer, image, epoch, output_path)
        finally:
            model.train(was_training)

    def _get_action_stats(self):
        if self._action_stats is not None:
            return self._action_stats
        with h5py.File(self.train_dataset, "r") as h5:
            if "episodes" in h5:
                self._action_stats = {"discrete": True}
                return self._action_stats
            action = h5["action"][:].astype(np.float32)
        mask = np.isfinite(action).all(axis=1)
        action = action[mask]
        mean = action.mean(axis=0, keepdims=True)
        std = action.std(axis=0, ddof=1, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        self._action_stats = {
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
        }
        return self._action_stats

    def _get_trajectory(self):
        if self._trajectory is not None:
            return self._trajectory
        with h5py.File(self.dataset, "r") as h5:
            if "episodes" in h5:
                self._trajectory = self._get_episodic_trajectory(h5)
                return self._trajectory
            meta = self._choose_trajectory(h5)
            base = int(meta["absolute_start"])
            frame_indices = (
                base + np.arange(self.horizon + 1, dtype=np.int64) * self.frameskip
            )
            raw_actions = []
            for i in range(self.horizon):
                block = h5["action"][
                    base + i * self.frameskip : base + (i + 1) * self.frameskip
                ]
                raw_actions.append(block.astype(np.float32))
            self._trajectory = {
                "meta": meta,
                "frame_indices": frame_indices,
                "start_pixel": h5["pixels"][frame_indices[:1]],
                "future_pixels": h5["pixels"][frame_indices[1:]],
                "raw_actions": np.stack(raw_actions, axis=0),
            }
        return self._trajectory

    def _get_episodic_trajectory(self, h5):
        episodes = []
        for name in sorted(h5["episodes"].keys()):
            group = h5["episodes"][name]
            length = int(group["actions"].shape[0])
            if length >= self.horizon:
                episodes.append(
                    {
                        "name": name,
                        "episode_id": int(group.attrs.get("episode_id", len(episodes))),
                        "length": length,
                    }
                )
        if not episodes:
            raise ValueError("No validation episode is long enough for rollout viz")

        if self.episode_index is None:
            rng = np.random.default_rng(self.seed)
            episode = episodes[int(rng.integers(0, len(episodes)))]
        else:
            matches = [
                item
                for item in episodes
                if item["episode_id"] == int(self.episode_index)
            ]
            if not matches:
                raise ValueError(f"Episode {self.episode_index} is unavailable")
            episode = matches[0]

        max_start = episode["length"] - self.horizon
        if self.start_step is None:
            rng = np.random.default_rng(self.seed + episode["episode_id"])
            start_step = int(rng.integers(0, max_start + 1))
        else:
            start_step = int(self.start_step)
            if start_step < 0 or start_step > max_start:
                raise ValueError(
                    f"start_step={start_step} is invalid; valid range is [0, {max_start}]"
                )

        group = h5["episodes"][episode["name"]]
        stop = start_step + self.horizon
        return {
            "meta": {**episode, "start_step": start_step},
            "frame_indices": np.arange(start_step, stop + 1, dtype=np.int64),
            "start_pixel": group["observations"][start_step : start_step + 1],
            "future_pixels": group["observations"][start_step + 1 : stop + 1],
            "raw_actions": group["actions"][start_step:stop].astype(np.int64),
        }

    def _choose_trajectory(self, h5):
        episodes = self._episode_table(h5)
        required_span = self.horizon * self.frameskip
        valid = [ep for ep in episodes if ep["length"] > required_span]
        if not valid:
            raise ValueError("No validation episode is long enough for rollout viz")

        if self.episode_index is None:
            rng = np.random.default_rng(self.seed)
            ep = valid[int(rng.integers(0, len(valid)))]
        else:
            matches = [
                ep for ep in valid if ep["episode_id"] == int(self.episode_index)
            ]
            if not matches:
                raise ValueError(f"Episode {self.episode_index} is unavailable")
            ep = matches[0]

        max_start = ep["length"] - required_span - 1
        if self.start_step is None:
            rng = np.random.default_rng(self.seed + ep["episode_id"])
            start_step = int(rng.integers(0, max_start + 1))
        else:
            start_step = int(self.start_step)
            if start_step < 0 or start_step > max_start:
                raise ValueError(
                    f"start_step={start_step} is invalid; valid range is [0, {max_start}]"
                )
        return {
            "episode_id": ep["episode_id"],
            "episode_offset": ep["offset"],
            "episode_length": ep["length"],
            "start_step": start_step,
            "absolute_start": int(ep["offset"] + start_step),
        }

    @staticmethod
    def _episode_table(h5):
        if "ep_offset" in h5 and "ep_len" in h5:
            offsets = h5["ep_offset"][:]
            lengths = h5["ep_len"][:]
            episode_idx = h5["episode_idx"][:] if "episode_idx" in h5 else None
            return [
                {
                    "episode_id": (
                        int(episode_idx[int(offset)])
                        if episode_idx is not None
                        else int(index)
                    ),
                    "offset": int(offset),
                    "length": int(length),
                }
                for index, (offset, length) in enumerate(
                    zip(offsets, lengths, strict=True)
                )
            ]

        episode_idx = h5["episode_idx"][:]
        rows = []
        for episode_id in np.unique(episode_idx):
            inds = np.flatnonzero(episode_idx == episode_id)
            rows.append(
                {
                    "episode_id": int(episode_id),
                    "offset": int(inds[0]),
                    "length": int(len(inds)),
                }
            )
        return rows

    @staticmethod
    def _normalize_actions(raw_actions, stats):
        if stats.get("discrete", False):
            return raw_actions.astype(np.int64)
        normalized = (raw_actions - stats["mean"]) / stats["std"]
        return normalized.reshape(normalized.shape[0], -1).astype(np.float32)

    def _preprocess_pixels(self, pixels_chw, device):
        pixels_np = np.asarray(pixels_chw)
        if pixels_np.ndim != 4:
            raise ValueError(f"Expected a 4D pixel batch, got shape {pixels_np.shape}")
        if pixels_np.shape[1] not in (1, 3) and pixels_np.shape[-1] in (1, 3):
            pixels_np = np.transpose(pixels_np, (0, 3, 1, 2))
        if pixels_np.shape[1] not in (1, 3):
            raise ValueError(
                f"Could not identify the pixel channel dimension in {pixels_np.shape}"
            )
        pixels = torch.from_numpy(
            np.ascontiguousarray(pixels_np, dtype=np.float32)
        ).div_(255.0)
        pixels = F.interpolate(
            pixels,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        return pixels.to(device)

    def _rollout_latents(
        self,
        model,
        start_pixel,
        action_blocks,
        device,
        force_noise,
        sample_prior=None,
    ):
        pixels = self._preprocess_pixels(start_pixel, device)
        actions = torch.from_numpy(np.asarray(action_blocks)).to(device)
        info = {"pixels": pixels.unsqueeze(0).unsqueeze(0)}
        action_sequence = actions.unsqueeze(0).unsqueeze(0)
        previous_sample_prior = bool(model.rollout_sample_prior)
        if sample_prior is not None:
            model.rollout_sample_prior = bool(sample_prior)
        try:
            with torch.no_grad():
                out = model.rollout(
                    info,
                    action_sequence,
                    history_size=self.history_size,
                    force_noise=force_noise,
                )
        finally:
            if sample_prior is not None:
                model.rollout_sample_prior = previous_sample_prior
        return out["predicted_emb"][0, 0, 1 : 1 + self.horizon].detach()

    @staticmethod
    def _decode_full(encoder, emb):
        return encoder.reverse(emb).clamp(0.0, 1.0)

    def _draw_grid(self, labels, row_names, rows):
        cell = self.display_size
        left = 128
        top = 36
        width = left + cell * len(labels)
        height = top + cell * len(row_names)
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)

        for col, label in enumerate(labels):
            x = left + col * cell
            draw.text((x + cell // 2 - 14, 10), label, fill=(35, 35, 35))

        for row_idx, (row_name, images) in enumerate(zip(row_names, rows, strict=True)):
            y = top + row_idx * cell
            draw.text((8, y + 10), row_name, fill=(35, 35, 35))
            for col in range(self.horizon):
                x = left + col * cell
                image = self._to_pil(images[col], cell)
                canvas.paste(image, (x, y))
                draw.rectangle(
                    (x, y, x + cell - 1, y + cell - 1), outline=(220, 220, 220)
                )
        return canvas

    def _to_pil(self, image, size):
        if torch.is_tensor(image):
            arr = image.detach().float().clamp(0.0, 1.0).numpy()
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
            arr = (arr * 255.0).round().astype(np.uint8)
        else:
            arr = np.asarray(image)
        if self.display_flip_vertical:
            arr = np.flip(arr, axis=0).copy()
        pil = Image.fromarray(arr)
        return pil.resize((size, size), Image.Resampling.NEAREST)

    def _save_image(self, image, epoch):
        from pathlib import Path

        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"epoch_{epoch:04d}.png"
        image.save(output_path)
        image.save(output_dir / "latest.png")
        return output_path

    @staticmethod
    def _log_wandb(trainer, image, epoch, output_path):
        logger = trainer.logger
        if logger is None or not hasattr(logger, "experiment"):
            return
        try:
            import wandb

            logger.experiment.log(
                {
                    "rollout_viz/one_frame_sample_z": wandb.Image(
                        image,
                        caption=f"epoch {epoch}: {output_path}",
                    ),
                    "rollout_viz/epoch": epoch,
                },
                step=trainer.global_step,
            )
        except Exception as exc:
            print(f"Rollout viz wandb logging skipped: {exc}", flush=True)
