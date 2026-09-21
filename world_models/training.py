"""Shared training entry point with task-specific, frozen YAML settings."""

from functools import partial
from pathlib import Path
import json

import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, Callback
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from .data import (
    numpy_batch_to_torch,
    numpy_worker_collate,
    get_img_preprocessor,
    get_raw_img_preprocessor,
    get_column_normalizer,
)
from .device_images import Uint8ImageTransform, DeviceImagePreprocessor
from .lewm_module import SIGReg
from .loading import build
from .strided_reads import strided_hdf5_reads


class ImageResize:
    def __init__(self, size):
        from torchvision.transforms.v2 import Resize

        self.resize = Resize(size)

    def __call__(self, item):
        item["pixels"] = self.resize(item["pixels"])
        return item


def losses(model, batch, config, sigreg, stage="fit"):
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    if config["model"] == "nfwm":
        force = (
            True
            if stage.startswith("val") and config["loss"]["validation_noise"]
            else None
        )
        encoded = model.encode(batch, force_noise=force)
    else:
        encoded = model.encode(batch)
    z, a = encoded["emb"], encoded["act_emb"]
    h = config["history_size"]
    context, context_action = z[:, :h], a[:, :h]
    target = z[:, 1 : h + 1]
    prediction = model.predict(context, context_action)
    if config["model"] == "nfwm":
        dim = target.size(-2) * target.size(-1)
        nll = model.prior_nll(prediction, target).mean() / dim
        logdet = -encoded["logdet"][:, 1 : h + 1].mean() / dim
        inverse = model.inverse_dynamics(context, target).float()
        if config["loss"].get("inverse_type") == "cross_entropy":
            inv = torch.nn.functional.cross_entropy(inverse.flatten(0, 1), batch["action"][:, :h].long().flatten())
        else:
            inv = torch.nn.functional.mse_loss(inverse, context_action.detach().float())
        return dict(
            loss=nll + logdet + config["loss"]["inverse_weight"] * inv,
            prior_nll_loss=nll,
            logdet_loss=logdet,
            inverse_dynamics_loss=inv,
        )
    pred = (prediction - target).square().mean()
    values = dict(loss=pred, pred_loss=pred)
    if config["model"] == "smwm" and config["loss"]["inverse_weight"]:
        inverse = model.predict_action(z[:, :-1], z[:, 1:])
        if config["loss"].get("inverse_type") == "cross_entropy":
            inv = torch.nn.functional.cross_entropy(inverse.flatten(0, 1), batch["action"][:, :-1].long().flatten())
        else:
            inv = (inverse - batch["action"][:, :-1]).square().mean()
        values["inv_loss"] = inv
        values["loss"] = values["loss"] + config["loss"]["inverse_weight"] * inv
    if config["loss"]["sigreg_weight"]:
        regularization = sigreg(z.transpose(0, 1))
        values["sigreg_loss"] = regularization
        values["loss"] = (
            values["loss"] + config["loss"]["sigreg_weight"] * regularization
        )
    return values


def forward(self, batch, stage, config):
    values = losses(self.model, batch, config, self.sigreg, stage)
    self.log_dict(
        {f"{stage}/{k}": v.detach() for k, v in values.items()},
        on_step=stage == "fit",
        on_epoch=True,
        sync_dist=True,
    )
    return values


class TrainingModule(spt.Module):
    def on_before_batch_transfer(self, batch, dataloader_idx):
        batch = numpy_batch_to_torch(batch)
        if self.device.type == "cuda" and self.pin_input:
            from lightning_utilities.core.apply_func import apply_to_collection

            batch = apply_to_collection(
                batch,
                torch.Tensor,
                lambda t: (
                    t.pin_memory()
                    if t.device.type == "cpu" and not t.is_pinned()
                    else t
                ),
            )
        return batch

    def on_after_batch_transfer(self, batch, dataloader_idx):
        batch = super().on_after_batch_transfer(batch, dataloader_idx)
        if self.image_preprocessor is not None:
            batch["pixels"] = self.image_preprocessor(batch["pixels"])
        return batch


class SaveEpoch(Callback):
    def __init__(self, output, config, statistics):
        self.output, self.config, self.statistics = output, config, statistics

    def on_train_epoch_end(self, trainer, module):
        epoch = trainer.current_epoch + 1
        if trainer.is_global_zero:
            torch.save(
                dict(
                    format_version=1,
                    state_dict=module.model.state_dict(),
                    config=self.config,
                    statistics=self.statistics,
                    provenance=dict(epoch=epoch, training_seed=self.config["seed"]),
                ),
                self.output / f"epoch_{epoch:03d}.pt",
            )
        if epoch >= self.config["epochs"]:
            trainer.should_stop = True


def train(config, data_root, output, resume=None):
    if config["task"] == "boxing":
        from boxing.training import train as train_boxing
        return train_boxing(config, data_root, output, resume)
    import hdf5plugin  # Register compression used in the released Teleport data.
    from sklearn.preprocessing import StandardScaler

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = config
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_num_threads(1)
    dataset_cfg = dict(
        num_steps=cfg["history_size"] + 1,
        frameskip=cfg["frameskip"],
        keys_to_load=cfg["data"].get("keys_to_load", ["pixels", "action"]),
        keys_to_cache=cfg["data"].get("keys_to_cache", ["action"]),
    )
    path = Path(data_root) / cfg["data"]["train"]
    dataset = swm.data.HDF5Dataset(str(path.with_suffix("")), **dataset_cfg)
    device_images = cfg["model"] == "lewm" and cfg["device_image_preprocessing"]
    if device_images:
        image_transform = Uint8ImageTransform()
    elif cfg["model"] == "nfwm":
        image_transform = get_raw_img_preprocessor(
            "pixels", "pixels", cfg["image_size"]
        )
    elif cfg["model"] == "lewm":
        image_transform = get_img_preprocessor("pixels", "pixels", cfg["image_size"])
    else:
        # SMWM resizes uint8 pixels, then normalizes inside the encoder.
        image_transform = ImageResize(cfg["image_size"])
    transforms = [image_transform]
    statistics = {}
    for key in dataset_cfg["keys_to_load"]:
        if key == "pixels":
            continue
        transforms.append(get_column_normalizer(dataset, key, key))
        a = np.asarray(dataset.get_col_data(key))
        a = a[~np.isnan(a).any(axis=1)]
        scaler = StandardScaler().fit(a)
        statistics[key] = dict(
            mean=scaler.mean_.tolist(),
            std=scaler.scale_.tolist(),
            min=a.min(0).tolist(),
            max=a.max(0).tolist(),
        )
    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform
    rng = torch.Generator().manual_seed(cfg["seed"])
    if cfg["data"]["validation"]:
        validation = Path(data_root) / cfg["data"]["validation"]
        val_set = swm.data.HDF5Dataset(
            str(validation.with_suffix("")), transform=transform, **dataset_cfg
        )
        train_set = dataset
    elif cfg["data"]["train_fraction"] is not None:
        fraction = cfg["data"]["train_fraction"]
        train_set, val_set = spt.data.random_split(
            dataset, [fraction, 1 - fraction], generator=rng
        )
    else:
        train_set, val_set = dataset, None
    loader = dict(cfg["loader"])
    training = torch.utils.data.DataLoader(
        train_set,
        shuffle=True,
        drop_last=True,
        generator=rng,
        collate_fn=numpy_worker_collate,
        **loader,
    )
    validation = (
        torch.utils.data.DataLoader(
            val_set,
            shuffle=False,
            drop_last=False,
            collate_fn=numpy_worker_collate,
            **loader,
        )
        if val_set is not None
        else None
    )
    model = build(cfg)
    module = TrainingModule(
        model=model,
        sigreg=SIGReg(**cfg["loss"].get("sigreg", {})),
        forward=partial(forward, config=cfg),
        optim={
            "model_opt": dict(
                modules="model",
                optimizer=cfg["optimizer"],
                scheduler={"type": "LinearWarmupCosineAnnealingLR"},
                interval="epoch",
            )
        },
    )
    module.pin_input = bool(loader["pin_memory"])
    module.image_preprocessor = (
        DeviceImagePreprocessor(cfg["image_size"]) if device_images else None
    )
    OmegaConf.save(OmegaConf.create(cfg), output / "config.yaml")
    full = ModelCheckpoint(
        dirpath=output / "resume",
        filename="{epoch:03d}-{step}",
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        save_last=True,
    )
    trainer = pl.Trainer(
        **cfg["trainer"],
        max_epochs=cfg["schedule_epochs"],
        callbacks=[SaveEpoch(output, cfg, statistics), full],
        num_sanity_val_steps=1,
        default_root_dir=output,
        logger=CSVLogger(str(output), name="metrics"),
    )
    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=spt.data.DataModule(train=training, val=validation),
        seed=cfg["seed"],
        ckpt_path=Path(resume) if resume else None,
    )
    with strided_hdf5_reads(swm.data.HDF5Dataset):
        manager()
