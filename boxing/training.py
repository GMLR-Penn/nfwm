"""Episode-local Boxing data for the shared world-model trainer and losses."""
from functools import partial
from pathlib import Path

import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import stable_pretraining as spt
import torch
from omegaconf import OmegaConf

from world_models.loading import build
from world_models.training import losses, SaveEpoch
from world_models.lewm_module import SIGReg
from boxing.data import BoxingDataset, LocalityBatchSampler, make_boxing_validation_loaders, BoxingDataModule, BoxingModule


class Pixels:
    def __init__(self, model):
        self.model = model

    def __call__(self, item):
        if self.model != "smwm":
            pixels = item["pixels"].float() / 255.0
            if self.model == "lewm":
                mean = pixels.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
                std = pixels.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
                pixels = (pixels - mean) / std
            item["pixels"] = pixels
        return item


def forward(self, batch, stage, config):
    values = losses(self.model, batch, config, self.sigreg, stage)
    self.log_dict({f"{stage}/{k}": v.detach() for k, v in values.items()},
                  on_step=stage == "fit", on_epoch=True, sync_dist=True,
                  add_dataloader_idx=False)
    return values


def train(config, data_root, output, resume=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(config["seed"], workers=True)
    generator = torch.Generator().manual_seed(config["seed"])
    datasets = [BoxingDataset(Path(data_root) / config["data"][split],
                              frameskip=config["frameskip"],
                              num_steps=config["history_size"] + 1,
                              transform=Pixels(config["model"]))
                for split in ("train", "validation")]
    loader = dict(config["loader"])
    batch_size = loader.pop("batch_size")
    if loader["num_workers"] == 0:
        loader.pop("prefetch_factor", None)
        loader["persistent_workers"] = False
    training = torch.utils.data.DataLoader(datasets[0], batch_sampler=LocalityBatchSampler(
        datasets[0], batch_size, generator=generator), **loader)
    val_loader = dict(loader)
    val_loader["num_workers"] = min(loader["num_workers"], config["boxing_validation"]["num_workers"])
    natural, terminal, stats = make_boxing_validation_loaders(
        datasets[1], val_loader, batch_size, config["seed"],
        natural_size=config["boxing_validation"]["natural_size"],
        terminal_negative_ratio=config["boxing_validation"]["terminal_negative_ratio"])
    model = build(config)
    module = BoxingModule(model=model, sigreg=SIGReg(**config["loss"]["sigreg"]),
        forward=partial(forward, config=config), optim={"model_opt": dict(
            modules="model", optimizer=config["optimizer"],
            scheduler={"type": "LinearWarmupCosineAnnealingLR"}, interval="epoch")})
    OmegaConf.save(OmegaConf.create(config), output / "config.yaml")
    full = ModelCheckpoint(dirpath=output / "resume", filename="{epoch:03d}-{step}",
                           save_top_k=-1, every_n_epochs=1, save_on_train_epoch_end=True, save_last=True)
    trainer = pl.Trainer(**config["trainer"], max_epochs=config["schedule_epochs"],
        callbacks=[SaveEpoch(output, config, stats), full], num_sanity_val_steps=1,
        default_root_dir=output, logger=CSVLogger(str(output), name="metrics"))
    spt.Manager(trainer=trainer, module=module,
        data=BoxingDataModule(training, natural, terminal), seed=config["seed"],
        ckpt_path=Path(resume) if resume else None)()
