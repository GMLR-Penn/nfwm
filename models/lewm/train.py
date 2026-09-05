import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from boxing_data import (
    BoxingDataModule,
    BoxingDataset,
    BoxingModule,
    LocalityBatchSampler,
    make_boxing_validation_loaders,
)
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor, SaveCkptCallback


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, : ctx_len]

    tgt_emb = emb[:, n_preds:] # label
    pred_emb, auxiliary = self.model.predict(ctx_emb, ctx_act, return_aux=True) # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    auxiliary_cfg = cfg.loss.auxiliary
    predictor_reward_weight = float(
        auxiliary_cfg.get("predictor_reward_weight", auxiliary_cfg.reward_weight)
    )
    predictor_termination_weight = float(
        auxiliary_cfg.get(
            "predictor_termination_weight", auxiliary_cfg.termination_weight
        )
    )
    encoder_reward_weight = float(auxiliary_cfg.get("encoder_reward_weight", 0.0))
    encoder_termination_weight = float(
        auxiliary_cfg.get("encoder_termination_weight", 0.0)
    )
    encoder_auxiliary = None
    if encoder_reward_weight > 0 or encoder_termination_weight > 0:
        # Current-state-only by definition: z[t] -> label[t]. Do not expose
        # a[t] or predictor-produced z[t+1] to the encoder probe.
        encoder_auxiliary = self.model.predict_encoder_auxiliary(ctx_emb)
    output["predictor_reward_loss"] = emb.new_zeros(())
    output["predictor_termination_loss"] = emb.new_zeros(())
    output["encoder_reward_loss"] = emb.new_zeros(())
    output["encoder_termination_loss"] = emb.new_zeros(())
    if "reward" in batch and predictor_reward_weight > 0:
        reward_target = batch["reward"][:, :ctx_len].float()
        output["predictor_reward_loss"] = F.smooth_l1_loss(
            auxiliary["reward"].float(), reward_target
        )
    if "reward" in batch and encoder_reward_weight > 0:
        reward_target = batch["reward"][:, :ctx_len].float()
        output["encoder_reward_loss"] = F.smooth_l1_loss(
            encoder_auxiliary["reward"].float(), reward_target
        )
    if "termination" in batch and predictor_termination_weight > 0:
        termination_target = batch["termination"][:, :ctx_len].float()
        output["predictor_termination_loss"] = F.binary_cross_entropy_with_logits(
            auxiliary["termination_logit"].float(),
            termination_target,
            pos_weight=termination_target.new_tensor(
                float(auxiliary_cfg.get("termination_pos_weight", 1.0))
            ),
        )
        if stage == "validate_terminal":
            output["predictor_termination_validation_logits"] = auxiliary[
                "termination_logit"
            ].detach()
            output["predictor_termination_validation_targets"] = (
                termination_target.detach()
            )
    if "termination" in batch and encoder_termination_weight > 0:
        termination_target = batch["termination"][:, :ctx_len].float()
        output["encoder_termination_loss"] = F.binary_cross_entropy_with_logits(
            encoder_auxiliary["termination_logit"].float(),
            termination_target,
            pos_weight=termination_target.new_tensor(
                float(auxiliary_cfg.get("termination_pos_weight", 1.0))
            ),
        )
        if stage == "validate_terminal":
            output["encoder_termination_validation_logits"] = encoder_auxiliary[
                "termination_logit"
            ].detach()
            output["encoder_termination_validation_targets"] = (
                termination_target.detach()
            )
    output["loss"] = (
        output["pred_loss"]
        + lambd * output["sigreg_loss"]
        + predictor_reward_weight * output["predictor_reward_loss"]
        + predictor_termination_weight * output["predictor_termination_loss"]
        + encoder_reward_weight * output["encoder_reward_loss"]
        + encoder_termination_weight * output["encoder_termination_loss"]
    )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(
        losses_dict,
        on_step=stage == "fit",
        on_epoch=stage != "fit",
        sync_dist=True,
        add_dataloader_idx=False,
    )
    return output

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_kind = dataset_cfg.pop("kind", "stable_worldmodel")
    validation_path = dataset_cfg.pop("validation_path", None)
    if dataset_kind == "boxing":
        dataset_cfg.pop("keys_to_load", None)
        dataset_cfg.pop("keys_to_cache", None)
        dataset_path = dataset_cfg.pop("path")
        dataset = BoxingDataset(dataset_path, transform=None, **dataset_cfg)
        val_set = BoxingDataset(validation_path, transform=None, **dataset_cfg)
    else:
        dataset_name = dataset_cfg.pop("name")
        cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
        dataset = swm.data.load_dataset(
            dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
        )
        val_set = None
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]

    with open_dict(cfg):
        if dataset_kind == "boxing":
            cfg.model.action_encoder = OmegaConf.create(
                {
                    "_target_": "module.DiscreteActionEncoder",
                    "num_actions": int(cfg.data.num_actions),
                    "emb_dim": int(cfg.embed_dim),
                    "action_emb_dim": 32,
                }
            )
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            if dataset_kind == "boxing" and col in {"action", "reward", "termination"}:
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        if dataset_kind != "boxing":
            cfg.model.action_encoder.input_dim = (
                cfg.data.dataset.frameskip * dataset.get_dim("action")
            )

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform
    if val_set is not None:
        val_set.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    if val_set is None:
        train_set, val_set = spt.data.random_split(
            dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
        )
    else:
        train_set = dataset

    if dataset_kind == "boxing":
        loader_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
        batch_size = loader_cfg.pop("batch_size")
        train = torch.utils.data.DataLoader(
            train_set,
            batch_sampler=LocalityBatchSampler(
                train_set, batch_size, shuffle=True, drop_last=True, generator=rnd_gen
            ),
            **loader_cfg,
        )
        validation_cfg = cfg.get("boxing_validation", {})
        validation_loader_cfg = dict(loader_cfg)
        validation_loader_cfg["num_workers"] = int(
            validation_cfg.get("num_workers", min(2, loader_cfg.get("num_workers", 0)))
        )
        natural_val, terminal_val, validation_stats = make_boxing_validation_loaders(
            val_set,
            validation_loader_cfg,
            batch_size=batch_size,
            seed=cfg.seed,
            natural_size=validation_cfg.get("natural_size", 1280),
            terminal_negative_ratio=validation_cfg.get(
                "terminal_negative_ratio", 4
            ),
        )
        print(f"Boxing validation streams: {validation_stats}", flush=True)
        val = natural_val
    else:
        train = torch.utils.data.DataLoader(
            train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
        )
        val = torch.utils.data.DataLoader(
            val_set, **cfg.loader, shuffle=False, drop_last=False
        )

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    if dataset_kind == "boxing":
        data_module = BoxingDataModule(
            train=train,
            natural_val=natural_val,
            terminal_val=terminal_val,
        )
    else:
        data_module = spt.data.DataModule(train=train, val=val)
    module_cls = BoxingModule if dataset_kind == "boxing" else spt.Module
    world_model = module_cls(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1,
    )
    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    resume_callback = ModelCheckpoint(
        dirpath=str(run_dir),
        filename=f"{cfg.output_model_name}_weights",
        every_n_train_steps=int(cfg.get("resume_every_n_train_steps", 500)),
        save_top_k=1,
        save_weights_only=False,
        enable_version_counter=False,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback, resume_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
