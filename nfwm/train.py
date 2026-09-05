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
from utils import (
    NFWMRolloutVizCallback,
    SaveCkptCallback,
    get_column_normalizer,
    get_img_preprocessor,
    get_raw_img_preprocessor,
)


def _resolve_checkpoint_path(path: str) -> Path:
    checkpoint = Path(path).expanduser()
    if checkpoint.is_absolute():
        return checkpoint
    return Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints")) / checkpoint


def _checkpoint_epoch(path: Path) -> int:
    try:
        return int(path.stem.removeprefix("weights_epoch_"))
    except ValueError:
        return -1


def maybe_load_model_checkpoint(model: torch.nn.Module, cfg) -> None:
    checkpoint = cfg.get("init_model_checkpoint")
    if not checkpoint:
        return

    checkpoint_path = _resolve_checkpoint_path(str(checkpoint))
    if checkpoint_path.is_dir():
        candidates = sorted(
            checkpoint_path.glob("weights_epoch_*.pt"), key=_checkpoint_epoch
        )
        if not candidates:
            raise FileNotFoundError(f"No epoch checkpoint found in {checkpoint_path}")
        checkpoint_path = candidates[-1]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("model."): value for key, value in state.items()}
    strict = bool(cfg.get("init_model_strict", True))
    incompatible = model.load_state_dict(state, strict=strict)
    print(f"Loaded {checkpoint_path} (strict={strict})", flush=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(f"Missing keys: {incompatible.missing_keys}", flush=True)
        print(f"Unexpected keys: {incompatible.unexpected_keys}", flush=True)


def add_flat_stats(output: dict, prefix: str, value: torch.Tensor) -> None:
    flat = value.float().reshape(-1, value.size(-1))
    dim_std = flat.std(dim=0, unbiased=False)
    output[f"diag/{prefix}_norm"] = flat.norm(dim=-1).mean()
    output[f"diag/{prefix}_std"] = flat.std(unbiased=False)
    output[f"diag/{prefix}_dim_std_min"] = dim_std.min()
    output[f"diag/{prefix}_dim_std_mean"] = dim_std.mean()
    output[f"diag/{prefix}_dim_std_max"] = dim_std.max()
    output[f"diag/{prefix}_dim_std_max_over_mean"] = (
        dim_std.max() / dim_std.mean().clamp_min(1e-6)
    )


def nfwm_forward(self, batch, stage, cfg):
    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    if n_preds != 1:
        raise ValueError("NFWM expects num_preds=1 for next-step training")

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    val_noise = bool(cfg.loss.nfwm.get("val_noise", False))
    force_noise = True if stage.startswith("val") and val_noise else None
    output = self.model.encode(batch, force_noise=force_noise)
    emb = output["emb"]
    logdet = output["logdet"]
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds : n_preds + ctx_len]
    if tgt_emb.size(1) != ctx_emb.size(1):
        raise ValueError(
            f"NFWM target length {tgt_emb.size(1)} does not match context length {ctx_emb.size(1)}"
        )

    prior = self.model.predict(ctx_emb, ctx_act)
    prior_nll = self.model.prior_nll(prior, tgt_emb)
    target_logdet = logdet[:, n_preds : n_preds + prior_nll.size(1)]

    prior_normalizer = 1.0
    logdet_normalizer = 1.0
    if cfg.loss.nfwm.get("per_dim_mean", False):
        prior_normalizer = float(
            getattr(
                self.model,
                "prior_loss_normalizer_dim",
                tgt_emb.size(-2) * tgt_emb.size(-1),
            )
        )
        logdet_normalizer = float(
            getattr(self.model, "logdet_loss_normalizer_dim", prior_normalizer)
        )

    output["prior_nll_loss"] = prior_nll.mean() / prior_normalizer
    output["weighted_prior_nll_loss"] = (
        float(cfg.loss.nfwm.prior_nll_weight) * output["prior_nll_loss"]
    )
    output["logdet_loss"] = -target_logdet.mean() / logdet_normalizer
    output["weighted_logdet_loss"] = (
        float(cfg.loss.nfwm.logdet_weight) * output["logdet_loss"]
    )
    output["pred_mse_loss"] = (prior["mu"] - tgt_emb).pow(2).mean()
    output["latent_norm_loss"] = emb.float().pow(2).mean()
    output["diag/prior_loss_normalizer"] = prior_nll.new_tensor(prior_normalizer)
    output["diag/logdet_loss_normalizer"] = target_logdet.new_tensor(logdet_normalizer)
    output["diag/mu_norm"] = prior["mu"].float().norm(dim=(-1, -2)).mean()
    output["diag/mu_mean"] = prior["mu"].float().mean()
    output["diag/mu_std"] = prior["mu"].float().std(unbiased=False)
    output["diag/u_norm"] = tgt_emb.float().norm(dim=(-1, -2)).mean()
    output["diag/u_mean"] = tgt_emb.float().mean()
    output["diag/u_std"] = tgt_emb.float().std(unbiased=False)
    output["diag/u_minus_mu_norm"] = (
        (tgt_emb.float() - prior["mu"].float()).norm(dim=(-1, -2)).mean()
    )
    sigma = prior.get("sigma", torch.ones_like(prior["mu"])).float()
    dynamics_z = (tgt_emb.float() - prior["mu"].float()) / sigma
    output["diag/dynamics_z_mean"] = dynamics_z.mean()
    output["diag/dynamics_z_std"] = dynamics_z.std(unbiased=False)
    output["diag/dynamics_sigma_mean"] = sigma.mean()
    output["diag/dynamics_sigma_std"] = sigma.std(unbiased=False)
    output["diag/dynamics_sigma_min"] = sigma.min()
    output["diag/dynamics_sigma_max"] = sigma.max()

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
    auxiliary_loss = emb.new_zeros(())
    encoder_auxiliary = None
    if encoder_reward_weight > 0 or encoder_termination_weight > 0:
        # Current-state-only by definition: z[t] -> label[t]. Do not expose
        # a[t] or predictor-produced z[t+1] to the encoder probe.
        encoder_auxiliary = self.model.predict_encoder_auxiliary(ctx_emb)
    if "reward" in batch and predictor_reward_weight > 0:
        reward_target = batch["reward"][:, :ctx_len].float()
        output["predictor_reward_loss"] = F.smooth_l1_loss(
            prior["reward"].float(), reward_target
        )
        auxiliary_loss = (
            auxiliary_loss
            + predictor_reward_weight * output["predictor_reward_loss"]
        )
    if "reward" in batch and encoder_reward_weight > 0:
        reward_target = batch["reward"][:, :ctx_len].float()
        output["encoder_reward_loss"] = F.smooth_l1_loss(
            encoder_auxiliary["reward"].float(), reward_target
        )
        auxiliary_loss = (
            auxiliary_loss + encoder_reward_weight * output["encoder_reward_loss"]
        )
    if "termination" in batch and predictor_termination_weight > 0:
        termination_target = batch["termination"][:, :ctx_len].float()
        output["predictor_termination_loss"] = F.binary_cross_entropy_with_logits(
            prior["termination_logit"].float(),
            termination_target,
            pos_weight=termination_target.new_tensor(
                float(auxiliary_cfg.get("termination_pos_weight", 1.0))
            ),
        )
        auxiliary_loss = (
            auxiliary_loss
            + predictor_termination_weight * output["predictor_termination_loss"]
        )
        if stage == "validate_terminal":
            output["predictor_termination_validation_logits"] = prior[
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
        auxiliary_loss = (
            auxiliary_loss
            + encoder_termination_weight * output["encoder_termination_loss"]
        )
        if stage == "validate_terminal":
            output["encoder_termination_validation_logits"] = encoder_auxiliary[
                "termination_logit"
            ].detach()
            output["encoder_termination_validation_targets"] = (
                termination_target.detach()
            )

    inverse_weight = float(cfg.loss.nfwm.get("inverse_dynamics_weight", 0.0))
    output["inverse_dynamics_loss"] = emb.new_zeros(())
    output["weighted_inverse_dynamics_loss"] = emb.new_zeros(())
    output["diag/inverse_dynamics_weight"] = emb.new_tensor(inverse_weight)
    if inverse_weight > 0:
        if not hasattr(self.model, "inverse_dynamics"):
            raise ValueError("inverse_dynamics_weight > 0 requires an inverse head")
        target_mode = str(cfg.loss.nfwm.inverse_dynamics_target).lower()
        if target_mode in {
            "raw",
            "raw_action",
            "normalized_raw_action",
            "discrete_action",
        }:
            inv_target = batch["action"][:, :ctx_len]
        elif target_mode in {"encoded", "encoded_action", "action_embedding"}:
            inv_target = ctx_act
        else:
            raise ValueError(
                "loss.nfwm.inverse_dynamics_target must be encoded_action or raw_action"
            )
        inv_target = inv_target.detach()
        inv_pred, inv_stats = self.model.inverse_dynamics(
            ctx_emb, tgt_emb, return_stats=True
        )
        inverse_loss_type = str(
            cfg.loss.nfwm.get("inverse_dynamics_loss", "mse")
        ).lower()
        if inverse_loss_type in {"ce", "cross_entropy"}:
            num_actions = int(cfg.data.num_actions)
            inv_logits = inv_pred.reshape(*inv_pred.shape[:-1], num_actions)
            output["inverse_dynamics_loss"] = F.cross_entropy(
                inv_logits.reshape(-1, num_actions), inv_target.long().reshape(-1)
            )
            output["inverse_dynamics_accuracy"] = (
                inv_logits.argmax(dim=-1) == inv_target.long()
            ).float().mean()
        elif inverse_loss_type == "mse":
            output["inverse_dynamics_loss"] = F.mse_loss(
                inv_pred.float(), inv_target.float()
            )
        else:
            raise ValueError(f"Unknown inverse_dynamics_loss={inverse_loss_type}")
        output["weighted_inverse_dynamics_loss"] = (
            inverse_weight * output["inverse_dynamics_loss"]
        )
        add_flat_stats(output, "invdyn_q_t", inv_stats["q_t"])
        add_flat_stats(output, "invdyn_q_tp1", inv_stats["q_tp1"])
        add_flat_stats(output, "invdyn_q_delta", inv_stats["q_delta"])
        if inverse_loss_type == "mse":
            add_flat_stats(output, "invdyn_pred_action", inv_pred)
            add_flat_stats(output, "invdyn_target_action", inv_target)
            output["diag/invdyn_action_cos"] = F.cosine_similarity(
                inv_pred.float().reshape(-1, inv_pred.size(-1)),
                inv_target.float().reshape(-1, inv_target.size(-1)),
                dim=-1,
            ).mean()
            inv_pred_flat = inv_pred.float().reshape(-1, inv_pred.size(-1))
            inv_target_flat = inv_target.float().reshape(-1, inv_target.size(-1))
            mean_target = inv_target_flat.mean(dim=0, keepdim=True)
            mean_baseline_mse = (inv_target_flat - mean_target).pow(2).mean()
            pred_dim_std = inv_pred_flat.std(dim=0, unbiased=False).mean()
            target_dim_std = inv_target_flat.std(dim=0, unbiased=False).mean()
            output["diag/invdyn_mean_action_baseline_mse"] = mean_baseline_mse
            output["diag/invdyn_r2_vs_mean_action"] = 1.0 - (
                output["inverse_dynamics_loss"]
                / mean_baseline_mse.clamp_min(1e-8)
            )
            output["diag/invdyn_pred_target_dim_std_ratio"] = (
                pred_dim_std / target_dim_std.clamp_min(1e-8)
            )

    output["loss"] = (
        output["weighted_prior_nll_loss"]
        + output["weighted_logdet_loss"]
        + float(cfg.loss.nfwm.latent_norm_weight) * output["latent_norm_loss"]
        + output["weighted_inverse_dynamics_loss"]
        + auxiliary_loss
    )

    metrics = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if torch.is_tensor(v) and v.ndim == 0
    }
    dataset_kind = str(cfg.data.dataset.get("kind", "stable_worldmodel"))
    if dataset_kind == "boxing":
        self.log_dict(
            metrics,
            on_step=stage == "fit",
            on_epoch=stage != "fit",
            sync_dist=True,
            add_dataloader_idx=False,
        )
    else:
        self.log_dict(metrics, on_step=True, on_epoch=False, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="nfwm")
def run(cfg):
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

    image_preprocess = cfg.get("image_preprocess", "raw")
    if image_preprocess == "imagenet":
        img_preprocessor = get_img_preprocessor(
            source="pixels", target="pixels", img_size=cfg.img_size
        )
    elif image_preprocess == "raw":
        img_preprocessor = get_raw_img_preprocessor(
            source="pixels", target="pixels", img_size=cfg.img_size
        )
    else:
        raise ValueError(f"Unknown image_preprocess={image_preprocess}")
    transforms = [img_preprocessor]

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
            cfg.model.inverse_dynamics_action_dim = int(cfg.data.num_actions)
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            if dataset_kind == "boxing" and col in {"action", "reward", "termination"}:
                continue
            transforms.append(get_column_normalizer(dataset, col, col))
        if dataset_kind != "boxing":
            cfg.model.action_encoder.input_dim = (
                cfg.data.dataset.frameskip * dataset.get_dim("action")
            )
        inverse_target = str(cfg.loss.nfwm.inverse_dynamics_target).lower()
        if inverse_target in {"raw", "raw_action", "normalized_raw_action"}:
            cfg.model.inverse_dynamics_action_dim = cfg.model.action_encoder.input_dim

    dataset.transform = spt.data.transforms.Compose(*transforms)
    if val_set is not None:
        val_set.transform = dataset.transform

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
        train_loader = torch.utils.data.DataLoader(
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
        natural_val_loader, terminal_val_loader, validation_stats = (
            make_boxing_validation_loaders(
                val_set,
                validation_loader_cfg,
                batch_size=batch_size,
                seed=cfg.seed,
                natural_size=validation_cfg.get("natural_size", 1280),
                terminal_negative_ratio=validation_cfg.get(
                    "terminal_negative_ratio", 4
                ),
            )
        )
        print(f"Boxing validation streams: {validation_stats}", flush=True)
        val_loader = natural_val_loader
    else:
        train_loader = torch.utils.data.DataLoader(
            train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
        )
        val_loader = torch.utils.data.DataLoader(
            val_set, **cfg.loader, shuffle=False, drop_last=False
        )

    model = hydra.utils.instantiate(cfg.model)
    maybe_load_model_checkpoint(model, cfg)
    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }
    module_cls = BoxingModule if dataset_kind == "boxing" else spt.Module
    module = module_cls(
        model=model,
        forward=partial(nfwm_forward, cfg=cfg),
        optim=optimizers,
    )

    if dataset_kind == "boxing":
        data_module = BoxingDataModule(
            train=train_loader,
            natural_val=natural_val_loader,
            terminal_val=terminal_val_loader,
        )
    else:
        data_module = spt.data.DataModule(train=train_loader, val=val_loader)
    run_id = cfg.get("subdir") or cfg.output_model_name
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.yaml").open("w") as f:
        OmegaConf.save(cfg, f)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    callbacks = [
        SaveCkptCallback(
            run_name=cfg.output_model_name,
            cfg=cfg.model,
            epoch_interval=int(cfg.get("checkpoint_every_n_epochs", 1)),
            epoch_offset=int(cfg.get("checkpoint_epoch_offset", 0)),
        )
    ]
    resume_every_n_train_steps = int(
        cfg.get("resume_every_n_train_steps", 0) or 0
    )
    if resume_every_n_train_steps > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(run_dir),
                filename=f"{cfg.output_model_name}_weights",
                every_n_train_steps=resume_every_n_train_steps,
                save_top_k=1,
                save_weights_only=False,
                enable_version_counter=False,
            )
        )
    rollout_cfg = cfg.get("rollout_viz", {})
    if rollout_cfg.get("enabled", False):
        callbacks.append(
            NFWMRolloutVizCallback(
                dataset=rollout_cfg.dataset,
                train_dataset=rollout_cfg.train_dataset,
                output_dir=rollout_cfg.output_dir,
                every_n_epochs=rollout_cfg.get("every_n_epochs", 1),
                horizon=rollout_cfg.get("horizon", 5),
                frameskip=rollout_cfg.get("frameskip", cfg.data.dataset.frameskip),
                history_size=rollout_cfg.get("history_size", cfg.history_size),
                img_size=rollout_cfg.get("img_size", cfg.img_size),
                display_size=rollout_cfg.get("display_size", 224),
                display_flip_vertical=rollout_cfg.get("display_flip_vertical", False),
                episode_index=rollout_cfg.get("episode_index"),
                start_step=rollout_cfg.get("start_step"),
                seed=rollout_cfg.get("seed", cfg.seed),
                epoch_offset=int(cfg.get("checkpoint_epoch_offset", 0)),
            )
        )
    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )
    manager()


if __name__ == "__main__":
    run()
