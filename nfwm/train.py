import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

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

    inverse_weight = float(cfg.loss.nfwm.get("inverse_dynamics_weight", 0.0))
    output["inverse_dynamics_loss"] = emb.new_zeros(())
    output["weighted_inverse_dynamics_loss"] = emb.new_zeros(())
    output["diag/inverse_dynamics_weight"] = emb.new_tensor(inverse_weight)
    if inverse_weight > 0:
        if not hasattr(self.model, "inverse_dynamics"):
            raise ValueError("inverse_dynamics_weight > 0 requires an inverse head")
        target_mode = str(cfg.loss.nfwm.inverse_dynamics_target).lower()
        if target_mode in {"raw", "raw_action", "normalized_raw_action"}:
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
        output["inverse_dynamics_loss"] = F.mse_loss(
            inv_pred.float(), inv_target.float()
        )
        output["weighted_inverse_dynamics_loss"] = (
            inverse_weight * output["inverse_dynamics_loss"]
        )
        add_flat_stats(output, "invdyn_q_t", inv_stats["q_t"])
        add_flat_stats(output, "invdyn_q_tp1", inv_stats["q_tp1"])
        add_flat_stats(output, "invdyn_q_delta", inv_stats["q_delta"])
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
            output["inverse_dynamics_loss"] / mean_baseline_mse.clamp_min(1e-8)
        )
        output["diag/invdyn_pred_target_dim_std_ratio"] = (
            pred_dim_std / target_dim_std.clamp_min(1e-8)
        )

    output["loss"] = (
        output["weighted_prior_nll_loss"]
        + output["weighted_logdet_loss"]
        + float(cfg.loss.nfwm.latent_norm_weight) * output["latent_norm_loss"]
        + output["weighted_inverse_dynamics_loss"]
    )

    metrics = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if torch.is_tensor(v) and v.ndim == 0
    }
    self.log_dict(metrics, on_step=True, on_epoch=False, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="nfwm")
def run(cfg):
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )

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
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim("action")
        )
        inverse_target = str(cfg.loss.nfwm.inverse_dynamics_target).lower()
        if inverse_target in {"raw", "raw_action", "normalized_raw_action"}:
            cfg.model.inverse_dynamics_action_dim = cfg.model.action_encoder.input_dim

    dataset.transform = spt.data.transforms.Compose(*transforms)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )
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
    module = spt.Module(
        model=model,
        forward=partial(nfwm_forward, cfg=cfg),
        optim=optimizers,
    )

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
