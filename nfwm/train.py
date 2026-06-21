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
    SaveCkptCallback,
    get_column_normalizer,
    get_img_preprocessor,
    get_raw_img_preprocessor,
)


def agg_temporal_straightening_loss(
    features: torch.Tensor,
    agg_head,
    eps: float = 1e-6,
    step_thresh: float = 1e-6,
):
    if features.size(1) < 3:
        loss = features.new_zeros(())
        stats = {
            "cosine": features.new_zeros(()),
            "q_std": features.new_zeros(()),
            "velocity_norm": features.new_zeros(()),
        }
        return loss, stats

    flat = features.float().flatten(start_dim=2)
    flat = F.layer_norm(flat, flat.shape[-1:])
    q = agg_head(flat)
    q = F.layer_norm(q.float(), q.shape[-1:])

    v1 = q[:, 1:-1] - q[:, :-2]
    v2 = q[:, 2:] - q[:, 1:-1]
    cos = F.cosine_similarity(v1, v2, dim=-1, eps=eps)
    loss = 1.0 - cos
    if step_thresh > 0:
        mask = (v1.norm(dim=-1) > step_thresh) & (v2.norm(dim=-1) > step_thresh)
        if mask.any():
            loss = loss[mask]

    stats = {
        "cosine": cos.mean().detach(),
        "q_std": q.std(unbiased=False).detach(),
        "velocity_norm": (
            0.5 * (v1.norm(dim=-1).mean() + v2.norm(dim=-1).mean())
        ).detach(),
    }
    return loss.mean(), stats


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

    normalizer = 1.0
    if cfg.loss.nfwm.get("per_dim_mean", False):
        normalizer = float(
            getattr(
                self.model,
                "prior_loss_normalizer_dim",
                tgt_emb.size(-2) * tgt_emb.size(-1),
            )
        )

    output["prior_nll_loss"] = prior_nll.mean() / normalizer
    output["logdet_loss"] = -target_logdet.mean() / normalizer
    output["weighted_logdet_loss"] = (
        float(cfg.loss.nfwm.logdet_weight) * output["logdet_loss"]
    )
    output["pred_mse_loss"] = (prior["mu"] - tgt_emb).pow(2).mean()
    output["latent_norm_loss"] = emb.float().pow(2).mean()
    output["diag/mu_norm"] = prior["mu"].float().norm(dim=(-1, -2)).mean()
    output["diag/mu_mean"] = prior["mu"].float().mean()
    output["diag/mu_std"] = prior["mu"].float().std(unbiased=False)
    output["diag/u_norm"] = tgt_emb.float().norm(dim=(-1, -2)).mean()
    output["diag/u_mean"] = tgt_emb.float().mean()
    output["diag/u_std"] = tgt_emb.float().std(unbiased=False)
    output["diag/u_minus_mu_norm"] = (tgt_emb.float() - prior["mu"].float()).norm(
        dim=(-1, -2)
    ).mean()

    inverse_weight = float(cfg.loss.nfwm.get("inverse_dynamics_weight", 0.0))
    output["inverse_dynamics_loss"] = emb.new_zeros(())
    output["weighted_inverse_dynamics_loss"] = emb.new_zeros(())
    output["diag/inverse_dynamics_weight"] = emb.new_tensor(inverse_weight)
    if inverse_weight > 0:
        if not hasattr(self.model, "inverse_dynamics"):
            raise ValueError("inverse_dynamics_weight > 0 requires an inverse head")
        inv_target = ctx_act.detach()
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

    ts_weight = float(cfg.loss.nfwm.get("temporal_straightening_weight", 0.0))
    output["temporal_straightening_loss"] = emb.new_zeros(())
    output["weighted_temporal_straightening_loss"] = emb.new_zeros(())
    output["diag/temporal_straightening_weight"] = emb.new_tensor(ts_weight)
    output["diag/temporal_cosine"] = emb.new_zeros(())
    if ts_weight > 0:
        if getattr(self.model, "temporal_agg_head", None) is None:
            raise ValueError("temporal_straightening_weight > 0 requires temporal_agg_enabled=true")
        ts_loss, ts_stats = agg_temporal_straightening_loss(
            emb,
            self.model.temporal_agg_head,
            step_thresh=float(cfg.loss.nfwm.get("temporal_straightening_step_thresh", 1e-6)),
        )
        output["temporal_straightening_loss"] = ts_loss
        output["weighted_temporal_straightening_loss"] = ts_weight * ts_loss
        output["diag/temporal_cosine"] = ts_stats["cosine"]
        output["diag/ts_q_std"] = ts_stats["q_std"]
        output["diag/ts_velocity_norm"] = ts_stats["velocity_norm"]

    output["loss"] = (
        output["prior_nll_loss"]
        + output["weighted_logdet_loss"]
        + float(cfg.loss.nfwm.latent_norm_weight) * output["latent_norm_loss"]
        + output["weighted_inverse_dynamics_loss"]
        + output["weighted_temporal_straightening_loss"]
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
            epoch_interval=cfg.get("checkpoint_epoch_interval", 1),
        )
    ]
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
