from pathlib import Path

import torch
from omegaconf import OmegaConf

from module import DiscreteActionEncoder, Embedder
from nfwm import NFWM, InvertiblePatchEncoder, PatchARPredictor
from nfwm_query_reader import NFWMQueryReader


def _section_kwargs(section, names):
    return {name: section[name] for name in names if name in section}


def _build_model(cfg):
    model_cfg = cfg.model
    encoder_cfg = model_cfg.encoder
    predictor_cfg = model_cfg.predictor
    action_cfg = model_cfg.action_encoder

    encoder = InvertiblePatchEncoder(
        **_section_kwargs(
            encoder_cfg,
            [
                "image_size",
                "patch_size",
                "in_channels",
                "hidden_dim",
                "layers_per_block",
                "heads",
                "dim_head",
                "mlp_dim",
                "dropout",
                "soft_clip",
                "use_softplus_scale",
                "sigma_min",
                "scan_order",
                "num_register_tokens",
                "register_position",
                "register_tokens_learnable",
                "register_noise_std",
                "register_noise_temporal_shared",
            ],
        )
    )
    predictor_kwargs = _section_kwargs(
        predictor_cfg,
        [
            "image_size",
            "patch_size",
            "in_channels",
            "num_frames",
            "input_dim",
            "hidden_dim",
            "output_dim",
            "depth",
            "heads",
            "dim_head",
            "mlp_dim",
            "dropout",
            "emb_dropout",
            "fixed_prior_sigma_eq_1",
            "sigma_floor",
            "auxiliary_hidden_dim",
        ],
    )
    predictor_kwargs["num_register_tokens"] = encoder.num_register_tokens
    predictor = PatchARPredictor(**predictor_kwargs)
    if "num_actions" in action_cfg:
        action_encoder = DiscreteActionEncoder(
            **_section_kwargs(
                action_cfg,
                ["num_actions", "emb_dim", "action_emb_dim"],
            )
        )
    else:
        action_encoder = Embedder(
            **_section_kwargs(
                action_cfg,
                ["input_dim", "smoothed_dim", "emb_dim", "mlp_scale"],
            )
        )
    query_reader = str(model_cfg.get("_target_", "")).rsplit(".", 1)[-1] == "NFWMQueryReader"
    model_class = NFWMQueryReader if query_reader else NFWM
    reader_kwargs = _section_kwargs(model_cfg, [
        "reader_num_queries", "reader_depth", "reader_heads", "reader_dim_head",
        "reader_mlp_dim", "reader_dropout",
    ]) if query_reader else {}
    return model_class(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        noise_std=float(model_cfg.get("noise_std", 0.05)),
        fixed_prior_sigma_eq_1=bool(model_cfg.get("fixed_prior_sigma_eq_1", True)),
        inverse_dynamics_hidden_dim=int(
            model_cfg.get("inverse_dynamics_hidden_dim", 128)
        ),
        inverse_dynamics_action_dim=int(
            model_cfg.get("inverse_dynamics_action_dim", 192)
        ),
        inverse_dynamics_dropout=float(model_cfg.get("inverse_dynamics_dropout", 0.0)),
        **reader_kwargs,
        encoder_auxiliary_hidden_dim=model_cfg.get(
            "encoder_auxiliary_hidden_dim", None
        ),
    )


def load_nfwm(checkpoint: str | Path, device: torch.device | str = "cpu"):
    """Strictly load a current NFWM checkpoint or an equivalent earlier checkpoint."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    config_path = checkpoint.parent / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing model config next to checkpoint: {config_path}"
        )
    cfg = OmegaConf.load(config_path)
    model = _build_model(cfg)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("model."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device)
