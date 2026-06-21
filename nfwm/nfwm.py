"""NFWM: invertible patch encoder with an autoregressive Gaussian world prior."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


INV_SOFTPLUS_1 = 0.541324854612918


def inv_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class Permutation(nn.Module):
    def forward(
        self, x: torch.Tensor, dim: int = 1, inverse: bool = False
    ) -> torch.Tensor:
        raise NotImplementedError


class PermutationIdentity(Permutation):
    def forward(
        self, x: torch.Tensor, dim: int = 1, inverse: bool = False
    ) -> torch.Tensor:
        return x


class PermutationFlip(Permutation):
    def forward(
        self, x: torch.Tensor, dim: int = 1, inverse: bool = False
    ) -> torch.Tensor:
        return x.flip(dims=[dim])


class MaskedAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv
        )
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=drop, scale=self.dim_head**-0.5
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attn = MaskedAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x


class MaskedConditionalBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attn = MaskedAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), mask
        )
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class AutoregressiveFlowBlock(nn.Module):
    """TARFlow/STARFlow-style autoregressive affine sub-flow over image patches."""

    def __init__(
        self,
        patch_dim: int,
        hidden_dim: int,
        num_patches: int,
        permutation: Permutation,
        num_layers: int = 3,
        heads: int = 3,
        dim_head: int = 64,
        mlp_dim: int = 768,
        dropout: float = 0.0,
        soft_clip: float = 0.0,
        use_softplus_scale: bool = False,
        sigma_min: float = 0.0,
    ):
        super().__init__()
        if sigma_min < 0:
            raise ValueError("sigma_min must be non-negative")
        if use_softplus_scale and sigma_min >= 1:
            raise ValueError("sigma_min must be < 1 when using softplus scale")
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.permutation = permutation
        self.soft_clip = soft_clip
        self.use_softplus_scale = use_softplus_scale
        self.sigma_min = float(sigma_min)
        self.softplus_shift = (
            inv_softplus(1.0 - self.sigma_min)
            if use_softplus_scale and self.sigma_min > 0
            else INV_SOFTPLUS_1
        )

        self.proj_in = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(num_patches, hidden_dim) * 1e-2)
        self.blocks = nn.ModuleList(
            [
                MaskedBlock(
                    hidden_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.proj_out = nn.Linear(hidden_dim, patch_dim * 2)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)
        self.register_buffer(
            "attn_mask",
            torch.tril(torch.ones(num_patches, num_patches, dtype=torch.bool)),
        )

    def _params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.permutation(x)
        pos_embed = self.permutation(self.pos_embed, dim=0)
        h = self.proj_in(x) + pos_embed
        for block in self.blocks:
            h = block(h, self.attn_mask)
        h = self.proj_out(h)
        if self.soft_clip > 0:
            h = self.soft_clip * torch.tanh(h / self.soft_clip)

        # Params for patch i must not depend on patch i, so shift one step.
        h = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        log_scale, shift = h.chunk(2, dim=-1)
        if self.use_softplus_scale:
            scale = F.softplus(log_scale.float() + self.softplus_shift)
            if self.sigma_min > 0:
                scale = scale + self.sigma_min
        else:
            scale = log_scale.float().exp()
            if self.sigma_min > 0:
                scale = scale + self.sigma_min
        return scale, shift.float()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_perm = self.permutation(x)
        scale, shift = self._params(x)
        z = (x_perm.float() - shift) / scale
        logdet = -torch.log(scale)
        return self.permutation(z.to(x.dtype), inverse=True), self.permutation(
            logdet, inverse=True
        )

    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        z_perm = self.permutation(z).float()
        x_perm = torch.zeros_like(z_perm)
        for i in range(self.num_patches):
            x_partial = self.permutation(x_perm, inverse=True)
            scale, shift = self._params(x_partial)
            x_perm[:, i] = z_perm[:, i] * scale[:, i] + shift[:, i]
        return self.permutation(x_perm.to(z.dtype), inverse=True)


class InvertiblePatchEncoder(nn.Module):
    def __init__(
        self,
        image_size: int = 96,
        patch_size: int = 8,
        in_channels: int = 3,
        hidden_dim: int = 192,
        layers_per_block: list[int] | tuple[int, ...] = (3, 3),
        heads: int = 3,
        dim_head: int = 64,
        mlp_dim: int = 768,
        dropout: float = 0.0,
        soft_clip: float = 0.0,
        use_softplus_scale: bool = False,
        sigma_min: float = 0.0,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.patch_dim = in_channels * patch_size**2
        self.num_patches = (image_size // patch_size) ** 2

        permutations = [PermutationIdentity(), PermutationFlip()]
        self.blocks = nn.ModuleList(
            [
                AutoregressiveFlowBlock(
                    patch_dim=self.patch_dim,
                    hidden_dim=hidden_dim,
                    num_patches=self.num_patches,
                    permutation=permutations[i % 2],
                    num_layers=num_layers,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    soft_clip=soft_clip,
                    use_softplus_scale=use_softplus_scale,
                    sigma_min=sigma_min,
                )
                for i, num_layers in enumerate(layers_per_block)
            ]
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(
            1, 2
        )

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return F.fold(
            x,
            output_size=(self.image_size, self.image_size),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if x.ndim != 4:
            raise ValueError(f"Expected image tensor of shape (B,C,H,W), got {x.shape}")
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images, got {x.shape[-2:]}"
            )

        z = self.patchify(x)
        outputs = []
        logdets = []
        for block in self.blocks:
            z, logdet = block(z)
            outputs.append(z)
            logdets.append(logdet)

        total_logdet = sum(ld.sum(dim=(1, 2)) for ld in logdets)
        return {"emb": z, "logdet": total_logdet, "outputs": outputs, "logdets": logdets}

    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for block in reversed(self.blocks):
            x = block.reverse(x)
        return self.unpatchify(x)


class PatchARPredictor(nn.Module):
    """Block-causal predictor p(h_{t+1} | h_{\le t}, a_{\le t})."""

    def __init__(
        self,
        *,
        image_size: int = 96,
        patch_size: int = 8,
        in_channels: int = 3,
        num_frames: int = 3,
        input_dim: int = 192,
        hidden_dim: int = 192,
        output_dim: int | None = None,
        depth: int = 6,
        heads: int = 3,
        dim_head: int = 64,
        mlp_dim: int = 768,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
        fixed_prior_sigma_eq_1: bool = True,
        sigma_floor: float = 1e-4,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.num_frames = num_frames
        self.num_patches = (image_size // patch_size) ** 2
        self.output_dim = output_dim or input_dim
        self.fixed_prior_sigma_eq_1 = fixed_prior_sigma_eq_1
        self.sigma_floor = sigma_floor

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.action_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.patch_pos = nn.Parameter(torch.randn(1, 1, self.num_patches, hidden_dim) * 1e-2)
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 1e-2)
        self.dropout = nn.Dropout(emb_dropout)
        self.blocks = nn.ModuleList(
            [
                MaskedConditionalBlock(
                    hidden_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.mu_out = nn.Linear(hidden_dim, self.output_dim)
        if fixed_prior_sigma_eq_1:
            self.sigma_out = None
        else:
            self.sigma_out = nn.Linear(hidden_dim, self.output_dim)
            nn.init.constant_(self.sigma_out.weight, 0)
            nn.init.constant_(self.sigma_out.bias, 0)
        self.register_buffer("attn_mask", self._build_block_causal_mask(num_frames))

    def _build_block_causal_mask(self, num_frames: int) -> torch.Tensor:
        token_time = torch.arange(num_frames).repeat_interleave(self.num_patches)
        return token_time[:, None] >= token_time[None, :]

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected latent tensor (B,T,N,D), got {x.shape}")
        b, t, n, _ = x.shape
        if n != self.num_patches:
            raise ValueError(f"Expected {self.num_patches} patches, got {n}")
        if t > self.num_frames:
            raise ValueError(f"Configured for {self.num_frames} frames, got {t}")

        h = self.input_proj(x)
        cond = self.action_proj(c).unsqueeze(2).expand(-1, -1, n, -1)
        h = h + self.patch_pos[:, :, :n] + self.time_pos[:, :t]
        h = self.dropout(h)
        h = rearrange(h, "b t n d -> b (t n) d")
        cond = rearrange(cond, "b t n d -> b (t n) d")
        mask = self.attn_mask[: t * n, : t * n]

        for block in self.blocks:
            h = block(h, cond, mask)
        h = self.norm(h)
        h = rearrange(h, "b (t n) d -> b t n d", b=b, t=t, n=n)
        mu = self.mu_out(h)

        if self.fixed_prior_sigma_eq_1:
            return {"mu": mu}

        sigma = F.softplus(self.sigma_out(h).float() + INV_SOFTPLUS_1) + self.sigma_floor
        return {"mu": mu, "sigma": sigma.to(mu.dtype)}


class TemporalAggHead(nn.Module):
    """Small readout head used by agg temporal-straightening."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InverseDynamicsHead(nn.Module):
    """Predict an encoded action from a latent transition."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 192,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NFWM(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        noise_std: float = 0.01,
        fixed_prior_sigma_eq_1: bool = True,
        temporal_agg_enabled: bool = False,
        temporal_agg_hidden_dim: int = 512,
        temporal_agg_output_dim: int = 128,
        temporal_agg_dropout: float = 0.0,
        inverse_dynamics_enabled: bool = False,
        inverse_dynamics_pool: str = "flatten",
        inverse_dynamics_input_mode: str = "delta",
        inverse_dynamics_hidden_dim: int = 256,
        inverse_dynamics_action_dim: int = 192,
        inverse_dynamics_dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.noise_std = noise_std
        self.fixed_prior_sigma_eq_1 = fixed_prior_sigma_eq_1
        latent_num_patches = int(getattr(encoder, "num_patches", 1))
        latent_patch_dim = int(getattr(encoder, "patch_dim", 1))
        latent_dim = latent_num_patches * latent_patch_dim
        self.prior_loss_normalizer_dim = latent_dim
        self.logdet_loss_normalizer_dim = latent_dim

        self.temporal_agg_head = None
        if temporal_agg_enabled:
            self.temporal_agg_head = TemporalAggHead(
                input_dim=latent_dim,
                hidden_dim=int(temporal_agg_hidden_dim),
                output_dim=int(temporal_agg_output_dim),
                dropout=float(temporal_agg_dropout),
            )

        self.inverse_dynamics_pool = str(inverse_dynamics_pool).lower()
        self.inverse_dynamics_input_mode = str(inverse_dynamics_input_mode).lower()
        self.inverse_dynamics_head = None
        if inverse_dynamics_enabled:
            if self.inverse_dynamics_pool in {"flatten", "flat"}:
                inv_feature_dim = latent_dim
            elif self.inverse_dynamics_pool in {"mean", "avg"}:
                inv_feature_dim = latent_patch_dim
            else:
                raise ValueError("inverse_dynamics_pool must be 'flatten' or 'mean'")

            if self.inverse_dynamics_input_mode in {"delta", "diff"}:
                inv_input_dim = inv_feature_dim
            elif self.inverse_dynamics_input_mode in {"concat", "full"}:
                inv_input_dim = 3 * inv_feature_dim
            else:
                raise ValueError(
                    "inverse_dynamics_input_mode must be 'delta' or 'concat'"
                )

            self.inverse_dynamics_head = InverseDynamicsHead(
                input_dim=inv_input_dim,
                hidden_dim=int(inverse_dynamics_hidden_dim),
                output_dim=int(inverse_dynamics_action_dim),
                dropout=float(inverse_dynamics_dropout),
            )

    def temporal_agg(self, x: torch.Tensor) -> torch.Tensor:
        if self.temporal_agg_head is None:
            raise RuntimeError("temporal_agg_head is not enabled")
        return self.temporal_agg_head(x)

    def inverse_dynamics(
        self,
        u_t: torch.Tensor,
        u_tp1: torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor:
        if self.inverse_dynamics_head is None:
            raise RuntimeError("inverse dynamics head is not enabled")

        q_t = self._inverse_dynamics_readout(u_t)
        q_tp1 = self._inverse_dynamics_readout(u_tp1)
        q_delta = q_tp1 - q_t
        if self.inverse_dynamics_input_mode in {"concat", "full"}:
            inv_input = torch.cat([q_t, q_tp1, q_delta], dim=-1)
        else:
            inv_input = q_delta
        pred = self.inverse_dynamics_head(inv_input)
        if not return_stats:
            return pred
        return pred, {"q_t": q_t, "q_tp1": q_tp1, "q_delta": q_delta}

    def _inverse_dynamics_readout(self, u: torch.Tensor) -> torch.Tensor:
        if self.inverse_dynamics_pool in {"flatten", "flat"}:
            q = u.float().flatten(start_dim=2)
        elif self.inverse_dynamics_pool in {"mean", "avg"}:
            q = u.float().mean(dim=-2)
        else:
            raise ValueError(f"Unknown inverse_dynamics_pool={self.inverse_dynamics_pool}")
        return F.layer_norm(q, q.shape[-1:])

    def encode(self, info: dict, force_noise: bool | None = None) -> dict:
        pixels = info["pixels"].float()
        squeezed_time = pixels.ndim == 4
        if squeezed_time:
            pixels = pixels.unsqueeze(1)
        if pixels.ndim != 5:
            raise ValueError(f"Expected pixels as (B,T,C,H,W), got {pixels.shape}")

        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        use_noise = self.training if force_noise is None else force_noise
        if use_noise and self.noise_std > 0:
            pixels = pixels + self.noise_std * torch.randn_like(pixels)

        enc = self.encoder(pixels)
        emb = rearrange(enc["emb"], "(b t) n d -> b t n d", b=b)
        logdet = rearrange(enc["logdet"], "(b t) -> b t", b=b)
        info["emb"] = emb[:, 0] if squeezed_time else emb
        info["logdet"] = logdet[:, 0] if squeezed_time else logdet
        info["encoder_outputs"] = enc.get("outputs")

        if "action" in info:
            info["act_emb"] = self.action_encoder(torch.nan_to_num(info["action"], 0.0))

        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.predictor(emb, act_emb)

    def prior_nll(
        self, prior: dict[str, torch.Tensor], target: torch.Tensor
    ) -> torch.Tensor:
        mu = prior["mu"]
        err = target.float() - mu.float()
        if self.fixed_prior_sigma_eq_1 or "sigma" not in prior:
            return 0.5 * err.pow(2).sum(dim=(2, 3))

        sigma = prior["sigma"].float()
        return (0.5 * (err / sigma).pow(2) + torch.log(sigma)).sum(dim=(2, 3))

    ####################
    ## Inference only ##
    ####################

    def rollout(
        self,
        info,
        action_sequence,
        history_size: int = 3,
        force_noise: bool | None = None,
    ):
        assert "pixels" in info, "pixels not in info_dict"
        history = info["pixels"].size(2)
        b, s, t = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [history, t - history], dim=2)
        info["action"] = act_0
        n_steps = t - history

        init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        init = self.encode(init, force_noise=force_noise)
        emb = init["emb"].unsqueeze(1).expand(b, s, -1, -1, -1)

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        for step in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -history_size:]
            act_trunc = act_emb[:, -history_size:]
            pred = self.predict(emb_trunc, act_trunc)["mu"][:, -1:]
            emb = torch.cat([emb, pred], dim=1)

            next_act = act_future[:, step : step + 1]
            act = torch.cat([act, next_act], dim=1)

        act_emb = self.action_encoder(act)
        emb_trunc = emb[:, -history_size:]
        act_trunc = act_emb[:, -history_size:]
        pred = self.predict(emb_trunc, act_trunc)["mu"][:, -1:]
        emb = torch.cat([emb, pred], dim=1)

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=b, s=s)
        return info

    def criterion(self, info_dict: dict):
        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]
        if goal_emb.ndim == pred_emb.ndim - 2:
            goal_emb = goal_emb.unsqueeze(1).unsqueeze(1)
        elif goal_emb.ndim == pred_emb.ndim - 1:
            goal_emb = goal_emb.unsqueeze(1)
        goal_last = goal_emb[:, :, -1:]
        goal_last = goal_last.expand_as(pred_emb)
        return F.mse_loss(
            pred_emb[:, :, -1:],
            goal_last[:, :, -1:].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        work = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }

        goal = {k: v[:, 0] for k, v in work.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in list(work.keys()):
            if k.startswith("goal_") and k in goal:
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action", None)
        goal = self.encode(goal)

        work["goal_emb"] = goal["emb"]
        work = self.rollout(work, action_candidates)
        return self.criterion(work)
