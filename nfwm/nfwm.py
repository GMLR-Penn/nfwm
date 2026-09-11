"""NFWM: invertible patch encoder with an autoregressive Gaussian world prior."""

from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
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


class PermutationIndex(Permutation):
    def __init__(self, order: torch.Tensor | list[int] | tuple[int, ...]):
        super().__init__()
        order = torch.as_tensor(order, dtype=torch.long)
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(order.numel(), dtype=torch.long)
        self.register_buffer("order", order)
        self.register_buffer("inverse_order", inverse_order)

    def forward(
        self, x: torch.Tensor, dim: int = 1, inverse: bool = False
    ) -> torch.Tensor:
        index = self.inverse_order if inverse else self.order
        return x.index_select(dim, index.to(x.device))


def scan_order_indices(num_patches: int, scan_order: str) -> list[int]:
    aliases = {
        "raster": "row_major_alt",
        "row_major": "row_major_alt",
        "row-major": "row_major_alt",
        "column": "column_major_alt",
        "col_major": "column_major_alt",
        "column_major": "column_major_alt",
        "column-major": "column_major_alt",
        "bottom_up": "bottom_up_row_major_alt",
        "bottom-up": "bottom_up_row_major_alt",
        "bottom_up_row_major": "bottom_up_row_major_alt",
        "bottom-up-row-major": "bottom_up_row_major_alt",
    }
    scan_order = aliases.get(str(scan_order).lower(), str(scan_order).lower())
    grid = int(round(math.sqrt(num_patches)))
    if grid * grid != num_patches:
        raise ValueError(f"scan_order={scan_order} requires a square patch grid")
    if scan_order == "row_major_alt":
        return list(range(num_patches))
    if scan_order == "column_major_alt":
        return [r * grid + c for c in range(grid) for r in range(grid)]
    if scan_order == "bottom_up_row_major_alt":
        return [r * grid + c for r in range(grid - 1, -1, -1) for c in range(grid)]
    raise ValueError(
        f"Unknown scan_order={scan_order}. Use row_major_alt, column_major_alt, "
        "or bottom_up_row_major_alt."
    )


class MaskedAttention(nn.Module):
    def __init__(
        self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0
    ):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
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
        self.attn = MaskedAttention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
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
        self.attn = MaskedAttention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout
        )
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
        scan_order: str = "row_major_alt",
        num_register_tokens: int = 8,
        register_position: str = "append",
        register_tokens_learnable: bool = False,
        register_noise_std: float = 0.05,
        register_noise_temporal_shared: bool = False,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if int(num_register_tokens) < 0:
            raise ValueError("num_register_tokens must be non-negative")
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.patch_dim = in_channels * patch_size**2
        self.image_num_patches = (image_size // patch_size) ** 2
        self.num_register_tokens = int(num_register_tokens)
        self.num_patches = self.image_num_patches + self.num_register_tokens
        self.scan_order = str(scan_order)
        self.register_position = str(register_position).lower()
        self.register_tokens_learnable = bool(register_tokens_learnable)
        self.register_noise_std = float(register_noise_std)
        self.register_noise_temporal_shared = bool(register_noise_temporal_shared)
        if self.register_noise_std < 0:
            raise ValueError("register_noise_std must be non-negative")
        if self.register_position not in {"append", "front", "prepend"}:
            raise ValueError("register_position must be append, front, or prepend")
        if self.num_register_tokens == 0:
            self.register_parameter("register_tokens", None)
        elif self.register_tokens_learnable:
            self.register_tokens = nn.Parameter(
                torch.randn(1, self.num_register_tokens, self.patch_dim) * 1e-2
            )
        else:
            self.register_buffer(
                "register_tokens",
                torch.zeros(1, self.num_register_tokens, self.patch_dim),
            )

        image_order = scan_order_indices(self.image_num_patches, self.scan_order)
        register_order = list(
            range(
                self.image_num_patches,
                self.image_num_patches + self.num_register_tokens,
            )
        )
        order = (
            register_order + image_order
            if self.register_position in {"front", "prepend"}
            else image_order + register_order
        )
        if order == list(range(self.num_patches)):
            permutations = [PermutationIdentity(), PermutationFlip()]
        else:
            permutations = [
                PermutationIndex(order),
                PermutationIndex(list(reversed(order))),
            ]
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
        return F.unfold(
            x, kernel_size=self.patch_size, stride=self.patch_size
        ).transpose(1, 2)

    def add_register_tokens(
        self,
        patches: torch.Tensor,
        *,
        use_noise: bool = False,
        register_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.num_register_tokens == 0:
            return patches
        registers = self.register_tokens.expand(patches.size(0), -1, -1)
        if use_noise and self.register_noise_std > 0:
            if register_noise is None:
                register_noise = torch.randn_like(registers)
            elif register_noise.shape != registers.shape:
                raise ValueError(
                    "register_noise must match expanded register shape "
                    f"{tuple(registers.shape)}, got {tuple(register_noise.shape)}"
                )
            registers = registers + self.register_noise_std * register_noise.to(
                device=registers.device,
                dtype=registers.dtype,
            )
        if self.register_position in {"front", "prepend"}:
            return torch.cat([registers, patches], dim=1)
        return torch.cat([patches, registers], dim=1)

    def image_patches_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.register_position in {"front", "prepend"}:
            start = self.num_register_tokens
            return tokens[..., start : start + self.image_num_patches, :]
        return tokens[..., : self.image_num_patches, :]

    def register_tokens_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.register_position in {"front", "prepend"}:
            return tokens[..., : self.num_register_tokens, :]
        start = self.image_num_patches
        return tokens[..., start : start + self.num_register_tokens, :]

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        return F.fold(
            x,
            output_size=(self.image_size, self.image_size),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_register_noise: bool = False,
        register_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if x.ndim != 4:
            raise ValueError(f"Expected image tensor of shape (B,C,H,W), got {x.shape}")
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images, got {x.shape[-2:]}"
            )

        z = self.add_register_tokens(
            self.patchify(x),
            use_noise=use_register_noise,
            register_noise=register_noise,
        )
        outputs = []
        logdets = []
        for block in self.blocks:
            z, logdet = block(z)
            outputs.append(z)
            logdets.append(logdet)

        total_logdet = sum(ld.sum(dim=(1, 2)) for ld in logdets)
        return {
            "emb": z,
            "logdet": total_logdet,
            "outputs": outputs,
            "logdets": logdets,
        }

    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for block in reversed(self.blocks):
            x = block.reverse(x)
        return self.unpatchify(self.image_patches_from_tokens(x))


class DetachedRewardTerminationHead(nn.Module):
    """Probe predictor features without sending gradients into the predictor."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        prediction = self.net(hidden.detach())
        return {
            "reward": prediction[..., 0],
            "termination_logit": prediction[..., 1],
        }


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
        num_register_tokens: int = 8,
        auxiliary_hidden_dim: int | None = None,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.num_frames = num_frames
        self.image_num_patches = (image_size // patch_size) ** 2
        self.num_register_tokens = int(num_register_tokens)
        if self.num_register_tokens < 0:
            raise ValueError("num_register_tokens must be non-negative")
        self.num_patches = self.image_num_patches + self.num_register_tokens
        self.output_dim = output_dim or input_dim
        self.fixed_prior_sigma_eq_1 = fixed_prior_sigma_eq_1
        self.sigma_floor = sigma_floor

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.action_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.patch_pos = nn.Parameter(
            torch.randn(1, 1, self.num_patches, hidden_dim) * 1e-2
        )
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
        self.auxiliary_head = (
            DetachedRewardTerminationHead(hidden_dim, hidden_dim=auxiliary_hidden_dim)
            if auxiliary_hidden_dim is not None
            else None
        )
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
        auxiliary = {}
        if self.auxiliary_head is not None:
            # Patch and register tokens use the same probe. Only the final scalar
            # readout averages their token-wise logits; neither token type is special.
            token_auxiliary = self.auxiliary_head(h)
            auxiliary = {
                name: token_prediction.mean(dim=2)
                for name, token_prediction in token_auxiliary.items()
            }
        mu = self.mu_out(h)

        if self.fixed_prior_sigma_eq_1:
            return {"mu": mu, **auxiliary}

        sigma = (
            F.softplus(self.sigma_out(h).float() + INV_SOFTPLUS_1) + self.sigma_floor
        )
        return {"mu": mu, "sigma": sigma.to(mu.dtype), **auxiliary}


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
        noise_std: float = 0.05,
        fixed_prior_sigma_eq_1: bool = True,
        inverse_dynamics_hidden_dim: int = 128,
        inverse_dynamics_action_dim: int = 192,
        inverse_dynamics_dropout: float = 0.0,
        encoder_auxiliary_hidden_dim: int | None = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.noise_std = float(noise_std)
        self.fixed_prior_sigma_eq_1 = bool(fixed_prior_sigma_eq_1)
        self.rollout_sample_prior = True
        self.rollout_sample_register_tokens = True
        self.rollout_prior_noise_scale = 1.0
        self.planning_token_cost_mode = "all_tokens"
        self.encoder_auxiliary_head = (
            DetachedRewardTerminationHead(
                int(getattr(encoder, "patch_dim", inverse_dynamics_action_dim)),
                hidden_dim=int(encoder_auxiliary_hidden_dim),
            )
            if encoder_auxiliary_hidden_dim is not None
            else None
        )
        latent_num_patches = int(getattr(encoder, "num_patches", 1))
        latent_patch_dim = int(getattr(encoder, "patch_dim", 1))
        latent_dim = latent_num_patches * latent_patch_dim
        self.prior_loss_normalizer_dim = latent_dim
        self.logdet_loss_normalizer_dim = latent_dim
        self.inverse_dynamics_head = self._build_inverse_dynamics_head(
            int(inverse_dynamics_hidden_dim), int(inverse_dynamics_action_dim),
            float(inverse_dynamics_dropout),
        )

    def _build_inverse_dynamics_head(self, hidden_dim, action_dim, dropout):
        num_registers = int(getattr(self.encoder, "num_register_tokens", 0))
        if num_registers <= 0:
            raise ValueError("NFWM inverse dynamics requires encoder register tokens")
        return InverseDynamicsHead(
            input_dim=num_registers * self.encoder.patch_dim,
            hidden_dim=hidden_dim, output_dim=action_dim, dropout=dropout,
        )

    def inverse_dynamics(
        self,
        u_t: torch.Tensor,
        u_tp1: torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor:
        q_t = self._inverse_dynamics_readout(u_t)
        q_tp1 = self._inverse_dynamics_readout(u_tp1)
        q_delta = q_tp1 - q_t
        pred = self.inverse_dynamics_head(q_delta)
        if not return_stats:
            return pred
        return pred, {
            "q_t": q_t,
            "q_tp1": q_tp1,
            "q_delta": q_delta,
            "input_is_delta": q_delta.new_ones(()),
        }

    def predict_encoder_auxiliary(
        self, current_emb: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Predict labels from z[t] alone without updating the encoder."""
        if self.encoder_auxiliary_head is None:
            raise RuntimeError("encoder auxiliary head is not configured")
        token_prediction = self.encoder_auxiliary_head(current_emb)
        return {
            name: prediction.mean(dim=-1)
            for name, prediction in token_prediction.items()
        }

    def _inverse_dynamics_readout(self, u: torch.Tensor) -> torch.Tensor:
        q = self.encoder.register_tokens_from_tokens(u).float().flatten(start_dim=2)
        return F.layer_norm(q, q.shape[-1:])

    def encode(self, info: dict, force_noise: bool | None = None) -> dict:
        pixels = info["pixels"].float()
        squeezed_time = pixels.ndim == 4
        if squeezed_time:
            pixels = pixels.unsqueeze(1)
        if pixels.ndim != 5:
            raise ValueError(f"Expected pixels as (B,T,C,H,W), got {pixels.shape}")

        b, t = pixels.shape[:2]
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        use_noise = self.training if force_noise is None else force_noise
        if use_noise and self.noise_std > 0:
            pixels = pixels + self.noise_std * torch.randn_like(pixels)

        deterministic_eval_noise = self.encoder.num_register_tokens > 0 and not self.training and bool(
            getattr(self, "eval_register_noise", False)
        )
        use_register_noise = use_noise or deterministic_eval_noise
        register_noise = None
        if use_register_noise and deterministic_eval_noise:
            register_noise = self._deterministic_eval_register_noise(
                pixels, batch_size=b, time_size=t
            )
        elif use_register_noise and self.encoder.register_noise_temporal_shared:
            register_noise = torch.randn(
                b,
                self.encoder.num_register_tokens,
                self.encoder.patch_dim,
                device=pixels.device,
                dtype=pixels.dtype,
            )
            register_noise = repeat(register_noise, "b n d -> (b t) n d", t=t)

        enc = self.encoder(
            pixels,
            use_register_noise=use_register_noise,
            register_noise=register_noise,
        )
        emb = rearrange(enc["emb"], "(b t) n d -> b t n d", b=b)
        logdet = rearrange(enc["logdet"], "(b t) -> b t", b=b)
        info["emb"] = emb[:, 0] if squeezed_time else emb
        info["logdet"] = logdet[:, 0] if squeezed_time else logdet
        info["encoder_outputs"] = enc.get("outputs")

        if "action" in info:
            info["act_emb"] = self.action_encoder(torch.nan_to_num(info["action"], 0.0))

        return info

    def _deterministic_eval_register_noise(
        self,
        pixels: torch.Tensor,
        *,
        batch_size: int,
        time_size: int,
    ) -> torch.Tensor:
        cache = getattr(self, "_eval_register_noise_cache", None)
        if cache is None:
            cache = {}
            self._eval_register_noise_cache = cache
        pixels_cpu = pixels.detach().to(device="cpu").contiguous()
        digest = hashlib.blake2b(
            pixels_cpu.numpy().tobytes(),
            digest_size=8,
            person=b"nfwm-reg-noise",
        ).digest()
        base_seed = int(getattr(self, "eval_register_noise_seed", 42019))
        temporal_shared = self.encoder.register_noise_temporal_shared
        key = (
            digest,
            tuple(pixels.shape),
            str(pixels.dtype),
            str(pixels.device),
            base_seed,
            temporal_shared,
        )
        if key in cache:
            return cache[key]

        noise_seed = (base_seed ^ int.from_bytes(digest, "little")) & ((1 << 63) - 1)
        generator = torch.Generator(device="cpu").manual_seed(noise_seed)
        if temporal_shared:
            noise = torch.randn(
                batch_size,
                self.encoder.num_register_tokens,
                self.encoder.patch_dim,
                generator=generator,
                dtype=torch.float32,
                device="cpu",
            )
            noise = repeat(noise, "b n d -> (b t) n d", t=time_size)
        else:
            noise = torch.randn(
                batch_size * time_size,
                self.encoder.num_register_tokens,
                self.encoder.patch_dim,
                generator=generator,
                dtype=torch.float32,
                device="cpu",
            )
        noise = noise.to(device=pixels.device, dtype=pixels.dtype)
        if len(cache) >= 256:
            cache.clear()
        cache[key] = noise
        return noise

    def predict(
        self, emb: torch.Tensor, act_emb: torch.Tensor
    ) -> dict[str, torch.Tensor]:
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

    def _sample_prior(
        self, prior: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu = prior["mu"][:, -1:]
        if not self.rollout_sample_prior:
            return mu, mu
        sigma = (
            prior["sigma"][:, -1:]
            if not self.fixed_prior_sigma_eq_1 and "sigma" in prior
            else torch.ones_like(mu)
        )
        generator = getattr(self, "rollout_prior_generator", None)
        eps = torch.randn(
            mu.shape,
            device=mu.device,
            dtype=mu.dtype,
            generator=generator,
        )
        if not self.rollout_sample_register_tokens:
            eps = eps.clone()
            if self.encoder.register_position in {"front", "prepend"}:
                eps[..., : self.encoder.num_register_tokens, :] = 0
            else:
                start = self.encoder.image_num_patches
                eps[..., start : start + self.encoder.num_register_tokens, :] = 0
        return mu + self.rollout_prior_noise_scale * sigma * eps, mu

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
        mu_emb = []
        predicted_rewards = []
        predicted_terminations = []

        for step in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -history_size:]
            act_trunc = act_emb[:, -history_size:]
            prior = self.predict(emb_trunc, act_trunc)
            pred, pred_mu = self._sample_prior(prior)
            emb = torch.cat([emb, pred], dim=1)
            mu_emb.append(pred_mu)
            if "reward" in prior:
                predicted_rewards.append(prior["reward"][:, -1:])
                predicted_terminations.append(prior["termination_logit"][:, -1:])

            next_act = act_future[:, step : step + 1]
            act = torch.cat([act, next_act], dim=1)

        act_emb = self.action_encoder(act)
        emb_trunc = emb[:, -history_size:]
        act_trunc = act_emb[:, -history_size:]
        prior = self.predict(emb_trunc, act_trunc)
        if bool(getattr(self, "rollout_final_mean", False)):
            pred_mu = prior["mu"][:, -1:]
            pred = pred_mu
        else:
            pred, pred_mu = self._sample_prior(prior)
        emb = torch.cat([emb, pred], dim=1)
        mu_emb.append(pred_mu)
        if "reward" in prior:
            predicted_rewards.append(prior["reward"][:, -1:])
            predicted_terminations.append(prior["termination_logit"][:, -1:])

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=b, s=s)
        mu_with_init = torch.cat([emb[:, :1], *mu_emb], dim=1)
        info["predicted_mu_emb"] = rearrange(
            mu_with_init, "(b s) ... -> b s ...", b=b, s=s
        )
        if predicted_rewards:
            info["predicted_reward"] = rearrange(
                torch.cat(predicted_rewards, dim=1), "(b s) t -> b s t", b=b, s=s
            )
            info["predicted_termination_logit"] = rearrange(
                torch.cat(predicted_terminations, dim=1),
                "(b s) t -> b s t",
                b=b,
                s=s,
            )
        return info

    def criterion(self, info_dict: dict):
        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]
        while goal_emb.ndim < pred_emb.ndim:
            goal_emb = goal_emb.unsqueeze(1)
        goal_last = goal_emb.select(dim=-3, index=goal_emb.size(-3) - 1)
        cost_mode = str(self.planning_token_cost_mode).lower()
        if cost_mode in {"patch", "patches", "patches_only", "image_patches"}:
            pred_emb = self.encoder.image_patches_from_tokens(pred_emb)
            goal_last = self.encoder.image_patches_from_tokens(goal_last)
        elif cost_mode in {"register", "registers", "register_only", "registers_only"}:
            if self.encoder.num_register_tokens == 0:
                raise ValueError("Register-only cost is unavailable for a register-free flow")
            pred_emb = self.encoder.register_tokens_from_tokens(pred_emb)
            goal_last = self.encoder.register_tokens_from_tokens(goal_last)
        elif cost_mode not in {"all", "all_tokens", "full"}:
            raise ValueError(f"Unknown planning_token_cost_mode={cost_mode}")
        goal_last = goal_last.unsqueeze(-3).expand_as(pred_emb)
        return F.mse_loss(
            pred_emb[:, :, -1:],
            goal_last[:, :, -1:].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        work = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in info_dict.items()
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
