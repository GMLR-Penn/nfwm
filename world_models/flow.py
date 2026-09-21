"""Invertible image transformations and action-conditioned attention."""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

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


class InverseDynamicsHead(nn.Module):
    """Small MLP that predicts an encoded action from latent motion features."""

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
