"""Invertible visual state with a conditional Gaussian dynamics model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from .flow import (
    AutoregressiveFlowBlock,
    PermutationIdentity,
    PermutationFlip,
    MaskedConditionalBlock,
    InverseDynamicsHead,
    INV_SOFTPLUS_1,
)
from .reader import InverseDynamicsProbe
from .discrete import DetachedRewardTerminationHead


class InvertiblePatchEncoder(nn.Module):
    def __init__(
        self,
        image_size=96,
        patch_size=8,
        in_channels=3,
        hidden_dim=192,
        layers_per_block=(3, 3, 3, 3),
        heads=3,
        dim_head=64,
        mlp_dim=768,
        dropout=0.0,
        soft_clip=4.0,
        use_softplus_scale=True,
        sigma_min=0.1,
    ):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("Image size must be divisible by patch size")
        self.image_size, self.patch_size = image_size, patch_size
        self.in_channels = in_channels
        self.patch_dim = in_channels * patch_size**2
        self.num_patches = (image_size // patch_size) ** 2
        self.image_num_patches = self.num_patches
        permutations = [PermutationIdentity(), PermutationFlip()]
        self.blocks = nn.ModuleList(
            [
                AutoregressiveFlowBlock(
                    self.patch_dim,
                    hidden_dim,
                    self.num_patches,
                    permutations[i % 2],
                    depth,
                    heads,
                    dim_head,
                    mlp_dim,
                    dropout,
                    soft_clip,
                    use_softplus_scale,
                    sigma_min,
                )
                for i, depth in enumerate(layers_per_block)
            ]
        )

    def patchify(self, x):
        return F.unfold(
            x, kernel_size=self.patch_size, stride=self.patch_size
        ).transpose(1, 2)

    def unpatchify(self, x):
        return F.fold(
            x.transpose(1, 2),
            (self.image_size, self.image_size),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                "Expected a batch of square RGB images at the configured resolution"
            )
        z = self.patchify(x)
        outputs, logdets = [], []
        for block in self.blocks:
            z, ld = block(z)
            outputs.append(z)
            logdets.append(ld)
        return dict(
            emb=z,
            logdet=sum(ld.sum(dim=(1, 2)) for ld in logdets),
            outputs=outputs,
            logdets=logdets,
        )

    def reverse_tokens(self, z):
        for block in reversed(self.blocks):
            z = block.reverse(z)
        return z

    def reverse(self, z):
        return self.unpatchify(self.reverse_tokens(z))


class PatchARPredictor(nn.Module):
    def __init__(
        self,
        image_size=96,
        patch_size=8,
        in_channels=3,
        num_frames=3,
        input_dim=192,
        action_dim=None,
        hidden_dim=192,
        output_dim=None,
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.0,
        sigma_floor=1e-4,
        auxiliary_hidden_dim=None,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.num_patches = (image_size // patch_size) ** 2
        self.output_dim = output_dim or input_dim
        self.sigma_floor = sigma_floor
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        action_dim = input_dim if action_dim is None else action_dim
        self.action_proj = (
            nn.Linear(action_dim, hidden_dim)
            if action_dim != hidden_dim
            else nn.Identity()
        )
        self.patch_pos = nn.Parameter(
            torch.randn(1, 1, self.num_patches, hidden_dim) * 1e-2
        )
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 1e-2)
        self.dropout = nn.Dropout(emb_dropout)
        self.blocks = nn.ModuleList(
            [
                MaskedConditionalBlock(hidden_dim, heads, dim_head, mlp_dim, dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.auxiliary_head = (DetachedRewardTerminationHead(hidden_dim, auxiliary_hidden_dim)
                               if auxiliary_hidden_dim is not None else None)
        self.mu_out = nn.Linear(hidden_dim, self.output_dim)
        self.sigma_out = nn.Linear(hidden_dim, self.output_dim)
        nn.init.constant_(self.sigma_out.weight, 0)
        nn.init.constant_(self.sigma_out.bias, 0)
        token_time = torch.arange(num_frames).repeat_interleave(self.num_patches)
        self.register_buffer("attn_mask", token_time[:, None] >= token_time[None, :])

    def forward(self, x, c):
        b, t, n, _ = x.shape
        if n != self.num_patches or t > self.num_frames:
            raise ValueError("Latent shape does not match predictor configuration")
        h = self.input_proj(x)
        cond = self.action_proj(c).unsqueeze(2).expand(-1, -1, n, -1)
        h = self.dropout(h + self.patch_pos[:, :, :n] + self.time_pos[:, :t])
        h = rearrange(h, "b t n d -> b (t n) d")
        cond = rearrange(cond, "b t n d -> b (t n) d")
        for block in self.blocks:
            h = block(h, cond, self.attn_mask[: t * n, : t * n])
        h = rearrange(self.norm(h), "b (t n) d -> b t n d", b=b, t=t, n=n)
        mu = self.mu_out(h)
        sigma = (
            F.softplus(self.sigma_out(h).float() + INV_SOFTPLUS_1) + self.sigma_floor
        )
        auxiliary = {}
        if self.auxiliary_head is not None:
            auxiliary = {k: v.mean(dim=2) for k, v in self.auxiliary_head(h).items()}
        return dict(mu=mu, sigma=sigma.to(mu.dtype), **auxiliary)


class NFWM(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        noise_std=0.05,
        reader_num_queries=8,
        reader_depth=2,
        reader_heads=3,
        reader_dim_head=64,
        reader_mlp_dim=768,
        reader_dropout=0.0,
        inverse_dynamics_hidden_dim=128,
        inverse_dynamics_action_dim=192,
        inverse_dynamics_dropout=0.0,
    ):
        super().__init__()
        self.encoder, self.predictor, self.action_encoder = (
            encoder,
            predictor,
            action_encoder,
        )
        self.noise_std = noise_std
        self.inverse_reader = InverseDynamicsProbe(
            encoder.num_patches,
            encoder.patch_dim,
            reader_num_queries,
            reader_depth,
            reader_heads,
            reader_dim_head,
            reader_mlp_dim,
            reader_dropout,
        )
        self.inverse_dynamics_head = InverseDynamicsHead(
            self.inverse_reader.output_dim,
            inverse_dynamics_hidden_dim,
            inverse_dynamics_action_dim,
            inverse_dynamics_dropout,
        )
        self.rollout_prior_generator = None
        self.rollout_sample_prior = True
        self.rollout_prior_noise_scale = 1.0

    def _sample_prior(self, prior):
        """Boxing: sampled dynamics and a separate conditional-mean policy view."""
        mu = prior["mu"][:, -1:]
        if not self.rollout_sample_prior:
            return mu, mu
        eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype,
                          generator=self.rollout_prior_generator)
        return mu + self.rollout_prior_noise_scale * prior["sigma"][:, -1:] * eps, mu

    def encode(self, info, force_noise=None):
        pixels = info["pixels"].float()
        squeezed = pixels.ndim == 4
        if squeezed:
            pixels = pixels.unsqueeze(1)
        b, t = pixels.shape[:2]
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        if (
            self.training if force_noise is None else force_noise
        ) and self.noise_std > 0:
            pixels = pixels + self.noise_std * torch.randn_like(pixels)
        enc = self.encoder(pixels)
        emb = rearrange(enc["emb"], "(b t) n d -> b t n d", b=b)
        ld = rearrange(enc["logdet"], "(b t) -> b t", b=b)
        info.update(
            emb=emb[:, 0] if squeezed else emb,
            logdet=ld[:, 0] if squeezed else ld,
            encoder_outputs=enc["outputs"],
        )
        if "action" in info:
            info["act_emb"] = self.action_encoder(torch.nan_to_num(info["action"], 0.0))
        return info

    def predict(self, emb, act_emb):
        return self.predictor(emb, act_emb)

    def inverse_dynamics(self, u_t, u_tp1):
        def read(u):
            q = self.inverse_reader(u.float())
            return F.layer_norm(q.float(), q.shape[-1:])

        q_t, q_tp1 = read(u_t), read(u_tp1)
        return self.inverse_dynamics_head(q_tp1 - q_t)

    def prior_nll(self, prior, target):
        mu, sigma = prior["mu"].float(), prior["sigma"].float()
        return (0.5 * ((target.float() - mu) / sigma).square() + sigma.log()).sum(
            dim=(-2, -1)
        )

    def rollout(self, info, action_sequence, history_size=3, force_noise=None):
        history = info["pixels"].size(2)
        b, s, t = action_sequence.shape[:3]
        act, future = torch.split(action_sequence, [history, t - history], dim=2)
        info["action"] = act
        initial = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        emb = (
            self.encode(initial, force_noise)["emb"]
            .unsqueeze(1)
            .expand(b, s, -1, -1, -1)
        )
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act, "b s ... -> (b s) ...")
        future = rearrange(future, "b s ... -> (b s) ...")
        means = []
        for step in range(t - history + 1):
            act_emb = self.action_encoder(act)
            prior = self.predict(emb[:, -history_size:], act_emb[:, -history_size:])
            mu = prior["mu"][:, -1:]
            pred = mu
            if step < t - history:
                eps = torch.randn(
                    mu.shape,
                    device=mu.device,
                    dtype=mu.dtype,
                    generator=self.rollout_prior_generator,
                )
                pred = mu + prior["sigma"][:, -1:] * eps
            emb = torch.cat([emb, pred], dim=1)
            means.append(mu)
            if step < t - history:
                act = torch.cat([act, future[:, step : step + 1]], dim=1)
        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=b, s=s)
        info["predicted_mu_emb"] = rearrange(
            torch.cat([emb[:, :1], *means], dim=1), "(b s) ... -> b s ...", b=b, s=s
        )
        return info

    def get_cost(self, info_dict, action_candidates):
        device = next(self.parameters()).device
        work = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in info_dict.items()
        }
        goal = {k: v[:, 0] for k, v in work.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        goal.pop("action", None)
        goal_emb = self.encode(goal)["emb"]
        pred = self.rollout(work, action_candidates)["predicted_emb"]
        while goal_emb.ndim < pred.ndim:
            goal_emb = goal_emb.unsqueeze(1)
        target = (
            goal_emb.select(-3, goal_emb.size(-3) - 1).unsqueeze(-3).expand_as(pred)
        )
        return F.mse_loss(
            pred[:, :, -1:], target[:, :, -1:].detach(), reduction="none"
        ).sum(dim=tuple(range(2, pred.ndim)))
