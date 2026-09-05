"""JEPA with inverse dynamics model."""

import stable_pretraining as spt
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from module import DetachedRewardTerminationHead

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        inverse_model=None,
        encoder_auxiliary_hidden_dim=None,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.inverse_model = inverse_model
        self.encoder_auxiliary_head = (
            DetachedRewardTerminationHead(
                self._projector_output_dim(),
                hidden_dim=int(encoder_auxiliary_hidden_dim),
            )
            if encoder_auxiliary_hidden_dim is not None
            else None
        )
        image_size = getattr(getattr(self.encoder, "config", None), "image_size", None)
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        elif isinstance(image_size, (list, tuple)) and image_size:
            if len(image_size) == 1:
                self.image_size = (int(image_size[0]), int(image_size[0]))
            else:
                self.image_size = (int(image_size[0]), int(image_size[1]))
        else:
            self.image_size = None

        imagenet_stats = spt.data.dataset_stats.ImageNet
        mean = torch.tensor(imagenet_stats["mean"], dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(imagenet_stats["std"], dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("pixel_mean", mean, persistent=False)
        self.register_buffer("pixel_std", std, persistent=False)

    def _projector_output_dim(self):
        for module in reversed(list(self.projector.modules())):
            if isinstance(module, nn.Linear):
                return module.out_features
        config = getattr(self.encoder, "config", None)
        return int(getattr(config, "hidden_size"))

    def predict_encoder_auxiliary(self, current_emb):
        """Predict labels from z[t] alone without updating the encoder."""
        if self.encoder_auxiliary_head is None:
            raise RuntimeError("encoder auxiliary head is not configured")
        return self.encoder_auxiliary_head(current_emb)

    def _preprocess_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.dtype == torch.uint8:
            pixels = pixels.to(dtype=torch.float32).div_(255.0)
        else:
            pixels = pixels.float()

        if self.image_size is not None and tuple(pixels.shape[-2:]) != self.image_size:
            pixels = F.interpolate(
                pixels,
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        return (pixels - self.pixel_mean) / self.pixel_std

    def encode(self, info):
        """Encode observations and actions into embeddings."""
        pixels = info["pixels"]
        b = pixels.size(0)
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        pixels = self._preprocess_pixels(pixels)
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb, return_aux=False):
        """Predict next state embedding."""
        predictor_output = self.predictor(emb, act_emb, return_aux=return_aux)
        if return_aux:
            preds, auxiliary = predictor_output
        else:
            preds = predictor_output
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return (preds, auxiliary) if return_aux else preds

    def predict_action(self, z_t, z_tp1):
        """Predict action from consecutive embeddings using the inverse model."""
        assert self.inverse_model is not None, "No inverse model configured"
        return self.inverse_model(z_t, z_tp1)

    def rollout(self, info, action_sequence):
        """Roll out from one or more frames; past actions are optional."""
        assert "pixels" in info, "pixels not in info_dict"
        B, S, T = action_sequence.shape[:3]
        history_size = int(getattr(self.predictor, "num_frames", 1))

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init.pop("action", None)
        _init = self.encode(_init)
        emb = _init["emb"][:, -history_size:]
        emb = info["emb"] = emb.unsqueeze(1).expand(B, S, -1, -1)
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        action_sequence = torch.nan_to_num(action_sequence, 0.0)
        future_actions = rearrange(action_sequence, "b s ... -> (b s) ...")

        initial_frames = emb.size(1)
        required_past = max(initial_frames - 1, 0)
        if required_past and "action" in info:
            past_actions = torch.nan_to_num(info["action"], 0.0)
            past_actions = past_actions[:, :, -required_past:]
            past_actions = rearrange(past_actions, "b s ... -> (b s) ...")
        else:
            past_actions = future_actions[:, :0]
        actions = torch.cat([past_actions, future_actions], dim=1)

        predicted_rewards = []
        predicted_terminations = []
        for t in range(T):
            context_len = min(history_size, emb.size(1))
            emb_context = emb[:, -context_len:]
            action_end = required_past + t + 1
            act_context = actions[:, action_end - context_len : action_end]
            act_emb = self.action_encoder(act_context)
            pred_emb, auxiliary = self.predict(
                emb_context, act_emb, return_aux=True
            )
            pred_emb = pred_emb[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            predicted_rewards.append(auxiliary["reward"][:, -1:])
            predicted_terminations.append(auxiliary["termination_logit"][:, -1:])

        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_reward"] = rearrange(
            torch.cat(predicted_rewards, dim=1), "(b s) t -> b s t", b=B, s=S
        )
        info["predicted_termination_logit"] = rearrange(
            torch.cat(predicted_terminations, dim=1),
            "(b s) t -> b s t",
            b=B,
            s=S,
        )
        return info

    def criterion(self, info_dict: dict):
        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]
        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))
        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_"):]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)
        cost = self.criterion(info_dict)
        return cost
