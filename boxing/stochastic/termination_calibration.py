"""Validated probability readout for cost-weighted termination classifiers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

SCHEMA = "boxing-termination-calibration-v1"


def probability_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    logits, targets = logits.double().flatten(), targets.double().flatten()
    probability = logits.sigmoid()
    return {
        "count": targets.numel(), "positives": int(targets.sum()),
        "prevalence": float(targets.mean()),
        "probability_mean": float(probability.mean()),
        "nll": float(F.binary_cross_entropy_with_logits(logits, targets)),
        "brier": float((probability - targets).square().mean()),
        "recall_at_half": float((probability[targets.bool()] >= .5).double().mean()) if targets.any() else None,
    }


def fit_platt(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float) -> dict:
    """Fit a monotone affine logit mapping on naturally sampled transitions.

    The analytic cost-weight correction initializes the fit; it is NOT assumed
    to be calibrated. Validation must use separate episodes, never training loss.
    """
    x, y = logits.detach().double().flatten(), targets.detach().double().flatten()
    if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid calibration samples")
    if not ((y == 0) | (y == 1)).all() or y.sum() < 2 or (1-y).sum() < 2:
        raise ValueError("Calibration needs both binary classes")
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("Invalid positive class weight")
    log_scale = torch.zeros((), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(-math.log(pos_weight), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_scale, bias], max_iter=100, line_search_fn="strong_wolfe", tolerance_grad=1e-10)

    def closure():
        optimizer.zero_grad()
        prediction = log_scale.clamp(-4, 4).exp() * x + bias
        loss = F.binary_cross_entropy_with_logits(prediction, y)
        loss = loss + 1e-6 * (log_scale.square() + (bias + math.log(pos_weight)).square())
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"scale": float(log_scale.detach().clamp(-4, 4).exp()), "bias": float(bias.detach())}


def calibrated_logits(logits: torch.Tensor, parameters: dict) -> torch.Tensor:
    return logits.float() * parameters["scale"] + parameters["bias"]


def load_calibration(path: Path, *, model: str, world_sha256: str, heads_sha256: str) -> dict:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported termination calibration schema")
    expected = {"model_name": model, "world_model_checkpoint_sha256": world_sha256,
                "auxiliary_head_checkpoint_sha256": heads_sha256}
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("Calibration belongs to different model/head weights")
    if payload.get("audit_passed") is not True:
        raise ValueError("Termination calibration did not pass independent audit")
    fit_ids, audit_ids = set(payload["fit_episodes"]), set(payload["audit_episodes"])
    if not fit_ids or not audit_ids or fit_ids & audit_ids:
        raise ValueError("Calibration fit/audit episodes must be nonempty and disjoint")
    for name in ("predictor",):
        params = payload["heads"][name]["parameters"]
        if not all(math.isfinite(params[k]) for k in ("scale", "bias")) or params["scale"] <= 0:
            raise ValueError("Invalid monotone calibration parameters")
    return payload
