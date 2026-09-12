"""Predictor-only checkpoint contract, with read compatibility for old dual files."""
from pathlib import Path
import torch

SCHEMA_VERSION = "frozen-boxing-predictor-reward-head-v1"
LEGACY_SCHEMA = "frozen-boxing-world-model-dual-reward-heads-v1"


def predictor_head(model):
    head = getattr(getattr(model, "predictor", None), "auxiliary_head", None)
    if head is None:
        raise ValueError("Expected predictor.auxiliary_head on the old Boxing architecture")
    return head


def reset_predictor_head(model):
    head = predictor_head(model)
    for module in head.modules():
        reset = getattr(module, "reset_parameters", None)
        if callable(reset):
            reset()
    return head


def validate_payload(payload, expected_model, expected_world_model_sha256):
    if payload.get("schema_version") not in (SCHEMA_VERSION, LEGACY_SCHEMA):
        raise ValueError("Unsupported predictor-head checkpoint schema")
    if payload.get("model_name") != expected_model:
        raise ValueError("Predictor head belongs to a different model")
    if payload.get("world_model_checkpoint_sha256") != expected_world_model_sha256:
        raise ValueError("Predictor head belongs to a different world-model checkpoint")
    if "predictor_head_state_dict" not in payload:
        raise ValueError("Predictor head weights are missing")


def load_predictor_head(path, *, model, expected_model, expected_world_model_sha256):
    payload = torch.load(Path(path).expanduser().resolve(), map_location="cpu", weights_only=False)
    validate_payload(payload, expected_model, expected_world_model_sha256)
    # Never attach, load, optimize or use an encoder reward probe in this workflow.
    predictor_head(model).load_state_dict(payload["predictor_head_state_dict"], strict=True)
    return payload
