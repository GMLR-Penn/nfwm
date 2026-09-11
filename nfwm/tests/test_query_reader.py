"""CPU regression tests for the auxiliary-only query reader."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint import _build_model, load_nfwm
from nfwm import NFWM
from nfwm_query_reader import InverseDynamicsProbe, NFWMQueryReader


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(123)
    yield
    torch.set_num_threads(previous)


def config(variant="query_reader", fixed=False):
    config_dir = Path(__file__).resolve().parents[1] / "config/train"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="nfwm", overrides=[f"model={variant}"])
    cfg.img_size = 16
    cfg.model.encoder.layers_per_block = [1, 1]
    cfg.model.predictor.depth = 2
    cfg.model.predictor.heads = 3
    cfg.model.predictor.mlp_dim = 768
    cfg.model.predictor.dropout = 0.0
    cfg.model.action_encoder.input_dim = 10
    cfg.loss.nfwm.fixed_prior_sigma_eq_1 = fixed
    return cfg


def batch(history=4):
    return {"pixels": torch.rand(2, history, 3, 16, 16),
            "action": torch.randn(2, history, 10)}


@pytest.mark.parametrize("variant", ["nfwm", "query_reader"])
@pytest.mark.parametrize("fixed", [False, True])
def test_hydra_and_strict_checkpoint_roundtrip(tmp_path, variant, fixed):
    cfg = config(variant, fixed)
    model = instantiate(cfg.model)
    assert type(model) is (NFWMQueryReader if variant == "query_reader" else NFWM)
    checkpoint = tmp_path / "weights_epoch_1.pt"
    torch.save({"state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}}, checkpoint)
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    restored = load_nfwm(checkpoint)
    assert type(restored) is type(model)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)


def test_readout_normalizes_each_frame_before_gt_difference():
    model = _build_model(config())
    frames = model.encode(batch(), force_noise=False)["emb"]
    pred, stats = model.inverse_dynamics(frames[:, :-1], frames[:, 1:], return_stats=True)
    q = model.inverse_reader(frames)
    q = torch.nn.functional.layer_norm(q, q.shape[-1:])
    torch.testing.assert_close(stats["q_delta"], q[:, 1:] - q[:, :-1])
    assert pred.shape == (2, 3, 192)
    assert q.shape == (2, 4, 8 * 192)
    assert frames.shape[-2:] == (4, 192)
    assert "encoder.register_tokens" not in model.state_dict()
    assert model.prior_loss_normalizer_dim == model.logdet_loss_normalizer_dim == 4 * 192


def test_inverse_gradient_reaches_flow_but_not_action_target_or_predictor():
    model = _build_model(config()).train()
    encoded = model.encode(batch())
    predicted = model.inverse_dynamics(encoded["emb"][:, :-1], encoded["emb"][:, 1:])
    target = encoded["act_emb"][:, :-1].detach()
    torch.nn.functional.mse_loss(predicted, target).backward()
    for module in (model.encoder, model.inverse_reader, model.inverse_dynamics_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    for module in (model.predictor, model.action_encoder):
        assert all(p.grad is None for p in module.parameters())


@pytest.mark.parametrize("fixed", [False, True])
def test_shared_training_loss_and_optimizer_step(fixed):
    from train import nfwm_forward
    cfg = config(fixed=fixed)
    model = _build_model(cfg).train()
    holder = SimpleNamespace(model=model, log_dict=lambda *args, **kwargs: None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    output = nfwm_forward(holder, batch(), "fit", cfg)
    expected = (output["prior_nll_loss"] + output["logdet_loss"]
                + 0.1 * output["inverse_dynamics_loss"])
    torch.testing.assert_close(output["loss"], expected)
    output["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        validation = nfwm_forward(holder, batch(), "validate", cfg)
    assert torch.isfinite(validation["loss"])


def test_flow_reconstruction_without_query_tokens():
    model = _build_model(config()).eval()
    with torch.no_grad():
        # Exercise a non-identity flow rather than only its identity initialization.
        for name, parameter in model.encoder.named_parameters():
            if "proj_out" in name:
                parameter.add_(0.001 * torch.randn_like(parameter))
        pixels = torch.rand(2, 3, 16, 16)
        latent = model.encoder(pixels)["emb"]
        decoded = model.encoder.reverse(latent)
    torch.testing.assert_close(decoded, pixels, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("history", [1, 3])
def test_rollout_and_cost_do_not_use_reader(history):
    model = _build_model(config()).eval()
    pixels = torch.rand(1, 2, history, 3, 16, 16)
    actions = torch.randn(1, 2, history + 2, 10)
    goal = model.encode({"pixels": torch.rand(1, 1, 3, 16, 16)})["emb"]

    def rollout(final_mean):
        model.rollout_final_mean = final_mean
        model.rollout_prior_generator = torch.Generator().manual_seed(321)
        return model.rollout({"pixels": pixels.clone()}, actions, force_noise=False)

    with torch.no_grad(), patch.object(model.inverse_reader, "forward", side_effect=AssertionError("Reader used during planning")):
        sampled = rollout(False)
        final_mean = rollout(True)
        torch.testing.assert_close(sampled["predicted_emb"][:, :, :-1], final_mean["predicted_emb"][:, :, :-1])
        torch.testing.assert_close(final_mean["predicted_emb"][:, :, -1], final_mean["predicted_mu_emb"][:, :, -1])
        assert not torch.equal(sampled["predicted_emb"][:, :, -1], final_mean["predicted_emb"][:, :, -1])
        sampled["goal_emb"] = goal
        model.planning_token_cost_mode = "all_tokens"
        all_cost = model.criterion(sampled)
        model.planning_token_cost_mode = "patches_only"
        torch.testing.assert_close(model.criterion(sampled), all_cost, rtol=0, atol=0)
        model.planning_token_cost_mode = "registers_only"
        with pytest.raises(ValueError, match="Register-only cost"):
            model.criterion(sampled)


def test_invalid_reader_shape():
    reader = InverseDynamicsProbe(4, 192)
    with pytest.raises(ValueError, match="Expected"):
        reader(torch.zeros(2, 5, 192))
