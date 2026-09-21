import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from world_models.loading import build
from world_models.libero_evaluation import pad_actions
from world_models.image_noise import DeterministicGaussianNoise
from world_models.training import losses
from world_models.lewm_module import SIGReg
from world_models.download import verify_file

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def test_presets():
    for task in ["pusht", "cube", "reacher", "tworoom", "teleport", "libero", "boxing"]:
        for model in ["nfwm", "lewm", "smwm"]:
            cfg = yaml.safe_load(
                (ROOT / "configs" / task / f"{model}.yaml").read_text()
            )
            assert cfg["epochs"] == ({"teleport": 150, "libero": 30, "boxing": 50}.get(task, 10))
            assert cfg["loader"]["batch_size"] == 128
            assert cfg["loader"]["num_workers"] == 6
            assert cfg["history_size"] == 3 and cfg["frameskip"] == 5
            assert not Path(cfg["data"]["train"]).is_absolute()


def test_action_tail():
    a = np.ones((7, 7), np.float32)
    padded = pad_actions(a, 5)
    np.testing.assert_array_equal(padded[:7], a)
    np.testing.assert_array_equal(padded[7:, :6], 0.0)
    np.testing.assert_array_equal(padded[7:, -1], 1.0)


def test_content_noise():
    x = torch.zeros(3, 16, 16)
    noise = DeterministicGaussianNoise(0.05, 123)
    assert torch.equal(noise(x), noise(x))
    assert not torch.equal(noise(x), x)


def test_artifact_inventory():
    registry = json.loads((ROOT / "configs/artifacts.json").read_text())
    entries = registry["checkpoints"]
    assert len(entries) == 21
    assert len({(e["task"], e["model"]) for e in entries}) == 21
    assert len(registry["checkpoint_revision"]) == 40
    for entry in entries:
        assert len(entry["sha256"]) == 64
        assert not Path(entry["file"]).is_absolute()
        assert entry["epoch"] == {"teleport": 150, "libero": 30, "boxing": 50}.get(entry["task"], 10)
        if entry["task"] == "boxing":
            assert len(entry["revision"]) == 40
            companions = entry["companions"]
            assert {a["role"] for a in companions} == {"policy", "reward_head", "calibration", "provenance"}
            assert all(len(a["sha256"]) == 64 and not Path(a["file"]).is_absolute() for a in companions)


def test_integrity_failure_is_non_destructive(tmp_path):
    file = tmp_path / "weights.pt"
    file.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_file(file, "0" * 64)
    assert file.read_bytes() == b"not a checkpoint"


def test_terminal_mean():
    cfg = yaml.safe_load((ROOT / "configs/pusht/nfwm.yaml").read_text())
    torch.manual_seed(7)
    net = build(cfg).eval()
    net.rollout_prior_generator = torch.Generator().manual_seed(19)
    actions = torch.randn(1, 2, 2, 10)
    with torch.no_grad():
        result = net.rollout(dict(pixels=torch.rand(1, 2, 1, 3, 96, 96)), actions)
    z, mu = result["predicted_emb"], result["predicted_mu_emb"]
    assert torch.equal(z[:, :, -1], mu[:, :, -1])
    assert not torch.equal(z[:, :, 1], mu[:, :, 1])


@pytest.mark.parametrize("kind", ["nfwm", "lewm", "smwm"])
def test_training_and_planning(kind):
    cfg = yaml.safe_load((ROOT / "configs/pusht" / f"{kind}.yaml").read_text())
    net = build(cfg)
    size = cfg["image_size"]
    batch = dict(pixels=torch.rand(2, 4, 3, size, size), action=torch.randn(2, 4, 10))
    loss = losses(net, copy.deepcopy(batch), cfg, SIGReg())["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    for p in net.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    net.eval()
    actions = torch.randn(1, 2, 2, 10)
    with torch.no_grad():
        info = dict(
            pixels=batch["pixels"][:1, None, :1],
            goal=batch["pixels"][:1, None, -1:],
            action=actions,
        )
        cost = net.get_cost(info, actions)
    assert cost.shape == (1, 2) and torch.isfinite(cost).all()
