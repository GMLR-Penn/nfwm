"""CPU contracts for the predictor-only reproduction path; no ROM/GPU required."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from actor_critic.latent_actor_critic import LatentActorCritic
from boxing.stochastic.bc_reference import conditional_kl, set_critic_warmup
from boxing.stochastic.reward_heads import SCHEMA_VERSION, load_predictor_head, reset_predictor_head
from boxing.stochastic.run_pipeline import Pipeline, choose_bc, evaluation_command, policy_command
from boxing.stochastic.select_reward_head import DEFAULT_GATE, cross_fit_gate, ranked_candidates
from boxing.stochastic.termination_calibration import load_calibration
from boxing.stochastic.train_reward_head import losses_for_predictions, predict_heads
from boxing.stochastic.train_policy import FrozenWorldModel


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 2)

    def forward(self, z):
        y = self.net(z.detach())
        return {"reward": y[..., 0], "termination_logit": y[..., 1]}


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.auxiliary_head = Probe()

    def forward(self, z, action):
        return self.auxiliary_head(self.backbone(z + action))


def test_predictor_training_only_updates_output_head(tmp_path):
    model = nn.Module()
    model.predictor = Predictor()
    model.encoder_auxiliary_head = Probe()
    model.eval().requires_grad_(False)
    before = copy.deepcopy(model.state_dict())
    head = reset_predictor_head(model)
    head.requires_grad_(True)
    pred = predict_heads("nfwm", model, torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    assert set(pred) == {"predictor"}
    loss = losses_for_predictions(pred, torch.zeros(2, 3), torch.zeros(2, 3), 1000)["total"]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    loss.backward()
    optimizer.step()
    for name, value in model.state_dict().items():
        if not name.startswith("predictor.auxiliary_head."):
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(p.grad is None for p in model.predictor.backbone.parameters())
    path = tmp_path / "heads.pt"
    torch.save({"schema_version": SCHEMA_VERSION, "model_name": "nfwm",
                "world_model_checkpoint_sha256": "world", "predictor_head_state_dict": head.state_dict()}, path)
    load_predictor_head(path, model=model, expected_model="nfwm", expected_world_model_sha256="world")
    with pytest.raises(ValueError, match="different world"):
        load_predictor_head(path, model=model, expected_model="nfwm", expected_world_model_sha256="other")


def test_reward_ranking_ignores_termination_loss():
    rows = [{"epoch": 1, "world_model_gradients": 0, "natural_predictor_reward_smooth_l1": 0.2,
             "terminal_focused_predictor_termination_bce": 0.00001},
            {"epoch": 2, "world_model_gradients": 0, "natural_predictor_reward_smooth_l1": 0.1,
             "terminal_focused_predictor_termination_bce": 1000}]
    assert ranked_candidates(rows, 2)[0]["epoch"] == 2
    with pytest.raises(ValueError):
        ranked_candidates(rows[:1], 2)


def test_cross_fit_termination_gate_has_disjoint_episodes():
    ids = np.repeat(["a", "b", "c", "d"], 100)
    targets = torch.tensor([0.0] * 99 + [1.0]).repeat(4)
    logits = targets * 8 - 3
    rule = DEFAULT_GATE | {"minimum_positives_per_fold": 2}
    good = cross_fit_gate(logits, targets, ids, [{"a", "b"}, {"c", "d"}], 1000, rule)
    assert good["passed"]
    bad = logits.clone()
    bad[0] = float("nan")
    assert not cross_fit_gate(bad, targets, ids, [{"a", "b"}, {"c", "d"}], 1000, rule)["passed"]
    with pytest.raises(ValueError, match="partition"):
        cross_fit_gate(logits, targets, ids, [{"a", "b"}, {"b", "c", "d"}], 1000, rule)


def test_matching_bc_does_not_read_heldout():
    rule = {"minimum_return": 10, "maximum_return": 14, "max_model_gap": 3, "target_return": 12}
    rows = {m: [{"update": 100, "dev_mean_return": value, "heldout_return": -999}]
            for m, value in [("nfwm", 11.07), ("lewm", 12.63), ("smwm", 12.2)]}
    selected = choose_bc(rows, rule)
    assert selected["nfwm"]["dev_mean_return"] == 11.07
    rows["lewm"][0]["dev_mean_return"] = 45
    with pytest.raises(ValueError, match="No BC triple"):
        choose_bc(rows, rule)


def test_protocol_commands_separate_bc_and_rl(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / "stochastic/protocol.json").read_text())
    bc = policy_command(cfg, "nfwm", "world", "train", tmp_path, 10000, bc=True)
    rl = policy_command(cfg, "nfwm", "world", "train", tmp_path, 21000,
                        reference="bc", heads="head", calibration="cal")
    assert "--initialize-from-bc" not in bc and "--scratch-bc-run-id" in bc
    assert rl[rl.index("--behavior-cloning-coefficient") + 1] == "0"
    assert rl[rl.index("--bc-reference-kl-coefficient") + 1] == "0.1"
    assert rl[rl.index("--imagined-policy-input") + 1] == "mu"
    assert rl[rl.index("--critic-warmup-updates") + 1] == "1000"
    for split, seed, count in [("dev", "13010001", "30"), ("heldout", "13020001", "50")]:
        cmd = evaluation_command(cfg, "nfwm", "world", "actor", tmp_path, split)
        assert cmd[cmd.index("--seed-start") + 1] == seed
        assert cmd[cmd.index("--num-episodes") + 1] == count


def test_pipeline_rejects_changed_worlds_and_incomplete_budget(tmp_path):
    protocol = tmp_path / "protocol.json"
    cfg = json.loads((Path(__file__).parents[1] / "stochastic/protocol.json").read_text())
    protocol.write_text(json.dumps(cfg))
    worlds = {m: str(tmp_path / f"{m}.pt") for m in ("nfwm", "lewm", "smwm")}
    provided = tmp_path / "provided_worlds.json"
    provided.write_text(json.dumps(worlds))
    args = SimpleNamespace(protocol=protocol, output_dir=tmp_path, world_model_checkpoints=provided)
    assert Pipeline(args).worlds == worlds
    (tmp_path / "world_models.json").write_text(json.dumps(worlds | {"nfwm": "different.pt"}))
    with pytest.raises(ValueError, match="change frozen"):
        Pipeline(args)
    cfg["policy"]["actor_updates"] = 20500
    protocol.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="divisible"):
        Pipeline(args)


def test_reference_kl_detaches_reference_and_warmup_freezes_actor():
    logits = torch.randn(2, 3, 18, requires_grad=True)
    reference = torch.randn(2, 3, 18, requires_grad=True)
    loss = conditional_kl(logits, reference, torch.ones(2, 3))
    loss.backward()
    assert logits.grad is not None and reference.grad is None
    actor = LatentActorCritic(state_dim=4)
    set_critic_warmup(actor, True)
    assert all(p.requires_grad == name.startswith("critic_head.") for name, p in actor.named_parameters())


def test_mu_policy_input_does_not_replace_sampled_world_state():
    class ToyWorld(nn.Module):
        def action_encoder(self, a):
            return a

        def predict(self, states, actions):
            return {"mu": states + 1, "reward": states[..., 0], "termination_logit": states[..., 0] - 3}

        def _sample_prior(self, pred):
            return pred["mu"] + 0.5, pred["mu"]

    world = FrozenWorldModel("nfwm", ToyWorld(), torch.device("cpu"))
    sample, reward, termination, mu = world.step([torch.zeros(2, 4)], [torch.zeros(2).long()], return_policy_mean=True)
    torch.testing.assert_close(sample, torch.full_like(sample, 1.5))
    torch.testing.assert_close(mu, torch.ones_like(mu))
    assert not sample.requires_grad and not reward.requires_grad


def test_calibration_rejects_wrong_source_or_failed_audit(tmp_path):
    path = tmp_path / "cal.json"
    payload = {"schema_version": "boxing-termination-calibration-v1", "model_name": "nfwm",
               "world_model_checkpoint_sha256": "w", "auxiliary_head_checkpoint_sha256": "h",
               "audit_passed": True, "fit_episodes": ["a"], "audit_episodes": ["b"],
               "heads": {"predictor": {"parameters": {"scale": 1.0, "bias": -6.9}}}}
    path.write_text(json.dumps(payload))
    load_calibration(path, model="nfwm", world_sha256="w", heads_sha256="h")
    with pytest.raises(ValueError, match="different"):
        load_calibration(path, model="nfwm", world_sha256="w", heads_sha256="wrong")
    payload["audit_passed"] = False
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="audit"):
        load_calibration(path, model="nfwm", world_sha256="w", heads_sha256="h")


def test_reward_selection_rejects_bad_termination_then_audits_once(tmp_path, monkeypatch):
    from boxing.stochastic import select_reward_head as s
    from boxing.stochastic.validation_partition import split_episodes
    world = tmp_path / "world.pt"
    world.write_bytes(b"trusted-test-world")
    run = tmp_path / "head_run"
    (run / "checkpoints").mkdir(parents=True)
    names = [f"episode_{i:03d}" for i in range(80)]
    fit, audit = split_episodes(names, 20260908)
    partition = {"seed": 20260908, "selection_episodes": fit, "audit_episodes": audit}
    (run / "config.json").write_text(json.dumps({"validation_partition": partition}))
    (run / "COMPLETE").write_text(json.dumps({"epoch": 2, "model_name": "nfwm",
                                               "world_model_checkpoint_sha256": s.sha256(world)}))
    rows = [{"epoch": e, "world_model_gradients": 0, "natural_predictor_reward_smooth_l1": loss}
            for e, loss in [(1, 0.2), (2, 0.1)]]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = nn.Linear(1, 1)
    monkeypatch.setattr(s, "load_model", lambda *args: (model, {}))
    monkeypatch.setattr(s, "validate_dataset", lambda *args: None)
    monkeypatch.setattr(s, "BoxingDataset", lambda *args, **kwargs: SimpleNamespace(episode_names=names))

    def fake_load(path, **kwargs):
        model.active_epoch = int(path.stem.rsplit("_", 1)[1])
        return {"schema_version": SCHEMA_VERSION, "model_name": "nfwm", "epoch": model.active_epoch,
                "world_model_checkpoint_sha256": s.sha256(world), "validation_partition": partition,
                "predictor_head_state_dict": {}, "args": {"nfwm_noisy_frame_probability": 1.0,
                                                          "termination_pos_weight": 1000}}

    visited = []

    def fake_collect(model_name, model, dataset, selected_names, *args):
        visited.append(list(selected_names))
        targets = torch.tensor([0.] * 19 + [1.]).repeat(len(selected_names))
        logits = targets * 7 - 2
        if model.active_epoch == 2:
            logits[0] = float("nan")
        return {"logits": logits, "targets": targets, "rewards": torch.zeros_like(targets),
                "reward_targets": torch.zeros_like(targets), "episode_ids": np.repeat(selected_names, 20)}

    monkeypatch.setattr(s, "load_predictor_head", fake_load)
    monkeypatch.setattr(s, "collect", fake_collect)
    s.select(SimpleNamespace(head_run=run, epochs=2, model="nfwm", world_model_checkpoint=world,
                             validation_dataset=tmp_path / "test.h5", device="cpu", batch_size=128, num_workers=0))
    result = json.loads((run / "selection/selection.json").read_text())
    assert result["epoch"] == 1
    assert [r["passed"] for r in result["candidate_checks"]] == [False, True]
    assert visited == [fit, fit, audit]
    payload = torch.load(run / "selection/selected.pt", weights_only=False)
    assert "encoder_head_state_dict" not in payload
    assert (run / "selection/COMPLETE").exists()


@pytest.mark.parametrize("model", ["nfwm", "lewm", "smwm"])
def test_predictor_bundle_relocation_and_tamper_rejection(tmp_path, model):
    from boxing.stochastic.checkpoint_bundle import export_bundle, load_bundle, sha256
    world = tmp_path / "wm/checkpoints/world.pt"
    world.parent.mkdir(parents=True)
    torch.save({"weight": torch.zeros(1)}, world)
    config = (world.parent.parent if model == "smwm" else world.parent) / "config.yaml"
    config.write_text("model: {}\n")
    head, bc, actor, cal = [tmp_path / n for n in ("head.pt", "bc.pt", "actor.pt", "cal.json")]
    torch.save({"schema_version": SCHEMA_VERSION, "model_name": model,
                "world_model_checkpoint_sha256": sha256(world), "predictor_head_state_dict": {}}, head)
    cal.write_text(json.dumps({"schema_version": "boxing-termination-calibration-v1", "model_name": model,
        "world_model_checkpoint_sha256": sha256(world), "auxiliary_head_checkpoint_sha256": sha256(head),
        "audit_passed": True, "fit_episodes": ["a"], "audit_episodes": ["b"],
        "heads": {"predictor": {"parameters": {"scale": 1, "bias": -6.9}}}}))
    shared = {"schema_version": "frozen-world-model-latent-actor-critic-v1", "model_name": model,
              "world_model_checkpoint_sha256": sha256(world)}
    torch.save(shared | {"config": {"training_mode": "bc_only"}}, bc)
    torch.save(shared | {"update": 21000, "auxiliary_head_checkpoint_sha256": sha256(head),
        "config": {"training_mode": "actor_critic", "reward_head": "predictor", "critic_warmup_updates": 1000,
                   "bc_reference_sha256": sha256(bc), "termination_calibration_sha256": sha256(cal)}}, actor)
    export_bundle(model, world, head, cal, bc, actor, tmp_path / "bundle")
    (tmp_path / "bundle").rename(tmp_path / "download")
    manifest = load_bundle(tmp_path / "download")
    assert manifest["policy_actor_updates"] == 20000 and set(manifest["policies"]) == {"predictor"}
    (tmp_path / "download" / manifest["policies"]["predictor"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(tmp_path / "download")
