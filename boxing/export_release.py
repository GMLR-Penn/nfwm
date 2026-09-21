"""Convert trusted experiment files into portable tensor-only release artifacts.

No model computation is changed. Unused encoder probes and optimizer/RNG states
are omitted. Original hashes remain in provenance; all active cross-references
are updated to the converted files. This is not a training-resume export.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from world_models.loading import build, compatible_state


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def portable(x):
    if isinstance(x, dict):
        return {k: portable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [portable(v) for v in x]
    if isinstance(x, Path) or isinstance(x, str) and x.startswith("/"):
        return "source/" + Path(x).name
    return x


def export(config, world, heads, calibration, policy, output):
    cfg = yaml.safe_load(Path(config).read_text())
    model = cfg["model"]
    paths = dict(world=Path(world), heads=Path(heads), calibration=Path(calibration), policy=Path(policy))
    original = {k: sha(v) for k, v in paths.items()}
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh export directory")
    state = torch.load(paths["world"], map_location="cpu", weights_only=False)
    if "state_dict" in state:
        state = {k.removeprefix("model."): v for k, v in state["state_dict"].items() if k.startswith("model.")}
    removed = [k for k in state if k.startswith("encoder_auxiliary_head.")]
    state = {k: v for k, v in state.items() if k not in removed}
    net = build(cfg)
    state = compatible_state(state, net.state_dict())
    net.load_state_dict(state, strict=True)
    head = torch.load(paths["heads"], map_location="cpu", weights_only=False)
    actor = torch.load(paths["policy"], map_location="cpu", weights_only=False)
    cal = json.loads(paths["calibration"].read_text())
    for obj in (head, actor, cal):
        if obj["model_name"] != model or obj["world_model_checkpoint_sha256"] != original["world"]:
            raise ValueError("Source artifacts belong to different world models")
    if actor["auxiliary_head_checkpoint_sha256"] != original["heads"] or cal["auxiliary_head_checkpoint_sha256"] != original["heads"]:
        raise ValueError("Source reward references differ")
    if not cal["audit_passed"] or actor["config"]["termination_calibration_sha256"] != original["calibration"]:
        raise ValueError("Missing matching audited calibration")
    if actor["config"]["reward_head"] != "predictor" or actor["update"] - actor["config"]["critic_warmup_updates"] != 20000:
        raise ValueError("Release requires final 20K predictor policy")
    if model == "nfwm" and actor["config"]["imagined_policy_input"] != "mu":
        raise ValueError("Release NFWM policy must use conditional means")
    output.mkdir(parents=True)
    torch.save(dict(format_version=1, config=cfg, state_dict=state, statistics={},
        provenance=dict(epoch=50, training_seed=3072, source_sha256=original["world"],
                        omitted_unused_encoder_probe_keys=removed)), output / "epoch_050.pt")
    world_hash = sha(output / "epoch_050.pt")
    head = portable(head)
    head.update(world_model_checkpoint="epoch_050.pt", world_model_checkpoint_sha256=world_hash,
                source_sha256=original["heads"], resumable=False)
    torch.save(head, output / "predictor_head.pt")
    head_hash = sha(output / "predictor_head.pt")
    cal.update(world_model_checkpoint_sha256=world_hash, auxiliary_head_checkpoint_sha256=head_hash,
               source_sha256=original["calibration"])
    (output / "termination_calibration.json").write_text(json.dumps(cal, indent=2, sort_keys=True) + "\n")
    actor = {k: portable(actor[k]) for k in ["schema_version", "update", "model_name", "state_shape",
                                            "actor_critic_state_dict", "config"]}
    actor.update(world_model_checkpoint="epoch_050.pt", world_model_checkpoint_sha256=world_hash,
        auxiliary_head_checkpoint_sha256=head_hash, source_sha256=original["policy"], inference_only=True)
    actor["config"].update(checkpoint="epoch_050.pt", auxiliary_head_checkpoint="predictor_head.pt",
        termination_calibration="termination_calibration.json",
        termination_calibration_sha256=sha(output / "termination_calibration.json"))
    # Preserve BC provenance hashes, but do not ship the BC weights.
    torch.save(actor, output / "policy_020000.pt")
    files = {p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(output.iterdir())}
    manifest = dict(task="boxing", model=model, epoch=50, actor_updates=20000,
        files=files, source_sha256=original, environment=dict(frameskip=5, opponent_noise_epsilon=.5),
        inference_only=True, bc_initialization_included=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "world", "heads", "calibration", "policy", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(export(**vars(p.parse_args())), indent=2))
