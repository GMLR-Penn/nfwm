"""Portable predictor-only inference/training artifacts; inputs must be trusted."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from boxing.checkpoint_bundle import bundle_file, sha256
from boxing.stochastic.reward_heads import validate_payload
from boxing.stochastic.termination_calibration import load_calibration

SCHEMA = "boxing-stochastic-predictor-bundle-v1"


def load_bundle(directory):
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads((directory / "bundle.json").read_text())
    if manifest.get("schema_version") != SCHEMA or manifest.get("model") not in ("nfwm", "lewm", "smwm"):
        raise ValueError("Unsupported predictor-only bundle")
    if set(manifest.get("policies", {})) != {"predictor"}:
        raise ValueError("Expected exactly one predictor policy")
    env = manifest["environment"]
    if env != {"game": "boxing", "variant": "stochastic", "frameskip": 5, "rom_opponent_noise_epsilon": 0.25}:
        raise ValueError("Wrong stochastic environment contract")
    required = [manifest[k] for k in ("world_model_checkpoint", "world_model_config", "reward_heads_checkpoint",
                                      "termination_calibration", "bc_reference_checkpoint")]
    required += list(manifest["policies"].values())
    for name in required:
        if name not in manifest["sha256"]:
            raise ValueError("Unverified bundle artifact")
    for name, digest in manifest["sha256"].items():
        if sha256(bundle_file(directory, name)) != digest:
            raise ValueError("Bundle checksum mismatch: " + name)
    return manifest


def export_bundle(model, world_checkpoint, head_checkpoint, calibration, bc_checkpoint, actor_checkpoint, output):
    inputs = [Path(p).expanduser().resolve() for p in
              (world_checkpoint, head_checkpoint, calibration, bc_checkpoint, actor_checkpoint)]
    world, heads, cal, bc, actor_path = inputs
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory; existing bundles are never overwritten")
    if model not in ("nfwm", "lewm", "smwm"):
        raise ValueError("Unsupported model")
    config = (world.parent.parent if model == "smwm" else world.parent) / "config.yaml"
    world_hash, head_hash = sha256(world), sha256(heads)
    validate_payload(torch.load(heads, map_location="cpu", weights_only=False), model, world_hash)
    load_calibration(cal, model=model, world_sha256=world_hash, heads_sha256=head_hash)
    actor = torch.load(actor_path, map_location="cpu", weights_only=False)
    bc_payload = torch.load(bc, map_location="cpu", weights_only=False)
    for payload in (actor, bc_payload):
        if (payload.get("schema_version") != "frozen-world-model-latent-actor-critic-v1"
                or payload.get("model_name") != model or payload.get("world_model_checkpoint_sha256") != world_hash):
            raise ValueError("Policy/BC and world model mismatch")
    cfg = actor["config"]
    if (cfg.get("reward_head") != "predictor" or cfg.get("training_mode") != "actor_critic"
            or actor.get("auxiliary_head_checkpoint_sha256") != head_hash
            or cfg.get("termination_calibration_sha256") != sha256(cal)
            or cfg.get("bc_reference_sha256") != sha256(bc)
            or bc_payload["config"].get("training_mode") != "bc_only"):
        raise ValueError("Predictor policy reward/calibration/BC references do not match")
    world_name = "world_model/checkpoints/model.ckpt" if model == "smwm" else "world_model/checkpoints/model.pt"
    config_name = "world_model/config.yaml" if model == "smwm" else "world_model/checkpoints/config.yaml"
    entries = {world_name: world, config_name: config, "reward/selected.pt": heads,
               "reward/termination_calibration.json": cal, "bc/reference.pt": bc,
               "policies/predictor.pt": actor_path}
    if not all(p.is_file() for p in entries.values()):
        raise FileNotFoundError("Missing bundle input or adjacent world-model config.yaml")
    for name, path in entries.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    manifest = {"schema_version": SCHEMA, "model": model,
                "world_model_checkpoint": world_name, "world_model_config": config_name,
                "reward_heads_checkpoint": "reward/selected.pt",
                "termination_calibration": "reward/termination_calibration.json",
                "bc_reference_checkpoint": "bc/reference.pt", "policies": {"predictor": "policies/predictor.pt"},
                "policy_internal_update": actor["update"],
                "policy_actor_updates": actor["update"] - cfg.get("critic_warmup_updates", 0),
                "environment": {"game": "boxing", "variant": "stochastic", "frameskip": 5,
                                "rom_opponent_noise_epsilon": 0.25},
                "sha256": {name: sha256(output / name) for name in entries}}
    (output / "bundle.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("nfwm", "lewm", "smwm"))
    for name in ("world-model-checkpoint", "head-checkpoint", "calibration", "bc-checkpoint", "actor-checkpoint", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = export_bundle(args.model, args.world_model_checkpoint, args.head_checkpoint, args.calibration,
                           args.bc_checkpoint, args.actor_checkpoint, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
