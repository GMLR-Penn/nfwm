"""Boxing integration with python -m world_models."""
from pathlib import Path
import subprocess
import sys
import yaml
from world_models.download import checkpoint_entry, verify_file

ROOT = Path(__file__).resolve().parents[1]


def pipeline(args, config):
    cmd = [sys.executable, "-m", "boxing.stochastic.run_pipeline", "--models", args.model,
           "--data-root", str(args.data_root.resolve()), "--train-dataset", str(args.data_root / config["data"]["train"]),
           "--validation-dataset", str(args.data_root / config["data"]["validation"]),
           "--output-dir", str(args.output), "--stage", args.stage]
    if args.pipeline_config:
        cmd += ["--protocol", str(args.pipeline_config)]
    if args.config:
        cmd += ["--wm-config", str(args.config)]
    subprocess.run(cmd, check=True)


def evaluate(args):
    protocol = yaml.safe_load((args.config or ROOT / "configs/boxing/pipeline.yaml").read_text())["evaluation"]
    entry = checkpoint_entry("boxing", args.model)
    world = args.checkpoint or args.data_root / entry["file"]
    policy_entry = next(e for e in entry["companions"] if e["role"] == "policy")
    actor = args.actor_checkpoint or args.data_root / policy_entry["file"]
    if args.checkpoint is None:
        verify_file(world, entry["sha256"])
    if args.actor_checkpoint is None:
        verify_file(actor, policy_entry["sha256"])
    cmd = [sys.executable, "-m", "boxing.stochastic.evaluate_policy", "--model", args.model,
           "--world-model-checkpoint", str(world), "--actor-checkpoint", str(actor),
           "--output-dir", str(args.output), "--device", args.device,
           "--num-episodes", str(protocol["heldout_episodes"]),
           "--seed-start", str(args.seed if args.seed is not None else protocol["heldout_seed_start"]),
           "--policy-seed", str(protocol["policy_seed"]), "--policy", protocol["policy"],
           "--episode-batch-size", str(protocol["episode_batch_size"]),
           "--bootstrap-samples", str(protocol["bootstrap_samples"]),
           "--rom-opponent-noise-epsilon", str(protocol["opponent_noise_epsilon"])]
    subprocess.run(cmd, check=True)
