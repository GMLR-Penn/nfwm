"""Portable supplied-data pipeline: WM -> predictor head -> BC -> imagination RL.

Each stage runs in a separate process, releasing its model and data workers.
No PPO training, collection, data rewriting, GPU scheduling or remote writes.
"""
import argparse
import yaml
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from boxing.export_release import sha as sha256

MODELS = ("nfwm", "lewm", "smwm")
HERE = Path(__file__).resolve().parent


def read(path):
    return yaml.safe_load(Path(path).read_text())


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def choose_bc(candidates, rule):
    """Fixed 30K budget, sampled DEV every 1K, independent per-model selection."""
    if any(not rows for rows in candidates.values()):
        raise ValueError("Missing BC candidates")
    return {m: min(rows, key=lambda row: (-row["dev_mean_return"], row["update"]))
            for m, rows in candidates.items()}


def command_identity(command):
    """Ignore recovery flags, including the WM trainer's checkpoint argument."""
    identity, index = [], 0
    while index < len(command):
        if command[index] == "--resume":
            index += 1
            if index < len(command) and not command[index].startswith("--"):
                index += 1
        else:
            identity.append(command[index])
            index += 1
    return identity


def policy_command(config, model, world, train, output, updates, *, bc=False, reference=None,
                   heads=None, calibration=None, resume=False, checkpoint_every=1000):
    p = config["policy"]
    cmd = [sys.executable, str(HERE / "train_policy.py"), "--model", model,
           "--checkpoint", str(world), "--dataset", str(train), "--output-dir", str(output),
           "--training-mode", "bc_only" if bc else "actor_critic", "--reward-head", "predictor",
           "--updates", str(updates), "--seed", str(config["bc"]["seed"] if bc else p["seed"]),
           "--nfwm-encode-noise" if model == "nfwm" else "--no-nfwm-encode-noise",
           "--imagined-policy-input", "mu" if model == "nfwm" and not bc else "sample",
           "--batch-size", str(p["batch_size"]), "--episodes-per-batch", str(p["episodes_per_batch"]),
           "--context-size", str(p["context_size"]), "--horizon", str(p["horizon"]),
           "--learning-rate", str(p["learning_rate"]), "--weight-decay", str(p["weight_decay"]),
           "--gamma", str(p["gamma"]), "--lambda-return", str(p["lambda_return"]),
           "--entropy-coefficient", "0" if bc else str(p["entropy_coefficient"]),
           "--value-coefficient", "0" if bc else str(p["value_coefficient"]),
           "--advantage-normalization", p["advantage_normalization"],
           "--behavior-cloning-coefficient", str(config["bc"]["coefficient"]) if bc else "0",
           "--action-prior-kl-coefficient", "0", "--max-grad-norm", str(p["max_grad_norm"]),
           "--checkpoint-every", str(checkpoint_every), "--log-every", "10"]
    for key, value in config["actor_critic"].items():
        cmd += ["--" + key.replace("_", "-"), str(value)]
    if bc:
        cmd += ["--scratch-bc-run-id", str(Path(output).resolve())]
    else:
        if not all(x is not None for x in (reference, heads, calibration)):
            raise ValueError("RL requires BC initialization, predictor reward and audited calibration")
        cmd += ["--initialize-from-bc", str(reference), "--bc-reference-checkpoint", str(reference),
                "--bc-reference-kl-coefficient", str(p["bc_reference_kl_coefficient"]),
                "--critic-warmup-updates", str(p["critic_warmup_updates"]),
                "--auxiliary-head-checkpoint", str(heads), "--termination-calibration", str(calibration)]
    if resume:
        cmd.append("--resume")
    return cmd


def evaluation_command(config, model, world, actor, output, split):
    e = config["evaluation"]
    if split not in ("dev", "heldout"):
        raise ValueError("Unknown evaluation split")
    return [sys.executable, str(HERE / "evaluate_policy.py"), "--model", model,
            "--world-model-checkpoint", str(world), "--actor-checkpoint", str(actor),
            "--output-dir", str(output), "--num-episodes", str(e[split + "_episodes"]),
            "--seed-start", str(e[split + "_seed_start"]), "--policy-seed", str(e["policy_seed"]),
            "--episode-batch-size", str(e["episode_batch_size"]), "--policy", e["policy"],
            "--bootstrap-samples", str(e["bootstrap_samples"]),
            "--rom-opponent-noise-epsilon", str(e["opponent_noise_epsilon"])]


class Pipeline:
    def __init__(self, args):
        self.args, self.config, self.out = args, read(args.protocol), args.output_dir.resolve()
        self.worlds = {}
        self.models = tuple(args.models)
        self.env = os.environ | {"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        p = self.config["policy"]
        if (p["actor_updates"] <= 0 or p["dev_every_actor_updates"] <= 0
                or p["actor_updates"] % p["dev_every_actor_updates"]
                or p["critic_warmup_updates"] < 0):
            raise ValueError("Actor budget must be positive and divisible by the DEV interval; warmup must be nonnegative")
        e = self.config["evaluation"]
        dev = set(range(e["dev_seed_start"], e["dev_seed_start"] + e["dev_episodes"]))
        test = set(range(e["heldout_seed_start"], e["heldout_seed_start"] + e["heldout_episodes"]))
        if dev & test:
            raise ValueError("DEV and heldout environment seeds must be disjoint")
        if args.world_model_checkpoints:
            self.worlds = {m: str(Path(p).expanduser().resolve())
                           for m, p in read(args.world_model_checkpoints).items()}
            if set(self.worlds) != set(self.models):
                raise ValueError("Supply one world-model checkpoint for each requested model")
            saved = self.out / "world_models.json"
            if saved.exists() and any(self.worlds.get(m) != p for m, p in read(saved).items()):
                raise ValueError("Cannot change frozen world models within an existing run")
        elif (self.out / "world_models.json").exists():
            self.worlds = read(self.out / "world_models.json")

    def stage(self, label, command, env=None):
        receipt = self.out / "stages" / (label + ".json")
        # --resume is recovery bookkeeping, not a new scientific configuration.
        identity = command_identity(command)
        if receipt.exists():
            prior = read(receipt)
            if command_identity(prior["command"]) != identity:
                raise ValueError("Existing stage command changed: " + label)
            if prior.get("exit_code") == 0:
                return
        log = self.out / "logs" / (label + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        write(receipt, {"command": command, "started_at": time.time()})
        write(self.out / "status.json", {"stage": label, "status": "running", "log": str(log)})
        print("START " + label, flush=True)
        with log.open("a") as handle:
            result = subprocess.run(command, cwd=ROOT, env=env or self.env, stdout=handle, stderr=subprocess.STDOUT)
        write(receipt, read(receipt) | {"exit_code": result.returncode, "finished_at": time.time()})
        if result.returncode:
            raise RuntimeError(f"Stage {label} failed; inspect {log}. No downstream work started.")
        print("DONE " + label, flush=True)

    def audit_inputs(self):
        import h5py
        manifest = read(ROOT / "configs/boxing/dataset.json")
        checks = {}
        for split, path in (("train", self.args.train_dataset), ("test", self.args.validation_dataset)):
            path = path.resolve()
            digest = sha256(path)
            if digest != manifest["splits"][split]["sha256"]:
                raise ValueError("Dataset does not match the unchanged pinned stochastic Boxing release: " + split)
            with h5py.File(path, "r") as f:
                checks[split] = {"path": str(path), "sha256": digest, "episodes": len(f["episodes"]),
                                 "transitions": sum(len(ep["actions"]) for ep in f["episodes"].values())}
        lock = {"protocol": self.config, "datasets": checks}
        path = self.out / "experiment.json"
        if path.exists() and read(path) != lock:
            raise ValueError("This output directory belongs to different settings/data; use a fresh directory")
        write(path, lock)
        if self.worlds:
            for checkpoint in self.worlds.values():
                if not Path(checkpoint).is_file():
                    raise FileNotFoundError(checkpoint)
            # Persist supplied checkpoints even when starting at --stage heads.
            write(self.out / "world_models.json", self.worlds)

    def wm(self):
        for model in self.models:
            if model in self.worlds:
                if not Path(self.worlds[model]).is_file():
                    raise FileNotFoundError(self.worlds[model])
                continue
            dest = self.out / "world_models" / model
            cmd = [sys.executable, "-m", "world_models", "train", "--task", "boxing", "--model", model,
                   "--data-root", str(self.args.data_root.resolve()), "--output", str(dest)]
            if self.args.wm_config:
                if len(self.models) != 1:
                    raise ValueError("A custom WM config requires one model")
                cmd += ["--config", str(self.args.wm_config.resolve())]
            resume = dest / "resume/last.ckpt"
            if resume.exists():
                cmd += ["--resume", str(resume)]
            self.stage(model + "_wm", cmd)
            found = [dest / f"epoch_{self.config['world_model']['epochs']:03d}.pt"]
            if not found[0].is_file():
                raise FileNotFoundError(found[0])
            self.worlds[model] = str(found[0].resolve())
            write(self.out / "world_models.json", self.worlds)
        write(self.out / "world_models.json", self.worlds)

    def heads(self):
        p = self.config["reward_head"]
        for model in self.models:
            dest = self.out / "reward_heads" / model
            cmd = [sys.executable, str(HERE / "train_reward_head.py"), "--model", model,
                   "--world-model-checkpoint", self.worlds[model], "--train-dataset", str(self.args.train_dataset.resolve()),
                   "--val-dataset", str(self.args.validation_dataset.resolve()), "--output-dir", str(dest),
                   "--device", self.args.device, "--nfwm-noisy-frame-probability", "1" if model == "nfwm" else "0"]
            for key in ("epochs", "batch_size", "seed", "learning_rate", "weight_decay", "termination_pos_weight", "validation_partition_seed"):
                cmd += ["--" + key.replace("_", "-"), str(p[key])]
            if (dest / "checkpoints/last.pt").exists():
                cmd.append("--resume")
            self.stage(model + "_reward_training", cmd)
            self.stage(model + "_reward_selection", [sys.executable, str(HERE / "select_reward_head.py"),
                       "--model", model, "--world-model-checkpoint", self.worlds[model], "--head-run", str(dest),
                       "--validation-dataset", str(self.args.validation_dataset.resolve()), "--epochs", str(p["epochs"]),
                       "--device", self.args.device])

    def evaluate(self, model, checkpoint, directory, split, label):
        cmd = evaluation_command(self.config, model, self.worlds[model], checkpoint, directory, split)
        cmd += ["--device", self.args.device]
        if self.args.rom_path:
            cmd += ["--rom-opponent-rom-path", str(self.args.rom_path.resolve())]
        self.stage(label, cmd)
        result = read(directory / "results.json")["selected"]
        if result["actor_checkpoint_sha256"] != sha256(checkpoint):
            raise ValueError("Evaluation checkpoint changed after the recorded evaluation")
        return result

    def bc(self):
        candidates = {}
        for model in self.models:
            dest = self.out / "bc" / model / "training"
            plan = self.config["bc"]["plans"][model]
            cmd = policy_command(self.config, model, self.worlds[model], self.args.train_dataset.resolve(), dest,
                                 plan["updates"], bc=True, checkpoint_every=plan["checkpoint_every"],
                                 resume=(dest / "checkpoints/last.pt").exists())
            self.stage(model + "_bc", cmd + ["--device", self.args.device])
            candidates[model] = []
            for update in plan["candidate_updates"]:
                cp = dest / f"checkpoints/actor_critic_update_{update:06d}.pt"
                result = self.evaluate(model, cp, self.out / "bc" / model / "dev" / str(update), "dev",
                                       f"{model}_bc_dev_{update}")
                candidates[model].append({"update": update, "checkpoint": str(cp),
                                           "sha256": sha256(cp), "dev_mean_return": result["mean_return"]})
        write(self.out / "bc_candidates.json", candidates)
        chosen = choose_bc(candidates, self.config["bc"]["selection"])
        lock = self.out / "bc_selection.json"
        selection = {"selected": chosen, "heldout_used_for_selection": False, "rule": self.config["bc"]["selection"]}
        if lock.exists() and read(lock) != selection:
            raise ValueError("BC selection already locked to different checkpoints")
        write(lock, selection)

    def rl(self):
        selection = read(self.out / "bc_selection.json")["selected"]
        p = self.config["policy"]
        for model in self.models:
            reference = selection[model]
            if sha256(reference["checkpoint"]) != reference["sha256"]:
                raise ValueError("Selected BC weights changed")
            dest = self.out / "policies" / model
            head_dir = self.out / "reward_heads" / model / "selection"
            if not (head_dir / "COMPLETE").exists():
                raise ValueError("Predictor head calibration audit has not passed")
            history = [{"actor_updates": 0, "checkpoint": reference["checkpoint"],
                        "dev_mean_return": reference["dev_mean_return"]}]
            for actor_updates in range(p["dev_every_actor_updates"], p["actor_updates"] + 1, p["dev_every_actor_updates"]):
                internal = actor_updates + p["critic_warmup_updates"]
                cmd = policy_command(self.config, model, self.worlds[model], self.args.train_dataset.resolve(),
                                     dest / "training", internal, reference=reference["checkpoint"],
                                     heads=head_dir / "selected.pt", calibration=head_dir / "termination_calibration.json",
                                     resume=(dest / "training/checkpoints/last.pt").exists())
                self.stage(f"{model}_rl_{actor_updates}", cmd + ["--device", self.args.device])
                cp = dest / f"training/checkpoints/actor_critic_update_{internal:06d}.pt"
                result = self.evaluate(model, cp, dest / "dev" / str(actor_updates), "dev", f"{model}_rl_dev_{actor_updates}")
                history.append({"actor_updates": actor_updates, "checkpoint": str(cp), "dev_mean_return": result["mean_return"]})
                write(dest / "selection_history.json", history)

    def eval(self):
        chosen = read(self.out / "bc_selection.json")["selected"]
        for model in self.models:
            dest = self.out / "policies" / model
            history = read(dest / "selection_history.json")
            if history[-1]["actor_updates"] != self.config["policy"]["actor_updates"]:
                raise ValueError("Policy has not reached the fixed actor-update budget")
            # Resolve selected and last checkpoints BEFORE reading any held-out returns.
            best = min(history, key=lambda r: (-r["dev_mean_return"], r["actor_updates"]))
            last = history[-1]
            bc_result = self.evaluate(model, Path(chosen[model]["checkpoint"]), dest / "heldout/bc", "heldout", model + "_test_bc")
            last_result = self.evaluate(model, Path(last["checkpoint"]), dest / "heldout/last", "heldout", model + "_test_last")
            if best["actor_updates"] == 0:
                best_result = bc_result
            elif best["actor_updates"] == last["actor_updates"]:
                best_result = last_result
            else:
                best_result = self.evaluate(model, Path(best["checkpoint"]), dest / "heldout/dev_selected", "heldout", model + "_test_selected")
            write(dest / "result.json", {"model": model, "head": "predictor", "primary": "last",
                  "last": last, "best": best, "heldout_bc": bc_result,
                  "heldout_last": last_result, "heldout_best": best_result,
                  "dev_selected_is_bc": best["actor_updates"] == 0, "heldout_used_for_selection": False,
                  "training_seeds": [self.config["policy"]["seed"]]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/boxing/pipeline.yaml")
    parser.add_argument("--world-model-checkpoints", type=Path, help="Optional JSON mapping nfwm/lewm/smwm to frozen final checkpoints")
    parser.add_argument("--stage", choices=("all", "wm", "heads", "bc", "rl", "eval"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rom-path", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the protocol and stages without training or creating files")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--wm-config", type=Path)
    args = parser.parse_args()
    pipeline = Pipeline(args)
    if args.dry_run:
        print(json.dumps({"stages": ["wm", "heads", "bc", "rl", "eval"], "protocol": pipeline.config,
                          "world_model_reuse": pipeline.worlds, "output": str(pipeline.out)}, indent=2))
        return
    pipeline.audit_inputs()
    stages = ("wm", "heads", "bc", "rl", "eval") if args.stage == "all" else (args.stage,)
    try:
        for stage in stages:
            if stage != "wm" and set(pipeline.worlds) != set(pipeline.models):
                raise ValueError("Run the WM stage or supply --world-model-checkpoints for the requested models")
            getattr(pipeline, stage)()
        write(pipeline.out / "status.json", {"status": "complete", "completed_stages": stages})
    except BaseException as exc:
        write(pipeline.out / "status.json", {"status": "failed", "error": str(exc), "stage": stage})
        raise


if __name__ == "__main__":
    main()
