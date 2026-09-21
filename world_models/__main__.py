"""Portable entry points for the released experiments."""

import argparse
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="NFWM and baseline reproduction")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["download", "train", "evaluate"]:
        p = commands.add_parser(name)
        p.add_argument(
            "--task",
            choices=["pusht", "cube", "reacher", "tworoom", "teleport", "libero", "boxing"],
            required=True,
        )
        p.add_argument("--model", choices=["nfwm", "lewm", "smwm"], default="nfwm")
        p.add_argument(
            "--data-root",
            type=Path,
            default=Path(os.environ.get("NFWM_DATA_ROOT", "artifacts")),
        )
        if name == "download":
            p.add_argument(
                "--training",
                action="store_true",
                help="Also download training/validation HDF5 files",
            )
        else:
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--config", type=Path)
            if name == "train":
                p.add_argument("--seed", type=int)
                p.add_argument("--resume", type=Path)
                p.add_argument("--stage", choices=["wm", "all", "heads", "bc", "rl", "eval"], default="wm",
                               help="Boxing: run the full pipeline or a stage (default: world model only)")
                p.add_argument("--pipeline-config", type=Path)
            else:
                p.add_argument("--checkpoint", type=Path)
                p.add_argument("--device", default="cuda")
                p.add_argument("--seed", type=int)
                p.add_argument("--actor-checkpoint", type=Path, help="Boxing final policy override")
    args = parser.parse_args()
    if args.command == "download":
        from .download import download

        download(args.task, args.model, args.data_root, args.training)
        return
    import yaml

    if args.command == "train":
        from .training import train

        config = yaml.safe_load(
            (
                args.config or ROOT / "configs" / args.task / f"{args.model}.yaml"
            ).read_text()
        )
        if (config["task"], config["model"]) != (args.task, args.model):
            parser.error("Task/model must match the configuration")
        if args.seed is not None:
            config["seed"] = args.seed
        if args.stage != "wm":
            if args.task != "boxing":
                parser.error("Multi-stage reward/BC/RL training is Boxing-only")
            if args.seed is not None or args.resume is not None:
                parser.error("For a multi-stage run, set seeds in YAML; stage receipts resume automatically")
            from boxing.entrypoints import pipeline
            pipeline(args, config)
            return
        train(config, args.data_root, args.output, args.resume)
        return
    from .loading import load
    from .download import checkpoint_entry, verify_file

    if args.task == "boxing":
        from boxing.entrypoints import evaluate
        evaluate(args)
        return

    entry = checkpoint_entry(args.task, args.model)
    path = args.checkpoint or args.data_root / entry["file"]
    if args.checkpoint is None:
        verify_file(path, entry["sha256"])
    model, bundle = load(path, args.device)
    if (bundle["config"]["task"], bundle["config"]["model"]) != (args.task, args.model):
        parser.error("Checkpoint task/model does not match the request")
    kind = "libero" if args.task == "libero" else "cem"
    protocol = yaml.safe_load(
        (args.config or ROOT / "configs/planning" / f"{kind}.yaml").read_text()
    )
    if args.seed is not None:
        protocol["seed"] = args.seed
    if args.task == "libero":
        from .libero_evaluation import evaluate

        evaluate(
            model,
            bundle,
            args.data_root,
            protocol,
            args.device,
            args.output,
        )
    else:
        from .evaluation import evaluate

        tasks = yaml.safe_load((ROOT / "configs/planning/tasks.yaml").read_text())
        evaluate(
            model, bundle, args.data_root, protocol, tasks, args.device, args.output
        )


if __name__ == "__main__":
    main()
