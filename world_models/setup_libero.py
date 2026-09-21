"""Configure an installed LIBERO source tree without interactive prompts."""

import argparse
from pathlib import Path
import os
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source", type=Path, required=True, help="Root of the LIBERO checkout"
    )
    p.add_argument("--config-dir", type=Path, default=Path.home() / ".libero")
    args = p.parse_args()
    root = args.source.resolve() / "libero/libero"
    if not (root / "assets").is_dir():
        p.error("Expected libero/libero/assets under --source")
    target = args.config_dir.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    config = dict(
        benchmark_root=str(root),
        assets=str(root / "assets"),
        bddl_files=str(root / "bddl_files"),
        init_states=str(root / "init_files"),
        datasets=str(root.parent / "datasets"),
    )
    path = target / "config.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != config:
        p.error(
            f"{path} already contains different settings; use a separate --config-dir"
        )
    path.write_text(yaml.safe_dump(config))
    print(f"LIBERO_CONFIG_PATH={target}")


if __name__ == "__main__":
    main()
