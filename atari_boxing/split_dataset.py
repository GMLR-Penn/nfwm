#!/usr/bin/env python3
"""Create deterministic, physically independent train/test HDF5 datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import tyro

from boxing_dataset.splitting import (
    SPLIT_SCHEMA_VERSION,
    materialize_split,
    split_statistics,
    stratified_episode_split,
    write_manifest,
)
from boxing_dataset.storage import episode_names


@dataclass
class Args:
    source: Path = Path("datasets/boxing_rgb96_seed1.h5")
    train_output: Path = Path("datasets/boxing_rgb96_seed1_train.h5")
    test_output: Path = Path("datasets/boxing_rgb96_seed1_test.h5")
    manifest: Path = Path("datasets/boxing_rgb96_seed1_splits.json")
    test_fraction: float = 0.1
    seed: int = 20260819
    overwrite: bool = False


def main(args: Args) -> None:
    source_path = args.source.resolve()
    train_path = args.train_output.resolve()
    test_path = args.test_output.resolve()
    manifest_path = args.manifest.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if len({source_path, train_path, test_path, manifest_path}) != 4:
        raise ValueError("source, train, test, and manifest paths must all be different")
    for output in (train_path, test_path, manifest_path):
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"output already exists: {output}; pass --overwrite to replace all outputs")

    with h5py.File(source_path, "r") as source:
        all_names = episode_names(source)
        train_names, test_names = stratified_episode_split(source, args.test_fraction, args.seed)
        if set(train_names) & set(test_names):
            raise AssertionError("train/test episode leakage")
        if set(train_names) | set(test_names) != set(all_names):
            raise AssertionError("train/test union does not reproduce the source episodes")

        source_stats = split_statistics(source, all_names)
        planned_train_stats = split_statistics(source, train_names)
        planned_test_stats = split_statistics(source, test_names)
        train_stats = materialize_split(
            source, train_path, train_names, "train", args.seed, args.test_fraction, args.overwrite
        )
        test_stats = materialize_split(
            source, test_path, test_names, "test", args.seed, args.test_fraction, args.overwrite
        )
        assert train_stats == planned_train_stats
        assert test_stats == planned_test_stats

    manifest_data = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "method": "episode-level SHA-256 rank within each checkpoint",
        "seed": args.seed,
        "test_fraction_requested": args.test_fraction,
        "source": {
            "path": str(source_path),
            **source_stats,
        },
        "train": {
            "path": str(train_path),
            **train_stats,
        },
        "test": {
            "path": str(test_path),
            **test_stats,
        },
        "invariants": {
            "episode_level": True,
            "checkpoint_stratified": True,
            "materialized": True,
            "external_links": False,
            "train_test_overlap": 0,
            "union_equals_source": True,
        },
    }
    write_manifest(manifest_path, manifest_data, overwrite=args.overwrite)
    summary = {
        "manifest": str(manifest_path),
        "source_episodes": source_stats["episodes"],
        "source_transitions": source_stats["transitions"],
        "train_episodes": train_stats["episodes"],
        "train_transitions": train_stats["transitions"],
        "test_episodes": test_stats["episodes"],
        "test_transitions": test_stats["transitions"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(tyro.cli(Args))
