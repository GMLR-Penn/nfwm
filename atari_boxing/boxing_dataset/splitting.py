"""Deterministic episode-level splitting and physical HDF5 materialization."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import h5py

from .storage import episode_names

SPLIT_SCHEMA_VERSION = "boxing-episode-split-v1"


def _rank(seed: int, checkpoint_id: int, episode_id: int) -> bytes:
    value = f"{seed}:{checkpoint_id}:{episode_id}".encode("ascii")
    return hashlib.sha256(value).digest()


def stratified_episode_split(
    h5: h5py.File,
    test_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Split complete episodes within each checkpoint using a stable hash rank."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be strictly between 0 and 1")

    by_checkpoint: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for name in episode_names(h5):
        group = h5["episodes"][name]
        by_checkpoint[int(group.attrs["checkpoint_id"])].append(
            (name, int(group.attrs["episode_id"]))
        )

    if not by_checkpoint:
        raise ValueError("source dataset has no complete episodes")

    train: list[str] = []
    test: list[str] = []
    for checkpoint_id, entries in sorted(by_checkpoint.items()):
        if len(entries) < 2:
            raise ValueError(
                f"checkpoint {checkpoint_id} has only {len(entries)} episode(s); "
                "at least two are required for a leakage-free train/test split"
            )
        ranked = sorted(
            entries,
            key=lambda item: (_rank(seed, checkpoint_id, item[1]), item[0]),
        )
        test_count = int(len(entries) * test_fraction + 0.5)
        test_count = max(1, min(len(entries) - 1, test_count))
        test_names = {name for name, _ in ranked[:test_count]}
        for name, _ in sorted(entries):
            (test if name in test_names else train).append(name)

    return sorted(train), sorted(test)


def split_statistics(h5: h5py.File, names: Iterable[str]) -> dict[str, Any]:
    selected = sorted(names)
    per_checkpoint: dict[int, dict[str, int]] = defaultdict(
        lambda: {"episodes": 0, "transitions": 0}
    )
    total_transitions = 0
    episode_ids: list[int] = []
    for name in selected:
        group = h5["episodes"][name]
        checkpoint_id = int(group.attrs["checkpoint_id"])
        episode_length = int(group.attrs["episode_length"])
        per_checkpoint[checkpoint_id]["episodes"] += 1
        per_checkpoint[checkpoint_id]["transitions"] += episode_length
        total_transitions += episode_length
        episode_ids.append(int(group.attrs["episode_id"]))
    return {
        "episodes": len(selected),
        "transitions": total_transitions,
        "episode_keys": selected,
        "episode_ids": episode_ids,
        "per_checkpoint": {
            str(key): value for key, value in sorted(per_checkpoint.items())
        },
    }


def materialize_split(
    source: h5py.File,
    output: str | Path,
    names: Iterable[str],
    split_name: str,
    seed: int,
    test_fraction: float,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy selected episode objects into a standalone HDF5 file atomically."""
    output = Path(output).resolve()
    selected = sorted(names)
    stats = split_statistics(source, selected)
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output}; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    try:
        with h5py.File(temporary, "w", libver="latest") as destination:
            for key, value in source.attrs.items():
                destination.attrs[key] = value
            destination.attrs.update(
                split_schema_version=SPLIT_SCHEMA_VERSION,
                split=split_name,
                split_seed=seed,
                split_test_fraction=test_fraction,
                source_dataset=Path(source.filename).name,
                materialized=True,
                total_episodes=stats["episodes"],
                total_transitions=stats["transitions"],
            )
            episodes = destination.create_group("episodes", track_order=True)
            for index, name in enumerate(selected, start=1):
                source.copy(source["episodes"][name], episodes, name=name)
                if index % 50 == 0:
                    destination.flush()
            destination.flush()
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    return stats


def write_manifest(path: str | Path, manifest: dict[str, Any], overwrite: bool = False) -> None:
    path = Path(path).resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(f"manifest already exists: {path}; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
