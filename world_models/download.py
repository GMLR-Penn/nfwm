"""Download only the selected task's artifacts at a pinned Hub revision."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_file(path, expected):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(
            f"Checksum mismatch: {path}. Remove this file and download it again."
        )


def checkpoint_entry(task, model):
    registry = json.loads((ROOT / "configs/artifacts.json").read_text())
    return next(
        e for e in registry["checkpoints"] if e["task"] == task and e["model"] == model
    )


def download(task, model, root, training=False):
    from huggingface_hub import hf_hub_download
    import yaml

    registry = json.loads((ROOT / "configs/artifacts.json").read_text())
    entry = checkpoint_entry(task, model)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    common = dict(
        repo_id=registry["repo_id"], repo_type=registry["repo_type"], local_dir=root
    )

    def get(name, revision):
        return Path(hf_hub_download(filename=name, revision=revision, **common))

    checkpoint_revision = entry.get("revision", registry["checkpoint_revision"])
    path = get(entry["file"], checkpoint_revision)
    verify_file(path, entry["sha256"])
    for artifact in entry.get("companions", []):
        verify_file(get(artifact["file"], checkpoint_revision), artifact["sha256"])
    cfg = yaml.safe_load((ROOT / "configs" / task / f"{model}.yaml").read_text())
    revision = cfg["data"].get("revision", registry["data_revision"])
    evaluation_files = set()
    files = set()
    if task == "libero":
        plan = yaml.safe_load((ROOT / "configs/planning/libero.yaml").read_text())
        for name in [
            "test_success50.h5",
            "pi05_noisy_candidates.h5",
            "candidate_outcomes_tailpad5.h5",
            "put_the_white_mug_on_the_plate_two_objects.bddl",
        ]:
            evaluation_files.add(plan["pool"] + "/" + name)
    elif task != "boxing":
        files.update(
            [
                cfg["data"].get("evaluation", cfg["data"]["validation"]),
                cfg["data"]["manifest"],
            ]
        )
    if training:
        files.update([cfg["data"]["train"], cfg["data"]["validation"]])
    revisions = {name: revision for name in files if name}
    if evaluation_files:
        revisions.update(
            {name: plan.get("data_revision", revision) for name in evaluation_files}
        )
    checksums = {}
    for name, file_revision in sorted(revisions.items()):
        if file_revision not in checksums:
            checksum_path = get("SHA256SUMS", file_revision)
            checksums[file_revision] = {}
            for line in checksum_path.read_text().splitlines():
                if line.strip():
                    digest, filename = line.split(maxsplit=1)
                    checksums[file_revision][filename.lstrip("*")] = digest
        expected = checksums[file_revision]
        if name not in expected:
            raise ValueError(f"No published checksum for {name}")
        path = get(name, file_revision)
        verify_file(path, expected[name])
        print(f"Verified {name}", flush=True)
    print(f"Artifacts ready: {root}")
