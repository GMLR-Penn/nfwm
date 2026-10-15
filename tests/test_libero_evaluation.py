import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from world_models.libero_evaluation import terminal_goal


@pytest.fixture
def episodes(tmp_path):
    with h5py.File(tmp_path / "episodes.h5", "w") as data:
        data["pixels"] = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        data["episode_goal_pixels"] = np.stack([
            np.full((8, 8, 3), 100, dtype=np.uint8),
            np.full((8, 8, 3), 200, dtype=np.uint8),
        ])
        data["episode_seed"] = [17, 18]
        data["ep_offset"] = [0, 2]
        data["ep_len"] = [2, 2]
        data["terminal_goal_complete"] = [True, True]
        data.attrs["terminal_goals_complete"] = True
        group = data.create_group("candidate")
        group.attrs.update(
            episode_index=1, episode_seed=18, episode_offset=2,
            episode_length=2, goal_row=3,
        )
        yield data, group


def test_terminal_goal_is_indexed_by_episode_not_observation_row(episodes):
    data, group = episodes
    np.testing.assert_array_equal(terminal_goal(data, group), 200)
    assert not np.array_equal(terminal_goal(data, group), data["pixels"][3])


def test_missing_terminal_goal_cannot_fall_back_to_legacy_row(episodes):
    data, group = episodes
    del data["episode_goal_pixels"]
    with pytest.raises(ValueError, match="per-episode terminal goals"):
        terminal_goal(data, group)


@pytest.mark.parametrize("key", ["episode_seed", "episode_offset", "episode_length"])
def test_mismatched_candidate_episode_is_rejected(episodes, key):
    data, group = episodes
    group.attrs[key] += 1
    with pytest.raises(ValueError, match="does not match"):
        terminal_goal(data, group)


@pytest.mark.parametrize("scope", ["dataset", "episode"])
def test_incomplete_terminal_goal_is_rejected(episodes, scope):
    data, group = episodes
    if scope == "dataset":
        data.attrs["terminal_goals_complete"] = False
    else:
        data["terminal_goal_complete"][1] = False
    with pytest.raises(ValueError, match="[Ii]ncomplete"):
        terminal_goal(data, group)


def test_terminal_goal_layout_is_validated(episodes):
    data, group = episodes
    del data["episode_goal_pixels"]
    data["episode_goal_pixels"] = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="layout"):
        terminal_goal(data, group)


def test_terminal_goal_episode_index_is_validated(episodes):
    data, group = episodes
    group.attrs["episode_index"] = -1
    with pytest.raises(ValueError, match="outside"):
        terminal_goal(data, group)


@pytest.mark.parametrize("model", ["nfwm", "lewm", "smwm"])
def test_libero_download_keeps_training_and_checkpoint_revisions(tmp_path, monkeypatch, model):
    import huggingface_hub
    import world_models.download as downloader

    repo = tmp_path / "repo"
    (repo / "configs/libero").mkdir(parents=True)
    (repo / "configs/planning").mkdir(parents=True)
    content = b"test artifact"
    digest = hashlib.sha256(content).hexdigest()
    registry = dict(
        repo_id="owner/dataset", repo_type="dataset", data_revision="train-rev",
        checkpoint_revision="checkpoint-rev",
        checkpoints=[dict(task="libero", model=model, file="checkpoint.pt", sha256=digest)],
    )
    (repo / "configs/artifacts.json").write_text(json.dumps(registry))
    cfg = dict(data=dict(train="training/train.h5", validation="training/val.h5"))
    (repo / f"configs/libero/{model}.yaml").write_text(yaml.safe_dump(cfg))
    plan = dict(pool="pool", data_revision="evaluation-rev")
    (repo / "configs/planning/libero.yaml").write_text(yaml.safe_dump(plan))
    monkeypatch.setattr(downloader, "ROOT", repo)
    pool_files = {
        "pool/test_success50.h5", "pool/pi05_noisy_candidates.h5",
        "pool/candidate_outcomes_tailpad5.h5",
        "pool/put_the_white_mug_on_the_plate_two_objects.bddl",
    }
    train_files = {"training/train.h5", "training/val.h5"}
    calls = []

    def fetch(*, filename, revision, local_dir, **kwargs):
        calls.append((filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename == "SHA256SUMS":
            names = {"train-rev": train_files, "evaluation-rev": pool_files}[revision]
            path.write_text("".join(f"{digest}  {name}\n" for name in sorted(names)))
        else:
            path.write_bytes(content)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    downloader.download("libero", model, tmp_path / "data", training=True)
    assert ("checkpoint.pt", "checkpoint-rev") in calls
    assert all((name, "train-rev") in calls for name in train_files)
    assert all((name, "evaluation-rev") in calls for name in pool_files)
    assert calls.count(("SHA256SUMS", "train-rev")) == 1
    assert calls.count(("SHA256SUMS", "evaluation-rev")) == 1
