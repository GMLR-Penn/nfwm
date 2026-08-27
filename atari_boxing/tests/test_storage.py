from __future__ import annotations

import h5py
import numpy as np
from torch.utils.data import DataLoader

from boxing_dataset import DATASET_SHAPE
from boxing_dataset.storage import BoxingTransitionDataset, Episode, append_episode, initialize_file
from validate_dataset import validate


def sample_episode(episode_id: int, checkpoint_id: int, length: int = 3) -> Episode:
    observations = np.arange((length + 1) * np.prod(DATASET_SHAPE), dtype=np.uint8).reshape(
        length + 1, *DATASET_SHAPE
    )
    return Episode(
        observations=observations,
        actions=np.arange(length, dtype=np.int16),
        rewards=np.asarray([0.0] * (length - 1) + [1.0], dtype=np.float32),
        terminated=np.asarray([False] * (length - 1) + [True]),
        truncated=np.zeros(length, dtype=np.bool_),
        episode_id=episode_id,
        checkpoint_id=checkpoint_id,
        policy_train_step=(checkpoint_id + 1) * 100,
        seed=1000 + episode_id,
    )


def test_episode_roundtrip_and_transition_boundary(tmp_path):
    path = tmp_path / "test.h5"
    initialize_file(path, {"test": True})
    with h5py.File(path, "a") as h5:
        append_episode(h5, sample_episode(0, 0), compression="lzf")
        append_episode(h5, sample_episode(1, 1, length=2), compression="lzf")

    dataset = BoxingTransitionDataset(path)
    assert len(dataset) == 5
    first = dataset[0]
    last_first_episode = dataset[2]
    first_second_episode = dataset[3]
    assert np.array_equal(first["next_observation"].numpy(), sample_episode(0, 0).observations[1])
    assert last_first_episode["terminated"].item()
    assert last_first_episode["episode_id"].item() == 0
    assert first_second_episode["episode_id"].item() == 1
    assert first_second_episode["timestep"].item() == 0
    dataset.close()

    report = validate(path, video_dir=None, num_videos=0, max_video_frames=5, fps=5)
    assert report["valid"]
    assert report["total_transitions"] == 5
    assert report["total_episodes"] == 2


def test_dataloader_adapter(tmp_path):
    path = tmp_path / "loader.h5"
    initialize_file(path, {"test": True})
    with h5py.File(path, "a") as h5:
        append_episode(h5, sample_episode(0, 0), compression="none")
    dataset = BoxingTransitionDataset(path)
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["observation"].shape == (2, *DATASET_SHAPE)
    assert batch["next_observation"].shape == (2, *DATASET_SHAPE)
    assert batch["action"].shape == (2,)
    dataset.close()


def test_resume_rejects_different_metadata(tmp_path):
    path = tmp_path / "resume.h5"
    initialize_file(path, {"seed": 1})
    initialize_file(path, {"seed": 1})
    try:
        initialize_file(path, {"seed": 2})
    except ValueError as error:
        assert "different collection metadata" in str(error)
    else:
        raise AssertionError("resume should reject a different seed/checkpoint contract")


def test_resume_normalizes_tuple_to_json_list(tmp_path):
    path = tmp_path / "tuple_resume.h5"
    initialize_file(path, {"shape": (96, 96, 3)})
    initialize_file(path, {"shape": (96, 96, 3)})
