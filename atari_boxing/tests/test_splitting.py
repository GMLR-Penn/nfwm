from __future__ import annotations

import h5py
import numpy as np

from boxing_dataset.splitting import materialize_split, stratified_episode_split
from boxing_dataset.storage import BoxingTransitionDataset, append_episode, episode_names, initialize_file
from tests.test_storage import sample_episode


def test_stratified_split_is_reproducible_and_leakage_free(tmp_path):
    source_path = tmp_path / "source.h5"
    initialize_file(source_path, {"test": True})
    with h5py.File(source_path, "a") as source:
        for episode_id in range(20):
            append_episode(source, sample_episode(episode_id, episode_id // 10), compression="lzf")

    with h5py.File(source_path, "r") as source:
        train_a, test_a = stratified_episode_split(source, 0.2, seed=7)
        train_b, test_b = stratified_episode_split(source, 0.2, seed=7)
        assert (train_a, test_a) == (train_b, test_b)
        assert not set(train_a) & set(test_a)
        assert set(train_a) | set(test_a) == set(episode_names(source))
        assert len(train_a) == 16
        assert len(test_a) == 4
        assert {int(source["episodes"][name].attrs["checkpoint_id"]) for name in test_a} == {0, 1}


def test_materialized_files_contain_real_data_and_are_standalone(tmp_path):
    source_path = tmp_path / "source.h5"
    train_path = tmp_path / "train.h5"
    initialize_file(source_path, {"test": True})
    with h5py.File(source_path, "a") as source:
        for episode_id in range(4):
            append_episode(source, sample_episode(episode_id, episode_id // 2), compression="lzf")

    with h5py.File(source_path, "r") as source:
        train_names, _ = stratified_episode_split(source, 0.5, seed=11)
        materialize_split(source, train_path, train_names, "train", 11, 0.5)
        expected = {
            name: source["episodes"][name]["observations"][:]
            for name in train_names
        }

    source_path.unlink()
    with h5py.File(train_path, "r") as train:
        assert bool(train.attrs["materialized"])
        assert train.attrs["split"] == "train"
        for name, observations in expected.items():
            link = train["episodes"].get(name, getlink=True)
            assert isinstance(link, h5py.HardLink)
            assert np.array_equal(train["episodes"][name]["observations"][:], observations)

    dataset = BoxingTransitionDataset(train_path)
    assert len(dataset) == 6
    assert dataset[0]["observation"].shape == (96, 96, 3)
    dataset.close()
