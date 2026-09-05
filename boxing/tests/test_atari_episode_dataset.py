"""Tests for Atari terminal versus time-limit semantics."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_boxing_data():
    path = REPO_ROOT / "nfwm" / "boxing_data.py"
    spec = importlib.util.spec_from_file_location("atari_data_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AtariEpisodeDatasetTest(unittest.TestCase):
    def test_truncation_is_an_episode_boundary_but_not_termination(self):
        module = load_boxing_data()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.h5"
            with h5py.File(path, "w") as h5:
                h5.attrs["frameskip"] = 5
                episode = h5.create_group("episodes").create_group("episode_000000")
                episode.create_dataset(
                    "observations", data=np.zeros((4, 2, 2, 3), dtype=np.uint8)
                )
                episode.create_dataset("actions", data=np.array([0, 1, 2]))
                episode.create_dataset("rewards", data=np.array([0, 1, 0]))
                episode.create_dataset(
                    "terminated", data=np.array([False, False, True])
                )
                episode.create_dataset(
                    "truncated", data=np.array([False, True, False])
                )

            dataset = module.BoxingDataset(path, frameskip=5, num_steps=2)
            truncated_sample = dataset[1]
            terminal_sample = dataset[2]
            self.assertEqual(float(truncated_sample["termination"][0]), 0.0)
            self.assertEqual(float(truncated_sample["truncation"][0]), 1.0)
            self.assertEqual(float(truncated_sample["is_last"][0]), 1.0)
            self.assertEqual(float(terminal_sample["termination"][0]), 1.0)
            self.assertEqual(float(terminal_sample["truncation"][0]), 0.0)
            self.assertEqual(module.terminal_clip_indices(dataset), [2])


if __name__ == "__main__":
    unittest.main()
