"""Canonical goals must retain the geometry of the initialized environment."""

import numpy as np
import pytest
import torch

from world_models.envs.canonical_goal import CanonicalTeleportGoalDataset
from world_models.envs.compact_environment import CompactTeleportTwoRoomEnv
from world_models.envs.environment import TeleportTwoRoomEnv


@pytest.mark.parametrize(
    ("version", "environment_class"),
    [("compact_v5", CompactTeleportTwoRoomEnv), ("default", TeleportTwoRoomEnv)],
)
@pytest.mark.parametrize("as_tensor", [False, True])
def test_canonical_goal_matches_environment_without_changing_context(
    version, environment_class, as_tensor
):
    env = environment_class(render_target=False)
    env.reset(seed=100045)
    target = np.array([195.0, 112.0], dtype=np.float32)
    start = np.array([100.0, 112.0], dtype=np.float32)
    context = env._render_frame(torch.from_numpy(start)).numpy()
    expected = env._render_frame(torch.from_numpy(target)).numpy()
    chunks = []
    for destination in (env.UPPER_DESTINATION, env.LOWER_DESTINATION):
        endpoint = env._render_frame(torch.from_numpy(destination)).numpy()
        chunk = dict(
            pixels=np.stack((context, endpoint)),
            proprio=np.stack((start, destination)),
            pos_agent=np.stack((start, destination)),
            pos_target=np.stack((target, target)),
            action=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        chunks.append(
            {key: torch.from_numpy(value) if as_tensor else value
             for key, value in chunk.items()}
        )
    originals = [
        {key: np.asarray(value).copy() for key, value in chunk.items()}
        for chunk in chunks
    ]

    class Dataset:
        def load_chunk(self, episodes, starts, ends):
            return chunks

    wrapped = CanonicalTeleportGoalDataset(Dataset(), version)
    try:
        actual = wrapped.load_chunk([0, 1], [0, 0], [2, 2])
        for result, source, original in zip(actual, chunks, originals):
            np.testing.assert_array_equal(result["pixels"][-1], expected)
            for key in ("proprio", "pos_agent"):
                np.testing.assert_array_equal(result[key][-1], target)
            for key in original:
                np.testing.assert_array_equal(source[key], original[key])
                np.testing.assert_array_equal(result[key][0], original[key][0])
            for key in ("action", "pos_target"):
                np.testing.assert_array_equal(result[key], original[key])
        np.testing.assert_array_equal(actual[0]["pixels"][-1], actual[1]["pixels"][-1])
        assert expected[:, 112, 112].min() > 200, "The centered door must be open"
    finally:
        wrapped.close()
        env.close()
