#!/usr/bin/env python3
"""Fast runtime verification of ALE dynamics and both observation branches."""

from __future__ import annotations

import numpy as np

from boxing_dataset import DATASET_SHAPE
from boxing_dataset.envs import (
    assert_exact_ale_configuration,
    make_collection_env,
    make_raw_env,
    resize_dataset_observation,
)


def frame_number(ale) -> int | None:
    for method_name in ("getFrameNumber", "getEpisodeFrameNumber"):
        method = getattr(ale, method_name, None)
        if method is not None:
            return int(method())
    return None


def main() -> None:
    raw_env = make_raw_env(render_mode="rgb_array")
    try:
        config = assert_exact_ale_configuration(raw_env)
        raw_obs, _ = raw_env.reset(seed=123)
        before = frame_number(raw_env.unwrapped.ale)
        next_raw, _, terminated, truncated, _ = raw_env.step(0)
        after = frame_number(raw_env.unwrapped.ale)
        assert raw_obs.shape == (210, 160, 3) and raw_obs.dtype == np.uint8
        assert next_raw.shape == (210, 160, 3) and next_raw.dtype == np.uint8
        if before is not None and after is not None and not (terminated or truncated):
            assert after - before == 5, f"ALE advanced {after - before} frames, expected 5"
    finally:
        raw_env.close()

    policy_env, tap = make_collection_env(seed=123)
    try:
        policy_obs, _ = policy_env.reset(seed=123)
        assert policy_obs.shape == (4, 84, 84) and policy_obs.dtype == np.uint8
        assert tap.last_observation is not None
        dataset_obs = resize_dataset_observation(tap.last_observation)
        assert dataset_obs.shape == DATASET_SHAPE and dataset_obs.dtype == np.uint8
    finally:
        policy_env.close()

    print(f"Environment: {config.env_id}")
    print(f"frameskip: {config.frameskip}")
    print(f"repeat_action_probability: {config.repeat_action_probability}")
    print("RGB observation available: yes")
    print(f"raw RGB shape: {' x '.join(map(str, config.raw_shape))}")
    print(f"dataset RGB shape: {' x '.join(map(str, DATASET_SHAPE))}")
    print("policy observation shape: 4 x 84 x 84 uint8")
    print("second frame-skip wrapper: none")
    if before is not None and after is not None:
        print(f"observed emulator-frame advance for one non-terminal action: {after - before}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
