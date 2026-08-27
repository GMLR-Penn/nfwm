"""Exact ALE configuration and separate policy/dataset observation branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ale_py
import cv2
import gymnasium as gym
import numpy as np

from . import DATASET_SHAPE, ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY
from .cleanrl_wrappers import ClipRewardEnv, EpisodicLifeEnv, FireResetEnv, NoopResetEnv

gym.register_envs(ale_py)
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)


@dataclass(frozen=True)
class AleConfiguration:
    env_id: str
    frameskip: int
    repeat_action_probability: float
    obs_type: str
    full_action_space: bool
    raw_shape: tuple[int, ...]
    action_count: int


class RawObservationTap(gym.Wrapper):
    """Capture values immediately returned by ALE before policy preprocessing."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.last_observation: np.ndarray | None = None
        self.last_reward: float | None = None
        self.last_terminated: bool | None = None
        self.last_truncated: bool | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_observation = np.asarray(obs).copy()
        self.last_reward = None
        self.last_terminated = None
        self.last_truncated = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_observation = np.asarray(obs).copy()
        self.last_reward = float(reward)
        self.last_terminated = bool(terminated)
        self.last_truncated = bool(truncated)
        return obs, reward, terminated, truncated, info


def _ale_attr(unwrapped: gym.Env, names: tuple[str, ...]) -> Any:
    for name in names:
        if hasattr(unwrapped, name):
            return getattr(unwrapped, name)
    raise AssertionError(f"ALE environment has none of the expected attributes {names}")


def assert_exact_ale_configuration(env: gym.Env) -> AleConfiguration:
    """Fail fast if ALE dynamics differ from the dataset contract."""

    base = env.unwrapped
    frameskip = int(_ale_attr(base, ("_frameskip", "frameskip")))
    # ale-py >=0.12 keeps this setting inside ALE rather than duplicating it as
    # a Python AtariEnv field. Check both the emulator and the Gymnasium spec.
    repeat = float(base.ale.getFloat("repeat_action_probability"))
    obs_type = str(_ale_attr(base, ("_obs_type", "obs_type")))
    assert env.spec is not None
    spec_kwargs = env.spec.kwargs
    full_action_space = bool(spec_kwargs["full_action_space"])
    assert frameskip == FRAME_SKIP, f"frameskip={frameskip}, expected {FRAME_SKIP}"
    assert int(spec_kwargs["frameskip"]) == FRAME_SKIP, spec_kwargs
    assert repeat == REPEAT_ACTION_PROBABILITY, (
        f"repeat_action_probability={repeat}, expected {REPEAT_ACTION_PROBABILITY}"
    )
    assert float(spec_kwargs["repeat_action_probability"]) == REPEAT_ACTION_PROBABILITY, spec_kwargs
    assert spec_kwargs["obs_type"] == "rgb", spec_kwargs
    assert obs_type == "rgb", f"obs_type={obs_type!r}, expected 'rgb'"
    assert not full_action_space, "full_action_space must be False"
    assert base.observation_space.shape == (210, 160, 3), base.observation_space
    assert base.observation_space.dtype == np.uint8, base.observation_space.dtype

    wrappers: list[str] = []
    cursor = env
    while isinstance(cursor, gym.Wrapper):
        wrappers.append(type(cursor).__name__)
        cursor = cursor.env
    forbidden = {"MaxAndSkipEnv", "AtariPreprocessing"}
    assert forbidden.isdisjoint(wrappers), f"second frame-skip wrapper found: {wrappers}"

    return AleConfiguration(
        env_id=ENV_ID,
        frameskip=frameskip,
        repeat_action_probability=repeat,
        obs_type=obs_type,
        full_action_space=full_action_space,
        raw_shape=tuple(base.observation_space.shape),
        action_count=int(base.action_space.n),
    )


def make_raw_env(render_mode: str | None = None) -> gym.Env:
    """Create ALE explicitly; never rely on the v5 defaults."""

    env = gym.make(
        ENV_ID,
        obs_type="rgb",
        frameskip=FRAME_SKIP,
        repeat_action_probability=REPEAT_ACTION_PROBABILITY,
        full_action_space=False,
        render_mode=render_mode,
    )
    assert_exact_ale_configuration(env)
    return env


def _policy_observation_wrappers(env: gym.Env) -> gym.Env:
    env = gym.wrappers.ResizeObservation(env, (84, 84))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return env


def make_training_env(seed: int, use_episodic_life: bool = True) -> gym.Env:
    """CleanRL preprocessing with ALE-internal skip replacing MaxAndSkipEnv."""

    env = make_raw_env()
    env.action_space.seed(seed)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopResetEnv(env, noop_max=30)
    if use_episodic_life:
        env = EpisodicLifeEnv(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = ClipRewardEnv(env)
    env = _policy_observation_wrappers(env)
    assert env.observation_space.shape == (4, 84, 84), env.observation_space
    assert_exact_ale_configuration(env)
    return env


def make_collection_env(seed: int) -> tuple[gym.Env, RawObservationTap]:
    """Policy input wrappers plus a lossless tap of true ALE episode transitions.

    Collection intentionally omits reward clipping and EpisodicLifeEnv. Thus the
    stored reward and termination flags are the values emitted by the underlying
    Gymnasium/ALE environment, not training-only transformed signals.
    """

    base = make_raw_env(render_mode="rgb_array")
    base.action_space.seed(seed)
    tap = RawObservationTap(base)
    env: gym.Env = NoopResetEnv(tap, noop_max=30)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = _policy_observation_wrappers(env)
    assert env.observation_space.shape == (4, 84, 84), env.observation_space
    assert_exact_ale_configuration(env)
    return env, tap


def resize_dataset_observation(raw_rgb: np.ndarray) -> np.ndarray:
    raw_rgb = np.asarray(raw_rgb)
    assert raw_rgb.shape == (210, 160, 3), raw_rgb.shape
    assert raw_rgb.dtype == np.uint8, raw_rgb.dtype
    resized = cv2.resize(raw_rgb, (DATASET_SHAPE[1], DATASET_SHAPE[0]), interpolation=cv2.INTER_AREA)
    assert resized.shape == DATASET_SHAPE
    assert resized.dtype == np.uint8
    return np.ascontiguousarray(resized)
