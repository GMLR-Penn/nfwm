"""Real Boxing evaluation environments; no PPO training or data collection."""
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)


def resolve_rom(path=None):
    if path is None:
        from ale_py import roms
        path = roms.get_rom_path('boxing')
    if path is None or not Path(path).expanduser().is_file():
        raise FileNotFoundError('Boxing ROM unavailable; install ALE ROMs or pass --rom-opponent-rom-path.')
    return Path(path).expanduser().resolve()


def resize_observation(raw_rgb):
    image = np.asarray(raw_rgb)
    if image.shape != (210, 160, 3) or image.dtype != np.uint8:
        raise ValueError(f'Expected native Boxing RGB uint8, got {image.shape}/{image.dtype}')
    return np.ascontiguousarray(cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA))


class RawObservationTap(gym.Wrapper):
    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.last_observation = observation.copy()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.last_observation = observation.copy()
        return observation, reward, terminated, truncated, info


class NoopResetEnv(gym.Wrapper):
    """Explicit 1..30 decision-step no-ops, matching the supplied Boxing data."""
    def __init__(self, env, noop_max=30):
        super().__init__(env)
        self.noop_max = noop_max
        self.override_num_noops = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        count = self.override_num_noops
        if count is None:
            count = int(self.unwrapped.np_random.integers(1, self.noop_max + 1))
        if count < 1:
            raise ValueError('No-op count must be positive')
        for _ in range(count):
            observation, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                observation, info = self.env.reset(**kwargs)
        return observation, info


class FireResetEnv(gym.Wrapper):
    """The recorded Boxing protocol issues actions 1 then 2 after no-op reset."""
    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        observation, _, terminated, truncated, info = self.env.step(1)
        if terminated or truncated:
            self.env.reset(**kwargs)
        observation, _, terminated, truncated, info = self.env.step(2)
        if terminated or truncated:
            observation, info = self.env.reset(**kwargs)
        return observation, info


def make_evaluation_env(seed, *, noise_epsilon=None, rom_path=None):
    """Return (environment, raw RGB tap); rewards are always unclipped."""
    if noise_epsilon is not None:
        from .stochastic import RomOpponentBoxingEnv
        env = RomOpponentBoxingEnv(resolve_rom(rom_path), seed=seed,
                                   noise_epsilon=noise_epsilon, render_mode='rgb_array')
        return env, env
    import ale_py
    gym.register_envs(ale_py)
    base = gym.make('ALE/Boxing-v5', obs_type='rgb', frameskip=5,
                    repeat_action_probability=0.0, full_action_space=False,
                    render_mode='rgb_array')
    base.action_space.seed(seed)
    if base.action_space.n != 18 or base.unwrapped.ale.getFloat('repeat_action_probability') != 0:
        base.close()
        raise RuntimeError('ALE configuration does not match the Boxing dataset')
    tap = RawObservationTap(base)
    return FireResetEnv(NoopResetEnv(tap)), tap
