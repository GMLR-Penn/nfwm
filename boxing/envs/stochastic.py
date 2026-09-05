"""Gymnasium environments for Boxing Game 2 with the ROM CPU as Player 2.

The live trajectory is always advanced in the ROM's two-player mode.  A
persistent one-player ALE instance supplies the built-in CPU opponent action
for every emulator microframe through :class:`RomCpuStateBridge`.  Optional
epsilon-random action replacement is applied only to Player 2.

One Gymnasium step is exactly five emulator frames.  The observation returned
is a legacy four-frame 84x84 stack; the world-model policy consumes only
``last_observation``, resized separately to 96x96 RGB. No policy collection or
PPO optimization is included in this evaluation runtime.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np

from .state_bridge import RomCpuStateBridge, make_boxing_ale


FRAME_SKIP = 5
REPEAT_ACTION_PROBABILITY = 0.0
NUM_ACTIONS = 18
RAW_SHAPE = (210, 160, 3)
POLICY_SHAPE = (4, 84, 84)

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)


def policy_frame(raw_rgb: np.ndarray) -> np.ndarray:
    """Match Gymnasium ResizeObservation then GrayscaleObservation exactly."""

    rgb = np.asarray(raw_rgb)
    if rgb.shape != RAW_SHAPE or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB {RAW_SHAPE}, got {rgb.shape}/{rgb.dtype}")
    resized = cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA)
    gray = np.sum(
        np.multiply(resized, np.asarray([0.2125, 0.7154, 0.0721])), axis=-1
    ).astype(np.uint8)
    return np.ascontiguousarray(gray)


def different_random_action(
    rng: np.random.Generator, original: int
) -> int:
    """Uniformly sample one of the other 17 ALE-18 actions."""

    sample = int(rng.integers(NUM_ACTIONS - 1))
    return sample if sample < int(original) else sample + 1


class RomOpponentBoxingEnv(gym.Env[np.ndarray, int]):
    """Boxing Game 2 controlled by Player 1 against a noisy ROM CPU teacher."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 12}

    def __init__(
        self,
        rom_path: str | Path,
        *,
        seed: int,
        noise_epsilon: float = 0.25,
        noise_seed_offset: int = 1_000_003,
        noop_max: int = 30,
        fire_reset: bool = True,
        clip_reward: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(noise_epsilon) <= 1.0:
            raise ValueError("noise_epsilon must be in [0, 1]")
        if render_mode not in {None, "rgb_array"}:
            raise ValueError(f"Unsupported render_mode={render_mode!r}")
        self.rom_path = Path(rom_path).expanduser().resolve()
        self.noise_epsilon = float(noise_epsilon)
        self.noise_seed_offset = int(noise_seed_offset)
        self.noop_max = int(noop_max)
        self.fire_reset = bool(fire_reset)
        self.clip_reward = bool(clip_reward)
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=POLICY_SHAPE, dtype=np.uint8
        )

        self._initial_seed = int(seed)
        self._ale_seed: int | None = None
        self._live: Any = None
        self._teacher: Any = None
        self._bridge: RomCpuStateBridge | None = None
        self._reset_rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(seed + self.noise_seed_offset)
        self._frames: deque[np.ndarray] = deque(maxlen=4)
        self.override_num_noops: int | None = None

        self.last_observation: np.ndarray | None = None
        self.last_reward: float | None = None
        self.last_terminated: bool | None = None
        self.last_truncated: bool | None = None
        self.last_teacher_actions = np.zeros(FRAME_SKIP, dtype=np.int16)
        self.last_executed_opponent_actions = np.zeros(FRAME_SKIP, dtype=np.int16)
        self.last_noise_applied = np.zeros(FRAME_SKIP, dtype=np.bool_)
        self.last_microframes = 0
        self.total_noise_replacements = 0
        self._create_ales(self._initial_seed)

    @property
    def unwrapped(self) -> "RomOpponentBoxingEnv":
        return self

    @property
    def ale(self):
        """Expose the live ALE for diagnostics and compatibility."""

        return self._live

    def _create_ales(self, seed: int) -> None:
        self._teacher = make_boxing_ale(self.rom_path, players=1, seed=int(seed))
        self._live = make_boxing_ale(self.rom_path, players=2, seed=int(seed))
        self._bridge = RomCpuStateBridge(self._teacher)
        self._ale_seed = int(seed)
        self._reset_rng = np.random.default_rng(int(seed))
        self._noise_rng = np.random.default_rng(int(seed) + self.noise_seed_offset)
        self.action_space.seed(int(seed))

    def _raw_screen(self) -> np.ndarray:
        screen = np.asarray(self._live.getScreenRGB(), dtype=np.uint8)
        if screen.shape != RAW_SHAPE:
            raise RuntimeError(f"Unexpected ALE screen shape: {screen.shape}")
        return np.ascontiguousarray(screen)

    def _set_observation(self, raw_rgb: np.ndarray, *, initialize: bool) -> np.ndarray:
        self.last_observation = np.ascontiguousarray(raw_rgb)
        frame = policy_frame(self.last_observation)
        if initialize or not self._frames:
            self._frames.clear()
            self._frames.extend(frame.copy() for _ in range(4))
        else:
            self._frames.append(frame)
        stacked = np.stack(tuple(self._frames), axis=0)
        if stacked.shape != POLICY_SHAPE or stacked.dtype != np.uint8:
            raise AssertionError((stacked.shape, stacked.dtype))
        return np.ascontiguousarray(stacked)

    def _decision(self, player1_action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._bridge is None:
            raise RuntimeError("ALE bridge is not initialized")
        action1 = int(player1_action)
        if not self.action_space.contains(action1):
            raise ValueError(f"Player 1 action outside ALE-18: {action1}")

        teacher_actions = np.full(FRAME_SKIP, -1, dtype=np.int16)
        executed_actions = np.full(FRAME_SKIP, -1, dtype=np.int16)
        noise_flags = np.zeros(FRAME_SKIP, dtype=np.bool_)
        reward = 0.0
        microframes = 0
        for microframe in range(FRAME_SKIP):
            control = self._bridge.query(self._live.getRAM(), action1)
            action2 = int(control.action)
            noise_applied = self._noise_rng.random() < self.noise_epsilon
            if noise_applied:
                action2 = different_random_action(self._noise_rng, action2)
                self.total_noise_replacements += 1
            rewards = self._live.act(
                np.asarray([action1, action2], dtype=np.int32)
            )
            reward += float(rewards[0])
            teacher_actions[microframe] = int(control.action)
            executed_actions[microframe] = action2
            noise_flags[microframe] = noise_applied
            microframes += 1
            if bool(self._live.game_over()):
                break

        raw = self._raw_screen()
        observation = self._set_observation(raw, initialize=False)
        terminated = bool(self._live.game_over())
        self.last_teacher_actions = teacher_actions
        self.last_executed_opponent_actions = executed_actions
        self.last_noise_applied = noise_flags
        self.last_microframes = microframes
        self.last_reward = float(reward)
        self.last_terminated = terminated
        self.last_truncated = False
        info = {
            "teacher_actions": teacher_actions.copy(),
            "executed_opponent_actions": executed_actions.copy(),
            "opponent_noise_applied": noise_flags.copy(),
            "microframes": microframes,
            "player2_reward": -float(reward),
        }
        return observation, reward, terminated, info

    def _reset_game(self) -> np.ndarray:
        self._teacher.reset_game()
        self._live.reset_game()
        self._frames.clear()
        return self._set_observation(self._raw_screen(), initialize=True)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        if seed is not None and int(seed) != self._ale_seed:
            # Collection supplies a distinct explicit seed for every episode.
            # Recreating both ALEs is the only unambiguous way to apply it.
            self._create_ales(int(seed))
        observation = self._reset_game()

        noops = self.override_num_noops
        if noops is None:
            noops = int(self._reset_rng.integers(1, self.noop_max + 1))
        if int(noops) <= 0:
            raise ValueError("reset no-op count must be positive")
        for _ in range(int(noops)):
            observation, _, terminated, _ = self._decision(0)
            if terminated:
                observation = self._reset_game()

        if self.fire_reset:
            observation, _, terminated, _ = self._decision(1)
            if terminated:
                observation = self._reset_game()
            observation, _, terminated, _ = self._decision(2)
            if terminated:
                observation = self._reset_game()

        self.last_reward = None
        self.last_terminated = None
        self.last_truncated = None
        return observation, {
            "noop_count": int(noops),
            "noise_epsilon": self.noise_epsilon,
            "ale_seed": int(self._ale_seed),
        }

    def step(self, action: int):
        observation, raw_reward, terminated, info = self._decision(int(action))
        emitted_reward = float(np.sign(raw_reward)) if self.clip_reward else raw_reward
        return observation, emitted_reward, terminated, False, info

    def render(self) -> np.ndarray:
        if self.last_observation is None:
            self.last_observation = self._raw_screen()
        return self.last_observation.copy()

    def close(self) -> None:
        self._bridge = None
        self._teacher = None
        self._live = None
