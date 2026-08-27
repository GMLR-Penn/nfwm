"""Compact V5 TwoRoom with a reproducible, one-step teleport event.

The upstream ``TwoRoomEnv`` is subclassed rather than edited in site-packages.
An agent travelling from the left room is teleported as soon as it crosses the
center of the door.  The post-step observation is located at one of two fixed
points in the right room, so there are no interpolated teleport frames.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch

from stable_worldmodel.envs.two_room.env import TwoRoomEnv


TeleportBranch = Literal["upper", "lower"]


class TeleportTwoRoomEnv(TwoRoomEnv):
    """Compact V5 TwoRoom with deterministic upper/lower teleport.

    ``teleport_seed`` is deliberately separate from the environment reset seed.
    Store it with every episode and pass it back at evaluation time:

    .. code-block:: python

        env.reset(seed=episode_seed, options={"teleport_seed": teleport_seed})

    The same ``teleport_seed`` always selects the same branch.  Passing
    ``teleport_branch="upper"`` or ``"lower"`` explicitly takes precedence.
    """

    DOOR_CENTER = 112.0
    RIGHT_ROOM_TOP = 56.0
    RIGHT_ROOM_BOTTOM = 168.0
    RIGHT_ROOM_LEFT = 122.0
    UPPER_DESTINATION = np.array([128.0, 72.0], dtype=np.float32)
    LOWER_DESTINATION = np.array([128.0, 152.0], dtype=np.float32)
    START_X_RANGE = (21.0, 98.0)
    START_Y_RANGE = (21.0, 202.0)
    GOAL_X_RANGE = (180.0, 202.0)
    GOAL_Y_RANGE = (88.0, 136.0)
    MIN_START_TO_DOOR_DISTANCE = 85.0
    OUTSIDE_COLOR = (247, 247, 247)
    _TELEPORT_SEED_SALT = 0x54574F52  # ASCII-ish "TWOR"
    _VALID_START_GOAL_CLEARANCE = 14.0

    def __init__(
        self,
        render_mode: str = "rgb_array",
        render_target: bool = False,
        init_value: dict | None = None,
    ) -> None:
        # TwoRoomEnv.reset() calls these methods polymorphically, so all fields
        # used by _get_info must exist before the parent is initialized/reset.
        self.teleport_seed = 0
        self.teleport_branch: TeleportBranch = "upper"
        self.teleport_destination = self.UPPER_DESTINATION.copy()
        self.has_teleported = False
        self.teleport_event = False
        self.teleport_count = 0

        centered_init_value = {
            "door.position": np.full(
                self.MAX_DOOR, int(self.DOOR_CENTER), dtype=np.int64
            )
        }
        if init_value is not None:
            centered_init_value.update(init_value)

        super().__init__(
            render_mode=render_mode,
            render_target=render_target,
            init_value=centered_init_value,
        )
        self.env_name = "TwoRoomTeleport"

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        options = dict(options or {})
        explicit_branch = options.pop("teleport_branch", None)
        requested_teleport_seed = options.pop("teleport_seed", seed)

        # Keep variation metadata consistent when a collector supplies a fixed
        # state/target pair through the convenient reset options.
        variation_values = dict(options.get("variation_values", {}))
        if "state" in options:
            variation_values["agent.position"] = np.asarray(
                options["state"], dtype=np.float32
            )
        if "target_state" in options:
            variation_values["target.position"] = np.asarray(
                options["target_state"], dtype=np.float32
            )
        if variation_values:
            options["variation_values"] = variation_values

        self.has_teleported = False
        self.teleport_event = False
        self.teleport_count = 0

        explicit_pair = "state" in options or "target_state" in options
        if explicit_pair:
            obs, info = super().reset(seed=seed, options=options)
            if not self._is_valid_left_to_right_pair(
                self.agent_position, self.target_position
            ):
                raise ValueError(
                    "teleport episodes require a start in the left room and "
                    "a goal in the right room"
                )
        else:
            # Reuse the upstream variation sampler and reject only orientation.
            # Adding an attempt to a supplied seed makes the accepted pair
            # deterministic without consuming the independent teleport RNG.
            for attempt in range(10_000):
                attempt_seed = None if seed is None else int(seed) + attempt
                obs, info = super().reset(seed=attempt_seed, options=options)
                if self._is_valid_left_to_right_pair(
                    self.agent_position, self.target_position
                ):
                    break
            else:
                raise RuntimeError("could not sample a left-to-right TwoRoom pair")

        if requested_teleport_seed is None:
            # A seedless reset remains recordable/replayable because the chosen
            # seed is returned in info.  Seeded resets never use this path.
            requested_teleport_seed = int(
                np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0]
            )
        self.teleport_seed = int(requested_teleport_seed)
        self.teleport_branch = self.branch_from_seed(
            self.teleport_seed, explicit_branch
        )
        self.teleport_destination = self.destination_for_branch(self.teleport_branch)

        # Rebuild outputs because parent reset created info before the branch
        # for this episode was selected.
        self._target_img = self._render_frame(agent_pos=self.target_position)
        obs = self._get_obs()
        info = self._get_info()
        info["distance_to_target"] = float(
            torch.norm(self.agent_position - self.target_position)
        )
        return obs, info

    @classmethod
    def branch_from_seed(
        cls,
        teleport_seed: int,
        explicit_branch: str | int | np.integer | None = None,
    ) -> TeleportBranch:
        """Map a seed (or explicit override) to one stable teleport branch."""
        if explicit_branch is not None:
            if isinstance(explicit_branch, (int, np.integer)):
                if int(explicit_branch) not in (0, 1):
                    raise ValueError("numeric teleport_branch must be 0 or 1")
                return "upper" if int(explicit_branch) == 0 else "lower"
            branch = str(explicit_branch).lower()
            if branch not in ("upper", "lower"):
                raise ValueError("teleport_branch must be 'upper' or 'lower'")
            return branch  # type: ignore[return-value]

        seed_sequence = np.random.SeedSequence(
            [int(teleport_seed) & 0xFFFFFFFF, cls._TELEPORT_SEED_SALT]
        )
        branch_id = int(np.random.default_rng(seed_sequence).integers(0, 2))
        return "upper" if branch_id == 0 else "lower"

    @classmethod
    def destination_for_branch(cls, branch: TeleportBranch) -> np.ndarray:
        if branch == "upper":
            return cls.UPPER_DESTINATION.copy()
        if branch == "lower":
            return cls.LOWER_DESTINATION.copy()
        raise ValueError("branch must be 'upper' or 'lower'")

    def step(self, action):
        pre_position = self.agent_position.detach().clone()
        self.teleport_event = False

        obs, reward, terminated, truncated, info = super().step(action)

        crossed_door_center = (
            not self.has_teleported
            and float(pre_position[0]) <= float(self.WALL_CENTER)
            and float(self.agent_position[0]) > float(self.WALL_CENTER)
        )
        if crossed_door_center:
            # A single environment step maps the door state directly to the
            # fixed destination.  No position between the two is observable.
            self.agent_position = torch.as_tensor(
                self.teleport_destination, dtype=torch.float32
            ).clone()
            self.has_teleported = True
            self.teleport_event = True
            self.teleport_count += 1

            distance = float(torch.norm(self.agent_position - self.target_position))
            terminated = distance < 16.0
            obs = self._get_obs()
            info = self._get_info()
            info["distance_to_target"] = distance

        return obs, reward, terminated, truncated, info

    def _render_frame(self, agent_pos: torch.Tensor) -> torch.Tensor:
        image = super()._render_frame(agent_pos)
        outside = (self.grid_x >= self.RIGHT_ROOM_LEFT) & (
            (self.grid_y < self.RIGHT_ROOM_TOP)
            | (self.grid_y > self.RIGHT_ROOM_BOTTOM)
        )
        for channel, value in enumerate(self.OUTSIDE_COLOR):
            image[channel, outside] = value
        return image

    def _wall_and_door_masks(self):
        wall_mask, door_mask = super()._wall_and_door_masks()
        half = 2.0
        in_right_room = self.grid_x >= self.RIGHT_ROOM_LEFT
        top_wall = (
            (self.grid_y >= self.RIGHT_ROOM_TOP - half)
            & (self.grid_y <= self.RIGHT_ROOM_TOP + half)
            & in_right_room
        )
        bottom_wall = (
            (self.grid_y >= self.RIGHT_ROOM_BOTTOM - half)
            & (self.grid_y <= self.RIGHT_ROOM_BOTTOM + half)
            & in_right_room
        )
        wall_mask |= top_wall | bottom_wall
        return wall_mask, door_mask

    def _apply_collisions(
        self, pos1: torch.Tensor, pos2: torch.Tensor
    ) -> torch.Tensor:
        pos = super()._apply_collisions(pos1, pos2)
        agent_r = float(self.variation_space["agent"]["radius"].value.item())
        if float(pos[0]) >= self.RIGHT_ROOM_LEFT - agent_r:
            low = self.RIGHT_ROOM_TOP + agent_r + 2.5
            high = self.RIGHT_ROOM_BOTTOM - agent_r - 2.5
            pos[1] = torch.clamp(pos[1], min=low, max=high)
        return pos

    def _set_teleport_episode(self, episode_idx: int | np.integer) -> None:
        """Restore the dataset branch before a dataset-driven evaluation."""
        episode_idx = int(np.asarray(episode_idx).item())
        branch: TeleportBranch = "upper" if episode_idx % 2 == 0 else "lower"
        self.teleport_seed = episode_idx
        self.teleport_branch = branch
        self.teleport_destination = self.destination_for_branch(branch)
        self.has_teleported = bool(float(self.agent_position[0]) > self.WALL_CENTER)
        self.teleport_event = False
        self.teleport_count = int(self.has_teleported)

    def _is_valid_left_to_right_pair(
        self,
        start: torch.Tensor | np.ndarray,
        goal: torch.Tensor | np.ndarray,
    ) -> bool:
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)
        clearance = self._VALID_START_GOAL_CLEARANCE
        return bool(
            float(start[0]) < float(self.WALL_CENTER) - clearance
            and float(goal[0]) > float(self.WALL_CENTER) + clearance
        )

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        state = self.agent_position.detach().cpu().numpy().copy()
        goal = self.target_position.detach().cpu().numpy().copy()
        info.update(
            {
                # Both old released-dataset and current stable-wm field names.
                "pos_agent": state,
                "pos_target": goal,
                "teleport_seed": int(self.teleport_seed),
                "teleport_branch": self.teleport_branch,
                "teleport_branch_id": np.int8(
                    0 if self.teleport_branch == "upper" else 1
                ),
                "teleport_destination": self.teleport_destination.copy(),
                "teleported": bool(self.has_teleported),
                "teleport_event": bool(self.teleport_event),
                "teleport_count": int(self.teleport_count),
            }
        )
        return info
