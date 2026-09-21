"""Candidate compact geometry for the next paired teleport dataset."""

from __future__ import annotations

import numpy as np
import torch

from .environment import TeleportTwoRoomEnv


class CompactTeleportTwoRoomEnv(TeleportTwoRoomEnv):
    """Speed-5 geometry with a compact post-teleport room.

    This class is intentionally separate from the released V1-V4 environment.
    It is currently used only for visual/protocol validation before a dataset is
    generated.
    """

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

    def _render_frame(self, agent_pos: torch.Tensor) -> torch.Tensor:
        image = super()._render_frame(agent_pos)
        outside = (self.grid_x >= self.RIGHT_ROOM_LEFT) & (
            (self.grid_y < self.RIGHT_ROOM_TOP) | (self.grid_y > self.RIGHT_ROOM_BOTTOM)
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

    def _apply_collisions(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        pos = super()._apply_collisions(pos1, pos2)
        agent_r = float(self.variation_space["agent"]["radius"].value.item())
        if float(pos[0]) >= self.RIGHT_ROOM_LEFT - agent_r:
            low = self.RIGHT_ROOM_TOP + agent_r + 2.5
            high = self.RIGHT_ROOM_BOTTOM - agent_r - 2.5
            pos[1] = torch.clamp(pos[1], min=low, max=high)
        return pos

    @classmethod
    def sample_pair(cls, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        door = np.array([cls.DOOR_CENTER, cls.DOOR_CENTER], dtype=np.float32)
        for _ in range(100_000):
            start = np.array(
                [
                    rng.uniform(*cls.START_X_RANGE),
                    rng.uniform(*cls.START_Y_RANGE),
                ],
                dtype=np.float32,
            )
            if np.linalg.norm(start - door) < cls.MIN_START_TO_DOOR_DISTANCE:
                continue
            goal = np.array(
                [
                    rng.uniform(*cls.GOAL_X_RANGE),
                    rng.uniform(*cls.GOAL_Y_RANGE),
                ],
                dtype=np.float32,
            )
            return start, goal
        raise RuntimeError("Could not sample a compact teleport start/goal pair")
