"""In-memory dataset view that uses the exact Teleport target as the goal."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _replace_last(sequence: Any, value: Any):
    if torch.is_tensor(sequence):
        output = sequence.clone()
        output[-1] = torch.as_tensor(value, dtype=output.dtype, device=output.device)
        return output

    output = np.array(sequence, copy=True)
    output[-1] = np.asarray(value, dtype=output.dtype)
    return output


class CanonicalTeleportGoalDataset:
    """Delegate to a dataset while replacing only its extracted goal state.

    Stable World Model evaluation treats the final element returned by
    ``load_chunk`` as both the visual planning goal and the environment goal.
    Teleport demonstrations stop near their target, so that endpoint leaks the
    realized branch. This view instead renders the agent exactly at
    ``pos_target`` and sets the final proprioception to the same target.
    """

    def __init__(self, dataset: Any, environment_version: str):
        self.dataset = dataset
        if environment_version == "compact_v5":
            from world_models.envs.compact_environment import (
                CompactTeleportTwoRoomEnv,
            )

            environment_class = CompactTeleportTwoRoomEnv
        elif environment_version == "default":
            from world_models.envs.environment import TeleportTwoRoomEnv

            environment_class = TeleportTwoRoomEnv
        else:
            raise ValueError(
                f"Unknown Teleport environment version: {environment_version}"
            )

        self.renderer = environment_class(render_target=False)
        # Initialize cached door geometry independently of the evaluated branch.
        self.renderer.reset(seed=0)
        self.rendered_goal_count = 0

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name: str):
        return getattr(self.dataset, name)

    def load_chunk(self, episodes, starts, ends):
        chunks = self.dataset.load_chunk(episodes, starts, ends)
        canonical_chunks = []
        for chunk in chunks:
            if "pos_target" not in chunk:
                raise KeyError(
                    "Canonical Teleport goals require a pos_target dataset column"
                )
            if "pixels" not in chunk or "proprio" not in chunk:
                raise KeyError(
                    "Canonical Teleport goals require pixels and proprio columns"
                )

            target_sequence = chunk["pos_target"]
            target = target_sequence[-1]
            if torch.is_tensor(target):
                target_array = target.detach().cpu().numpy()
            else:
                target_array = np.asarray(target)

            rendered = self.renderer._render_frame(
                torch.as_tensor(target_array, dtype=torch.float32)
            )
            rendered_array = rendered.detach().cpu().numpy()

            output = dict(chunk)
            output["pixels"] = _replace_last(chunk["pixels"], rendered_array)
            output["proprio"] = _replace_last(chunk["proprio"], target_array)
            if "pos_agent" in chunk:
                output["pos_agent"] = _replace_last(chunk["pos_agent"], target_array)
            canonical_chunks.append(output)
            self.rendered_goal_count += 1

        return canonical_chunks

    def close(self) -> None:
        if hasattr(self.renderer, "close"):
            self.renderer.close()
