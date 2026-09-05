"""Experimental real-time state bridge from Boxing Game 2 to the ROM CPU.

The live environment remains in two-player mode.  A persistent one-player
teacher advances once per emulator frame and retains the ROM CPU's private
random/cache state.  Before advancing the teacher, shared Atari RAM is copied
from the real Game-2 state.  The decoded teacher control can then be perturbed
and executed as ``second_0`` in Game 2.

This is a behaviorally validated bridge, not a proof of cycle-exact
equivalence.  The CPU-private RAM mask was derived from the Boxing ROM control
routine and must remain tied to the verified ROM hash in
``rom_control.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .rom_control import (
    BOXING_ROM_SHA256,
    FULL_ACTION_MEANINGS,
    RomOpponentControl,
    decode_rom_opponent_control,
    verify_rom_code_signatures,
)


# $8f is the generated CPU direction, $d9 enables Game-1 CPU control,
# $dd-$e2 hold its PRNG/target cache, and $e7/$e9 are the decoded punch lanes.
# Everything else is synchronized from the current Game-2 RAM so the teacher
# reacts to the actual noisy trajectory rather than its own shadow trajectory.
CPU_PRIVATE_RAM_INDICES = frozenset(
    {
        15,  # $8f: generated direction
        89,  # $d9: Game-1 CPU enable/mode flag
        93,  # $dd: CPU PRNG/cache state
        94,  # $de: CPU PRNG/cache state
        95,  # $df: sampled target offset
        96,  # $e0: cached target offset
        97,  # $e1: cached player x
        98,  # $e2: cached player y
        103,  # $e7: CPU punch lane A output
        105,  # $e9: CPU punch lane B output
    }
)
SHARED_RAM_INDICES = tuple(
    index for index in range(128) if index not in CPU_PRIVATE_RAM_INDICES
)


class RomCpuStateBridge:
    """Keep ROM-CPU private state while synchronizing the live Game-2 state."""

    def __init__(self, teacher: Any):
        self.teacher = teacher
        if int(teacher.numPlayersActive()) != 1:
            raise ValueError("The ROM CPU teacher must be initialized in Game 1")

    def query(
        self, game2_ram: np.ndarray, player1_action: int
    ) -> RomOpponentControl:
        """Return the CPU control for the current live state.

        This method advances the persistent teacher by exactly one emulator
        frame.  Call it exactly once for every Game-2 microframe.
        """

        ram = np.asarray(game2_ram)
        if ram.shape != (128,):
            raise ValueError(f"Expected Game-2 RAM shape (128,), got {ram.shape}")
        if not 0 <= int(player1_action) < 18:
            raise ValueError(f"player1_action must be in [0, 17], got {player1_action}")

        for index in SHARED_RAM_INDICES:
            self.teacher.setRAM(index, int(ram[index]))
        self.teacher.act(np.asarray([player1_action], dtype=np.int32))
        return decode_rom_opponent_control(self.teacher.getRAM())


def make_boxing_ale(rom_path: Path, *, players: int, seed: int):
    """Create the legacy multi-agent ALE backend used by PettingZoo Atari."""

    try:
        import multi_agent_ale_py
    except ImportError as error:
        raise RuntimeError(
            "multi_agent_ale_py is required. Install requirements-boxing.txt "
            "in a dedicated environment."
        ) from error

    verify_rom_code_signatures(rom_path)
    ale = multi_agent_ale_py.ALEInterface()
    ale.setFloat("repeat_action_probability", 0.0)
    ale.setInt("random_seed", seed)
    ale.loadROM(str(rom_path))
    modes = ale.getAvailableModes(players)
    if len(modes) != 1:
        raise RuntimeError(f"Expected one Boxing mode for {players=} but got {modes}")
    ale.setMode(int(modes[0]))
    ale.reset_game()
    if int(ale.numPlayersActive()) != players:
        raise RuntimeError(
            f"Requested {players} active players, got {ale.numPlayersActive()}"
        )
    return ale
