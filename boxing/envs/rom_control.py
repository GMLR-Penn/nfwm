"""Extract the built-in Boxing ROM opponent's per-emulator-frame controls.

The single-player Boxing ROM does not send the computer opponent through
ALE's second joystick API.  It does, however, normalize the generated CPU
controls into the same RAM locations used by joystick 2 in the two-player
game:

* RAM[15] is the active-low direction nibble (the ROM address is $8f).
* RAM[103] and RAM[105] are the two CPU punch-control lanes.  Bit 7 clear
  means that lane is requesting a punch.

Those locations are specific to the verified 2 KiB Boxing ROM below.  A
decision with frameskip=5 contains five CPU micro-actions, because the ROM is
free to change its opponent control on every emulator frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np


BOXING_ROM_SHA256 = "462ab7dae012a175763c4ce88ac7a20d23e8fb68b7125e97c474e0696ed40d95"

CPU_DIRECTION_RAM_INDEX = 15
CPU_PUNCH_A_RAM_INDEX = 103
CPU_PUNCH_B_RAM_INDEX = 105

FULL_ACTION_MEANINGS = (
    "NOOP",
    "FIRE",
    "UP",
    "RIGHT",
    "LEFT",
    "DOWN",
    "UPRIGHT",
    "UPLEFT",
    "DOWNRIGHT",
    "DOWNLEFT",
    "UPFIRE",
    "RIGHTFIRE",
    "LEFTFIRE",
    "DOWNFIRE",
    "UPRIGHTFIRE",
    "UPLEFTFIRE",
    "DOWNRIGHTFIRE",
    "DOWNLEFTFIRE",
)
ACTION_INDEX = {name: index for index, name in enumerate(FULL_ACTION_MEANINGS)}

# SWCHA is active-low.  The ROM shifts joystick 2's low nibble into the high
# nibble at $8f.  In single-player mode it writes its generated CPU direction
# there instead.  Unlike a physical joystick, the CPU can occasionally assert
# opposing directions simultaneously.  Cancel opposing inputs when projecting
# to ALE-18, and preserve the raw byte plus a conflict flag.
_DIRECTION_VECTORS = {
    "NOOP": (0, 0),
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
    "UPLEFT": (-1, -1),
    "UPRIGHT": (1, -1),
    "DOWNLEFT": (-1, 1),
    "DOWNRIGHT": (1, 1),
}


@dataclass(frozen=True)
class RomOpponentControl:
    """One frame of raw CPU control plus its nearest ALE-18 projection."""

    action: int
    action_name: str
    direction_name: str
    direction_raw: int
    dx: int
    dy: int
    punch_a: bool
    punch_b: bool
    direction_conflict: bool
    lossy_projection: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_boxing_rom(path: Path) -> str:
    """Fail closed because the RAM/code locations are ROM-version-specific."""

    digest = sha256_file(path)
    if digest != BOXING_ROM_SHA256:
        raise RuntimeError(
            f"Unsupported Boxing ROM at {path}: sha256={digest}; "
            f"expected {BOXING_ROM_SHA256}"
        )
    return digest


def verify_rom_code_signatures(path: Path) -> None:
    """Check the instructions that create $8e/$8f and CPU punch controls."""

    verify_boxing_rom(path)
    rom = path.read_bytes()
    signatures = {
        # LDA $0280; STA $8e -- read the physical joystick directions.
        0x0D7: bytes.fromhex("ad8002858e"),
        # ASL x4; STA $8f -- normalized joystick-2/CPU direction byte.
        0x0EF: bytes.fromhex("0a0a0a0a858f"),
        # CPU punch-decision routine.  Its result is rotated into bit 7 and
        # later stored in the $e3..$ea control array (RAM[99:107]).
        0x4F2: bytes.fromhex("a5d7f0439825d9f0f3"),
    }
    for offset, expected in signatures.items():
        actual = rom[offset : offset + len(expected)]
        if actual != expected:
            raise RuntimeError(
                f"Boxing ROM code signature mismatch at file offset 0x{offset:03x}: "
                f"got {actual.hex()}, expected {expected.hex()}"
            )


def decode_rom_opponent_control(ram: np.ndarray) -> RomOpponentControl:
    """Decode the CPU control used to produce the just-finished frame.

    Read this from the post-step RAM when labeling ``state_t -> state_t+1``.
    ``action`` is a convenient projection into ALE's 18 joystick actions; the
    raw fields must be retained when exact ROM behavior matters.
    """

    array = np.asarray(ram)
    if array.shape != (128,):
        raise ValueError(f"Expected Atari RAM shape (128,), got {array.shape}")

    direction_raw = int(array[CPU_DIRECTION_RAM_INDEX])
    if direction_raw & 0x0F:
        raise ValueError(
            f"Unknown Boxing CPU direction byte 0x{direction_raw:02x}; "
            "the ROM/version or game mode may not match"
        )

    right = (direction_raw & 0x80) == 0
    left = (direction_raw & 0x40) == 0
    down = (direction_raw & 0x20) == 0
    up = (direction_raw & 0x10) == 0
    dx = int(right) - int(left)
    dy = int(down) - int(up)
    vector_to_name = {vector: name for name, vector in _DIRECTION_VECTORS.items()}
    direction_name = vector_to_name[(dx, dy)]
    direction_conflict = (right and left) or (up and down)

    punch_a = (int(array[CPU_PUNCH_A_RAM_INDEX]) & 0x80) == 0
    punch_b = (int(array[CPU_PUNCH_B_RAM_INDEX]) & 0x80) == 0
    fire = punch_a or punch_b
    if fire:
        action_name = "FIRE" if direction_name == "NOOP" else f"{direction_name}FIRE"
    else:
        action_name = direction_name

    # A physical second joystick has one FIRE bit, whereas the ROM CPU may
    # make different decisions for its two punch lanes.  It can also assert
    # opposing directions simultaneously.  Preserve both facts.
    lossy_projection = direction_conflict or punch_a != punch_b
    return RomOpponentControl(
        action=ACTION_INDEX[action_name],
        action_name=action_name,
        direction_name=direction_name,
        direction_raw=direction_raw,
        dx=dx,
        dy=dy,
        punch_a=punch_a,
        punch_b=punch_b,
        direction_conflict=direction_conflict,
        lossy_projection=lossy_projection,
    )
