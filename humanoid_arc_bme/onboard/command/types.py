"""Typed commands: what the grammar (grammar.py) produces from an operator sentence.

Each command is a frozen dataclass that validates itself on construction, so a command that exists is well formed.
Units and frame: distances in metres, angles in radians, body frame with +x forward and +y left (ROS convention).
`Reject` carries the reason shown to the operator and is the outcome for anything the grammar does not accept.

Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Union

INTENTS = ("move", "turn", "pick", "place", "fetch", "release", "stop", "status")   # the classifier's closed list (jev); "door" is grammar-only
DOOR_MODES = ("pull", "push")
ROUTE_MAX_POINTS = 20
ROUTE_MAX_LENGTH_M = 30.0
PLACE_SIDES = ("front", "left", "right")


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name}: number too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return number


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class Move:
    """Walk in the body frame: `forward_m` ahead (+) or back (-), `left_m` to the left (+) or right (-), in metres.

    The grammar gives one axis per command; the type only requires that the move is not zero.
    """

    forward_m: float
    left_m: float
    relax: bool = False      # True only when the operator accepted the walking profile at Confirm (SONIC's minimum walk, a skill permit)

    def __post_init__(self) -> None:
        if not isinstance(self.relax, bool):
            raise ValueError("Move: relax must be a bool")
        forward = _finite("forward_m", self.forward_m)
        left = _finite("left_m", self.left_m)
        if forward == 0.0 and left == 0.0:
            raise ValueError("Move: forward_m and left_m are both zero")
        object.__setattr__(self, "forward_m", forward)
        object.__setattr__(self, "left_m", left)


@dataclass(frozen=True)
class Turn:
    """Turn in place by `angle_rad` radians: + is left (counter-clockwise seen from above), - is right."""

    angle_rad: float

    def __post_init__(self) -> None:
        angle = _finite("angle_rad", self.angle_rad)
        if angle == 0.0:
            raise ValueError("Turn: angle_rad is zero")
        object.__setattr__(self, "angle_rad", angle)


@dataclass(frozen=True)
class Pick:
    """Pick up the object called `label` (canonical name, e.g. "cup"), optionally of colour `color` (e.g. "red")."""

    label: str
    color: str | None = None
    relax: bool = False      # True only when the operator accepted the walking profile at Confirm (SONIC's minimum walk for the docking)

    def __post_init__(self) -> None:
        if not isinstance(self.relax, bool):
            raise ValueError("Pick: relax must be a bool")
        _text("label", self.label)
        if self.color is not None:
            _text("color", self.color)


@dataclass(frozen=True)
class Fetch:
    """Bring the object called `label` (canonical name) of colour `color` (None = any) to the operator: search, walk to it, pick it, walk back, hand it over."""

    label: str
    color: str | None = None
    relax: bool = False      # True only when the operator accepted the walking profile at Confirm (SONIC's minimum walk for its walking legs)

    def __post_init__(self) -> None:
        if not isinstance(self.relax, bool):
            raise ValueError("Fetch: relax must be a bool")
        _text("label", self.label)
        if self.color is not None:
            _text("color", self.color)


@dataclass(frozen=True)
class Release:
    """Open the hand (at the handover, or to drop what it holds)."""


@dataclass(frozen=True)
class Place:
    """Put the held object down at `side`: one of PLACE_SIDES, relative to the robot."""

    side: str = "front"

    def __post_init__(self) -> None:
        if self.side not in PLACE_SIDES:
            raise ValueError(f"Place: side must be one of {PLACE_SIDES}, got {self.side!r}")


@dataclass(frozen=True)
class OpenDoor:
    """Open the door described by the operator's door task (config/door_task.yaml). `mode` is "pull" or "push" when the sentence says
    it; None leaves it to the task. A sentence that contradicts the task is refused by the executor, never overridden."""

    mode: str | None = None
    rear_clear_m: float | None = None    # the operator's "rear clear for N metres" (a pull walks backwards); None = not said
    relax: bool = False                  # True only when the operator accepted the door profile at Confirm (gateway accept_relaxations)

    def __post_init__(self) -> None:
        if self.mode is not None and self.mode not in DOOR_MODES:
            raise ValueError(f"OpenDoor: mode must be one of {DOOR_MODES} or None, got {self.mode!r}")
        if self.rear_clear_m is not None:
            v = _finite("rear_clear_m", self.rear_clear_m)
            if not 0.0 < v <= 5.0:
                raise ValueError("OpenDoor: rear_clear_m must be in (0, 5] m")
            object.__setattr__(self, "rear_clear_m", v)
        if not isinstance(self.relax, bool):
            raise ValueError("OpenDoor: relax must be a bool")


@dataclass(frozen=True)
class Route:
    """Walk through `waypoints` ((x, y) metres) as turn-in-place + straight legs (the executor's floored, line-following Moves).
    `frame` "start": relative to the robot at submission (x ahead, y left); "map": the localizer's frame. Not from the grammar: the
    gateway's /api/route. `relax` as for Move (set only by Confirm with accept_relaxations)."""

    waypoints: tuple
    frame: str = "start"
    relax: bool = False
    continuous: bool = False    # ONE smooth pure-pursuit path through the waypoints (no stop / turn at them); only with the gait floor on
    no_turn: bool = False       # continuous only: never turn in place at the start (the goal service found no room for it): walk the heading error off

    def __post_init__(self) -> None:
        if self.frame not in ("start", "map"):
            raise ValueError("Route: frame must be start or map")
        pts = tuple((_finite("x", float(p[0])), _finite("y", float(p[1]))) for p in self.waypoints)
        if not 1 <= len(pts) <= ROUTE_MAX_POINTS:
            raise ValueError(f"Route: 1..{ROUTE_MAX_POINTS} waypoints")
        object.__setattr__(self, "waypoints", pts)
        if not isinstance(self.relax, bool):
            raise ValueError("Route: relax must be a bool")
        if not isinstance(self.continuous, bool):
            raise ValueError("Route: continuous must be a bool")
        if not isinstance(self.no_turn, bool):
            raise ValueError("Route: no_turn must be a bool")


@dataclass(frozen=True)
class Stop:
    """Stop all motion now. Any sentence containing a STOP word parses to this."""


@dataclass(frozen=True)
class Status:
    """Report what the robot sees and where it is."""


@dataclass(frozen=True)
class Reject:
    """The sentence was not accepted; `reason` is short, human-readable and safe to show the operator."""

    reason: str

    def __post_init__(self) -> None:
        _text("reason", self.reason)


Command = Union[Move, Turn, Pick, Fetch, Release, Place, OpenDoor, Route, Stop, Status, Reject]

_INTENT_OF = MappingProxyType({Move: "move", Turn: "turn", Pick: "pick", Fetch: "fetch", Release: "release", Place: "place", OpenDoor: "door", Route: "route",
                               Stop: "stop", Status: "status", Reject: "reject"})


def intent_of(cmd: Command) -> str:
    """Name of the command's kind: one of INTENTS, "door" for an OpenDoor, or "reject" for a Reject."""
    if type(cmd) not in _INTENT_OF:
        raise TypeError(f"not a command: {type(cmd).__name__}")
    return _INTENT_OF[type(cmd)]


@dataclass(frozen=True)
class CommandLimits:
    """Largest distance and angle the grammar accepts. A larger request is rejected, never clamped."""

    max_move_m: float = 3.0
    max_turn_rad: float = math.pi

    def __post_init__(self) -> None:
        for name in ("max_move_m", "max_turn_rad"):
            value = _finite(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name}: must be positive, got {value}")
            object.__setattr__(self, name, value)
