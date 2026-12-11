"""The SONIC planner's locomotion modes (deploy: include/localmotion_kplanner.hpp, enum LocomotionMode) and how the operator may use each.

kind: "walk"    moves with the commanded velocity; released keys send IDLE (the robot stands)
      "ground"  a gait on the floor: released keys keep the mode with no movement (IDLE would make it stand up)
      "posture" a held pose: no velocity is sent, only the height where the mode has one
vmin / vmax: the speed range from the deploy's own input handlers (None = it publishes none; the commanded speed is sent and whether the planner
follows it is UNKNOWN). NONE of the modes except slow walk has been run on this robot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    id: int
    name: str
    group: str
    kind: str = "walk"
    vmin: float | None = None
    vmax: float | None = None
    height: tuple | None = None          # (min, max) m for posture modes that take one
    warn: str = ""


_ARMS = "The arms swing hard: nobody within reach."
_FLOOR = "Goes down on the floor: may damage the Dex3 hands; the lidar guard is meaningless in this pose; getting up again is UNTESTED."
_POSE = "Posture change: the lidar guard assumes a standing robot. STOP makes it stand up."
_STYLE = "Styled gait: its real speed is not known."

MODES = (
    Mode(1, "slow walk", "walking", vmin=0.1, vmax=0.8),
    Mode(2, "walk", "walking", vmin=0.8, vmax=2.5, warn="Faster than anything tried on this robot."),
    Mode(3, "run", "walking", vmin=1.5, vmax=3.0, warn="The lidar guard sees 3 m: it cannot stop a run in time."),
    Mode(18, "stealth walk", "styles", warn=_STYLE),
    Mode(22, "stealth walk 2", "styles", warn=_STYLE),
    Mode(19, "injured walk", "styles", warn=_STYLE),
    Mode(20, "ledge walking", "styles", warn=_STYLE),
    Mode(21, "object carrying", "styles", warn=_STYLE),
    Mode(23, "happy dance walk", "styles", warn=_STYLE),
    Mode(24, "zombie walk", "styles", warn=_STYLE),
    Mode(25, "gun walk", "styles", warn=_STYLE),
    Mode(26, "scare walk", "styles", warn=_STYLE),
    Mode(17, "forward jump", "styles", warn="A JUMP. Never on a rope that can snag; never near people."),
    Mode(4, "squat", "postures", kind="posture", height=(0.2, 0.8), warn=_POSE),
    Mode(5, "kneel on two knees", "postures", kind="posture", height=(0.2, 0.8), warn=_POSE),
    Mode(6, "kneel", "postures", kind="posture", height=(0.2, 0.8), warn=_POSE),
    Mode(7, "lie face down", "floor", kind="posture", warn=_FLOOR),
    Mode(8, "crawl on hands", "floor", kind="ground", vmin=0.4, vmax=1.0, warn=_FLOOR),
    Mode(14, "crawl on elbows", "floor", kind="ground", vmin=0.7, vmax=1.0, warn=_FLOOR),
    Mode(9, "boxing stance", "boxing", kind="posture", warn=_ARMS),
    Mode(10, "boxing walk", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
    Mode(11, "left punch", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
    Mode(12, "right punch", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
    Mode(13, "random punches", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
    Mode(15, "left hook", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
    Mode(16, "right hook", "boxing", vmin=0.7, vmax=1.5, warn=_ARMS),
)
BY_ID = {m.id: m for m in MODES}
DEFAULT_ID = 1
WALK_ID = 2
WALK_VX_MAX = 1.0          # forward limit while Walk is selected (operator approved 2026-12-11); the limits file applies again afterwards


def usable(m: Mode, vx_limit: float) -> bool:
    """False when the mode cannot move within the operator's forward limit."""
    if m.id == WALK_ID:
        vx_limit = max(vx_limit, WALK_VX_MAX)
    return m.vmin is None or vx_limit >= m.vmin


def confirm_phrase(m: Mode) -> str:
    return f"MODE {m.name.upper()}"
