"""Keep the walking planner message unchanged until the request has changed enough (G1_MESSAGE_HOLD=1; default off).

The SONIC deploy replans whenever speed, direction or facing differ at all from the last message (checked at 10 Hz). Navigation changes
them every tick, so it replanned all the time; in Isaac the robot then swayed about twice as much and walked faster than commanded.

Passed on at once: a stop, any speed reduction, a mode change, a large turn (of the facing or of the walking direction). Small turns and
speed increases wait until INTERVAL_S after the last change. At a stop the facing stays the last one SENT (`release`), so a turn that was
still being held back is not carried out on the spot.
"""

from __future__ import annotations

import math
import os
import time

INTERVAL_S = 1.0
TURN_RAD = 0.05                          # a smaller turn than this is not sent at all
SPEED_EPS = 0.002                        # speed differences below this are rounding
URGENT_RAD = 0.25                        # a turn this far from the last one sent goes out at once


def _diff(a: float, b: float) -> float:
    return abs(math.remainder(a - b, 2 * math.pi))


class PlannerHold:
    def __init__(self, clock=time.monotonic, enabled: bool | None = None):
        self.clock = clock
        self.enabled = os.environ.get("G1_MESSAGE_HOLD", "") == "1" if enabled is None else bool(enabled)
        self._held = None                # (time, mode, speed, facing, direction relative to facing)
        self.calls = self.changes = 0    # walking messages built / those that differ from the one before (for the logs and tests)
        self._last = None

    def reset(self) -> None:
        self._held = None

    def release(self) -> float | None:
        """Forget the held message; the facing it last sent, or None if nothing is held."""
        h, self._held = self._held, None
        return None if h is None or not self.enabled else h[3]

    def __call__(self, mode: int, speed: float, facing: float, rel: float) -> tuple:
        """(speed, facing, rel) to put in the message."""
        out = self._choose(mode, speed, facing, rel) if self.enabled else (speed, facing, rel)
        self.calls += 1
        self.changes += (mode, *out) != self._last
        self._last = (mode, *out)
        return out

    def _choose(self, mode: int, speed: float, facing: float, rel: float) -> tuple:
        now = self.clock()
        h = self._held
        if h is not None:
            t, m, v, f, r = h
            turn = max(_diff(facing, f), _diff(rel, r), _diff(facing + rel, f + r))
            at_once = mode != m or speed < v - SPEED_EPS or turn >= URGENT_RAD or now < t
            due = now - t >= INTERVAL_S and (turn >= TURN_RAD or speed > v + SPEED_EPS)
            if not (at_once or due):
                return v, f, r
        self._held = (now, mode, speed, facing, rel)
        return speed, facing, rel
