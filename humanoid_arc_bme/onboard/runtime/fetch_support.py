"""What the Fetch task needs on this robot (operator, 2026-12-14: integrate "bring me the cup", no Dex3 hands fitted yet).

StandInHands: hand readings that follow the command and stall as on a cup, so the task runs through; no hand command is sent.
GuardCamera: the depth camera belongs to the obstacle guard's process; this hands its newest picture to the task."""
from __future__ import annotations

import math
import time

from ..manipulation.dex3 import Dex3Hand

STALL = 0.5                      # closure where the pretend fingers stop "on the cup"


class StandInHands:
    def __init__(self, limits, clock=time.monotonic):
        self._hands = {side: Dex3Hand(side, limits) for side in ("left", "right")}
        self._full = {side: h.closure_to_joints(STALL) for side, h in self._hands.items()}
        self._q = {side: [0.0] * 7 for side in ("left", "right")}

    def command(self, left, right) -> None:
        for side, cmd in (("left", left), ("right", right)):
            if cmd is not None:
                self._q[side] = [math.copysign(min(abs(v), abs(lim)), v) for v, lim in zip(cmd, self._full[side])]

    def latest(self) -> tuple:
        return tuple(self._q["left"]), tuple(self._q["right"])


class GuardCamera:
    """sensors/hub camera: latest() -> (rgb, depth) from the guard process, (None, None) until the first picture."""

    def __init__(self, runtime):
        self.rt = runtime

    def latest(self) -> tuple:
        worker = getattr(getattr(self.rt, "obstacle", None), "distance", None)
        frame = getattr(worker, "camera_frame", None)
        return frame() if frame is not None else (None, None)

    def close(self) -> None:
        pass
