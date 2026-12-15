"""SIM-ONLY push: a horizontal velocity step of the robot's root, and a file trigger for it in the physics process.

A push is how the simulation makes the robot fall for the fall-guard / reflex / get-up part of a demo (standup/sim/sup_chain.py uses it with a
ladder of speeds). It exists only in the simulator: nothing of it runs on the robot. `push_vector` is pure; `apply_root_velocity_step` adds the
step to the articulation; `PushFile` is the trigger of `scripts/isaac/sim_physics.py --sim-push-file PATH`: a JSON file {"dir": ..., "speed": ...}
dropped (written to a temporary name, then renamed) by the showcase driver (scripts/isaac/showcase.py), consumed and deleted by the physics
process, which applies it in the robot's heading frame.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

DIRECTIONS = ("backward", "forward", "left", "right")      # in the robot's heading frame: backward -> falls supine, forward -> prone
MAX_SPEED_MPS = 4.0                                        # a file asking for more is refused (a typo must not launch the robot)


def push_vector(yaw: float, direction: str, speed: float) -> tuple[float, float, float]:
    """The world-frame velocity step (m/s) of a push of `speed` towards `direction` of a robot heading `yaw`."""
    if direction not in DIRECTIONS:
        raise ValueError(f"push direction: one of {DIRECTIONS}, got {direction!r}")
    fx, fy = math.cos(yaw), math.sin(yaw)
    dx, dy = {"backward": (-fx, -fy), "forward": (fx, fy), "left": (-fy, fx), "right": (fy, -fx)}[direction]
    return speed * dx, speed * dy, 0.0


def apply_root_velocity_step(art, dv) -> None:
    """Add `dv` (3-vector, m/s) to the root's linear velocity of the articulation `art` (an Isaac Articulation)."""
    import numpy as np

    v = np.asarray(art.get_velocities())[0].copy()
    v[:3] += np.asarray(dv, float)
    art.set_velocities(v[None])


class PushFile:
    """`take()` -> {"dir", "speed"} once per file dropped at `path`, else None. A bad file is deleted and answered as {"error": ...}."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def take(self) -> dict | None:
        if not self.path.exists():
            return None
        try:
            req = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            req = {"unreadable": str(exc)}
        finally:
            self.path.unlink(missing_ok=True)
        try:
            direction, speed = str(req["dir"]), float(req["speed"])
        except (KeyError, TypeError, ValueError) as exc:  # noqa: BLE001
            return {"error": f"bad push request {req!r}: {exc}"}
        if direction not in DIRECTIONS:
            return {"error": f"push direction {direction!r} not in {DIRECTIONS}"}
        if not 0.0 < speed <= MAX_SPEED_MPS:
            return {"error": f"push speed {speed} not in (0, {MAX_SPEED_MPS}] m/s"}
        return {"dir": direction, "speed": speed}


def drop_push(path: str | os.PathLike, direction: str, speed: float) -> None:
    """The trigger's sender (the showcase driver): write the request atomically."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"dir": direction, "speed": float(speed)}))
    os.replace(tmp, path)
