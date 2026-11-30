"""SIMULATION ONLY: planner-message fields the robot path refuses (they bypass the S1 joint clamp of the onboard controller).

    vr_position (9), vr_orientation (12), vr_compliance (3)   SONIC teleop task-space input (wrists/torso in the root frame)
    upper_body_trajectory (2..10 x 17)                        local deploy patch: future joint targets 0.1 s apart

`build_planner_message_extras` accepts these on top of the onboard fields and produces the same wire format. To use it, set it as the
controller's builder in the simulation subclass, e.g. in isaac/sonic.py:

    from humanoid_arc_bme.isaac.planner_extras import build_planner_message_extras
    class SonicPlannerController(GrootPlannerController):
        _message_builder = staticmethod(build_planner_message_extras)

Never import this module from humanoid_arc_bme/onboard (tests/onboard/test_door_relaxations.py checks the onboard builder refuses them).
"""

from __future__ import annotations

import math
import struct

from humanoid_arc_bme.onboard.runtime.groot_controller import OPTIONAL_PLANNER_FIELDS, _header

EXTRA_FIELDS = {"vr_position": 9, "vr_orientation": 12, "vr_compliance": 3, "upper_body_trajectory": 170}
ALL_FIELDS = {**OPTIONAL_PLANNER_FIELDS, **EXTRA_FIELDS}


def build_planner_message_extras(mode: int, movement, facing, speed: float = -1.0, height: float = -1.0, **optional) -> bytes:
    if len(movement) != 3 or len(facing) != 3:
        raise ValueError("movement and facing need 3 components")
    fields = [{"name": "mode", "dtype": "i32", "shape": [1]},
              {"name": "movement", "dtype": "f32", "shape": [3]},
              {"name": "facing", "dtype": "f32", "shape": [3]},
              {"name": "speed", "dtype": "f32", "shape": [1]},
              {"name": "height", "dtype": "f32", "shape": [1]}]
    payload = (struct.pack("<i", int(mode)) + struct.pack("<3f", *map(float, movement))
               + struct.pack("<3f", *map(float, facing)) + struct.pack("<f", float(speed)) + struct.pack("<f", float(height)))
    for name, values in optional.items():
        if name not in ALL_FIELDS:
            raise ValueError(f"unknown planner field {name!r}")
        if values is None:
            continue
        n = ALL_FIELDS[name]
        vals = [float(v) for v in values]
        if name == "upper_body_trajectory":
            if len(vals) % 17 != 0 or not (34 <= len(vals) <= 170) or not all(math.isfinite(v) for v in vals):
                raise ValueError("upper_body_trajectory: expected 2..10 entries of 17 finite values")
            n = len(vals)
        elif len(vals) != n or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{name}: expected {n} finite values")
        fields.append({"name": name, "dtype": "f32", "shape": [len(vals) // 17, 17] if name == "upper_body_trajectory" else [n]})
        payload += struct.pack(f"<{n}f", *vals)
    return b"planner" + _header(fields) + payload
