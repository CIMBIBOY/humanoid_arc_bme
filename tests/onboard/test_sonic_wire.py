"""One SONIC ZMQ codec (onboard/runtime/sonic_wire.py): byte-identical to the three encoders it replaced.

The OLD encoders below are frozen verbatim copies (git b3a50fa: groot_controller.py, standup/runner/sonic_start.py,
isaac/planner_extras.py). Every message the robot path can send must encode to the same bytes through the new code path,
so the deploy sees exactly what it saw before (GrootPlannerController on the wire, the supervisor's start / stop / IDLE)."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "standup" / "runner"))
import sonic_start as SS  # noqa: E402

from humanoid_arc_bme.isaac.planner_extras import build_planner_message_extras  # noqa: E402
from humanoid_arc_bme.onboard.runtime import groot_controller as GC  # noqa: E402
from humanoid_arc_bme.onboard.runtime import sonic_wire as W  # noqa: E402

# ------------------------------------------------------------------ frozen OLD code (do not edit)
_H = 1280
_OPT = {"upper_body_position": 17, "upper_body_velocity": 17, "left_hand_joints": 7, "right_hand_joints": 7}
_EXTRA = {**_OPT, "vr_position": 9, "vr_orientation": 12, "vr_compliance": 3, "upper_body_trajectory": 170}
_BASE = [{"name": "mode", "dtype": "i32", "shape": [1]}, {"name": "movement", "dtype": "f32", "shape": [3]},
         {"name": "facing", "dtype": "f32", "shape": [3]}, {"name": "speed", "dtype": "f32", "shape": [1]},
         {"name": "height", "dtype": "f32", "shape": [1]}]


def _old_header(fields):
    raw = json.dumps({"v": 1, "endian": "le", "count": 1, "fields": fields}, separators=(",", ":")).encode()
    if len(raw) > _H:
        raise ValueError("header too large")
    return raw.ljust(_H, b"\x00")


def old_gc_command(start, stop, planner, delta_heading=None):
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    payload = struct.pack("BBB", int(bool(start)), int(bool(stop)), int(bool(planner)))
    if delta_heading is not None:
        fields.append({"name": "delta_heading", "dtype": "f32", "shape": [1]})
        payload += struct.pack("<f", float(delta_heading))
    return b"command" + _old_header(fields) + payload


def old_gc_planner(mode, movement, facing, speed=-1.0, height=-1.0, _table=_OPT, **optional):
    fields = list(_BASE)
    payload = (struct.pack("<i", int(mode)) + struct.pack("<3f", *map(float, movement))
               + struct.pack("<3f", *map(float, facing)) + struct.pack("<f", float(speed)) + struct.pack("<f", float(height)))
    for name, values in optional.items():
        if values is None:
            continue
        n = _table[name]
        vals = [float(v) for v in values]
        if name == "upper_body_trajectory":
            n = len(vals)
        fields.append({"name": name, "dtype": "f32", "shape": [len(vals) // 17, 17] if name == "upper_body_trajectory" else [n]})
        payload += struct.pack(f"<{n}f", *vals)
    return b"planner" + _old_header(fields) + payload


def old_ss_command(start, stop, planner):
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    return b"command" + _old_header(fields) + struct.pack("BBB", int(start), int(stop), int(planner))


def old_ss_idle():
    payload = struct.pack("<i", 0) + struct.pack("<3f", 0, 0, 0) + struct.pack("<3f", 1, 0, 0) + struct.pack("<2f", -1, -1)
    return b"planner" + _old_header(list(_BASE)) + payload


# ------------------------------------------------------------------ cases
UB = [0.01 * i - 0.05 for i in range(17)]
PLANNER_CASES = [
    ((0, (0, 0, 0), (1, 0, 0)), {}),
    ((1, (0.6, 0.8, 0), (0.7071, 0.7071, 0), 0.35, 0.74), {}),
    ((2, [1, 0, 0], [1, 0, 0], 1.0, -1.0), dict(upper_body_position=UB, upper_body_velocity=[0.0] * 17,
                                                left_hand_joints=[0.1] * 7, right_hand_joints=[-0.1] * 7)),
    ((1, (1, 0, 0), (1, 0, 0), 0.2), dict(left_hand_joints=None, right_hand_joints=[math.pi / 7] * 7)),
    ((3, (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), 2.6, 0.5), dict(upper_body_position=[1e-7 * i for i in range(17)])),
]


@pytest.mark.parametrize("start,stop,planner", [(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)])
@pytest.mark.parametrize("dh", [None, 0.0, 0.25, -3.1])
def test_command_bytes_identical(start, stop, planner, dh):
    assert GC.build_command_message(start, stop, planner, dh) == old_gc_command(start, stop, planner, dh)
    if dh is None:
        assert SS.command_message(start, stop, planner) == old_ss_command(start, stop, planner) == old_gc_command(start, stop, planner)


@pytest.mark.parametrize("args,kw", PLANNER_CASES)
def test_planner_bytes_identical(args, kw):
    msg = GC.build_planner_message(*args, **kw)
    assert msg == old_gc_planner(*args, **kw)
    assert build_planner_message_extras(*args, **kw) == msg


def test_supervisor_idle_bytes_identical():
    assert SS.planner_idle_message() == old_ss_idle() == old_gc_planner(0, (0, 0, 0), (1, 0, 0))


def test_simulation_extras_bytes_identical():
    kw = dict(vr_position=[0.1] * 9, vr_orientation=[0.0] * 12, vr_compliance=[0.5] * 3, upper_body_position=UB)
    assert build_planner_message_extras(1, (1, 0, 0), (1, 0, 0), 0.3, -1, **kw) == old_gc_planner(1, (1, 0, 0), (1, 0, 0), 0.3, -1, _EXTRA, **kw)
    kw = dict(upper_body_trajectory=UB * 3)
    assert build_planner_message_extras(0, (0, 0, 0), (1, 0, 0), **kw) == old_gc_planner(0, (0, 0, 0), (1, 0, 0), _table=_EXTRA, **kw)


def test_one_codec_and_round_trip():
    assert GC.build_planner_message is W.build_planner_message and GC.decode_message is W.decode_message
    assert SS.decode is W.decode_message and SS.planner_idle_message is W.planner_idle_message
    topic, f = W.decode_message(GC.build_planner_message(1, (1, 0, 0), (0, 1, 0), 0.3, left_hand_joints=[0.5] * 7))
    assert topic == "planner" and f["mode"] == 1 and f["facing"] == (0.0, 1.0, 0.0) and f["left_hand_joints"] == (0.5,) * 7
    with pytest.raises(ValueError):
        GC.build_planner_message(1, (1, 0, 0), (1, 0, 0), vr_position=[0.0] * 9)     # the robot path refuses simulation-only fields
    with pytest.raises(ValueError):
        GC.build_planner_message(1, (1, 0, 0), (1, 0, 0), upper_body_position=[math.nan] * 17)
