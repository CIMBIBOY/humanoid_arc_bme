"""The ONE encoder / decoder of the SONIC deploy's ZMQ input (`--input-type zmq_manager`).

Wire format (gear_sonic/utils/teleop/zmq/zmq_planner_sender.py; the deploy's zmq_manager.hpp reads it):
`[topic bytes][1280-byte JSON header, NUL padded][little-endian payload]`, header
`{"v":1,"endian":"le","count":1,"fields":[{"name","dtype","shape"},...]}`;
topic `command` = u8 start, u8 stop, u8 planner (+ optional f32 delta_heading);
topic `planner` = i32 mode, f32[3] movement, f32[3] facing, f32 speed (-1 = mode default), f32 height (-1 = off), then optional f32 fields.

Users: onboard/runtime/groot_controller.py (the runtime's planner adapter; re-exports these names), standup/runner/sonic_start.py (the
get-up hand-over start, the behaviour supervisor's gateway) and isaac/planner_extras.py (simulation-only fields). Pure Python, no pyzmq.
tests/onboard/test_sonic_wire.py pins the bytes against the encoders this module replaced.
"""

from __future__ import annotations

import json
import math
import struct

HEADER_SIZE = 1280  # zmq_planner_sender.py HEADER_SIZE; the deploy's ZMQPackedMessageSubscriber::HEADER_SIZE agrees
MODE_IDLE = 0       # planner ONNX reference / VR teleop doc: 0 idle, 1 slowWalk, 2 walk, 3 run

# Optional planner fields the ROBOT path may send: name -> number of f32 values (zmq_manager.hpp). Simulation-only fields that bypass the
# onboard joint clamp live in isaac/planner_extras.py.
OPTIONAL_PLANNER_FIELDS = {"upper_body_position": 17, "upper_body_velocity": 17, "left_hand_joints": 7, "right_hand_joints": 7}

_BASE_PLANNER_FIELDS = [{"name": "mode", "dtype": "i32", "shape": [1]},
                        {"name": "movement", "dtype": "f32", "shape": [3]},
                        {"name": "facing", "dtype": "f32", "shape": [3]},
                        {"name": "speed", "dtype": "f32", "shape": [1]},
                        {"name": "height", "dtype": "f32", "shape": [1]}]
_DTYPES = {"u8": ("B", 1), "i32": ("i", 4), "f32": ("f", 4)}


def _header(fields: list) -> bytes:
    raw = json.dumps({"v": 1, "endian": "le", "count": 1, "fields": fields}, separators=(",", ":")).encode()
    if len(raw) > HEADER_SIZE:
        raise ValueError("header too large")
    return raw.ljust(HEADER_SIZE, b"\x00")


def build_command_message(start: bool, stop: bool, planner: bool, delta_heading: float | None = None) -> bytes:
    """`command` topic. stop=1 is the deploy's 'O' (stop control, damping): only the supervisor's Damp sends it."""
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    payload = struct.pack("BBB", int(bool(start)), int(bool(stop)), int(bool(planner)))
    if delta_heading is not None:
        fields.append({"name": "delta_heading", "dtype": "f32", "shape": [1]})
        payload += struct.pack("<f", float(delta_heading))
    return b"command" + _header(fields) + payload


def planner_message(mode: int, movement, facing, speed: float = -1.0, height: float = -1.0, extra: list | None = None) -> bytes:
    """`planner` topic from the base fields plus already validated `extra` = [(name, shape, float values), ...] in order."""
    if len(movement) != 3 or len(facing) != 3:
        raise ValueError("movement and facing need 3 components")
    fields = list(_BASE_PLANNER_FIELDS)
    payload = (struct.pack("<i", int(mode)) + struct.pack("<3f", *map(float, movement))
               + struct.pack("<3f", *map(float, facing)) + struct.pack("<f", float(speed)) + struct.pack("<f", float(height)))
    for name, shape, vals in extra or ():
        fields.append({"name": name, "dtype": "f32", "shape": list(shape)})
        payload += struct.pack(f"<{len(vals)}f", *vals)
    return b"planner" + _header(fields) + payload


def finite_values(name: str, values, n: int) -> list:
    vals = [float(v) for v in values]
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name}: expected {n} finite values")
    return vals


def build_planner_message(mode: int, movement, facing, speed: float = -1.0, height: float = -1.0, **optional) -> bytes:
    """`optional` takes the OPTIONAL_PLANNER_FIELDS by name (sequences of finite floats of the stated length; None = left out)."""
    extra = []
    for name, values in optional.items():
        if name not in OPTIONAL_PLANNER_FIELDS:
            raise ValueError(f"unknown planner field {name!r}")
        if values is None:
            continue
        n = OPTIONAL_PLANNER_FIELDS[name]
        extra.append((name, [n], finite_values(name, values, n)))
    return planner_message(mode, movement, facing, speed, height, extra)


def planner_idle_message() -> bytes:
    """IDLE planner message: mode 0, no movement, facing (1, 0, 0), speed and height off."""
    return build_planner_message(MODE_IDLE, (0, 0, 0), (1, 0, 0))


def decode_message(msg: bytes) -> tuple[str, dict]:
    """Inverse of the builders (tests, logs, the supervisor's gateway): (topic, {field: value})."""
    topic = "command" if msg.startswith(b"command") else "planner" if msg.startswith(b"planner") else None
    if topic is None:
        raise ValueError("unknown topic")
    body = msg[len(topic):]
    hdr = json.loads(body[:HEADER_SIZE].rstrip(b"\x00"))
    off, out = HEADER_SIZE, {}
    for f in hdr["fields"]:
        code, n = _DTYPES[f["dtype"]]
        cnt = math.prod(f["shape"])
        vals = struct.unpack_from("<" + str(cnt) + code, body, off)
        off += n * cnt
        out[f["name"]] = vals[0] if cnt == 1 else tuple(vals)
    return topic, out
