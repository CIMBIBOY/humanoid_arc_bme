"""Gate-triggered ZMQ start for the SONIC deploy (`--input-type zmq_manager`), the part of PROTOCOL.md section 1 that the
orchestrator did in the Isaac harness (handover/handover_sim.py: start message re-sent for 1 s, planner IDLE at 20 Hz).

Wire format copied from humanoid_arc_bme/onboard/runtime/groot_controller.py (which cites gear_sonic's
zmq_planner_sender.py and the deploy's zmq_manager.hpp): `[topic][1280-byte JSON header, NUL padded][little-endian payload]`;
topic `command` = u8 start, u8 stop, u8 planner; topic `planner` = i32 mode, f32[3] movement, f32[3] facing, f32 speed,
f32 height. The same builders drove the real deploy binary in agent 2's Isaac hand-overs. Our side BINDS a PUB socket
(default tcp://*:5556); the deploy connects to it (`--zmq-host <this machine> --zmq-port 5556`).

What it sends, and when:
  * from start(): planner IDLE (mode 0, no movement, facing (1,0,0)) at 20 Hz, so the link is up before the gate;
  * gate_opened(): `command start=1 stop=0 planner=1` at once and then at 10 Hz for 1 s (the deploy latches it during its
    0.5 s standing-start ramp and enters CONTROL at Init Done; SONIC's WAIT_FOR_CONTROL hold cannot keep a free robot up
    for more than about 1 s, PROTOCOL section 0);
  * cancel_start(): stops repeating the start (the runner took back over because SONIC did not write);
  * it NEVER sends stop=1 (= the deploy's 'O' damping: a plank fall on a standing robot).
connected() is True once a peer (the deploy's SUB socket) has connected to our port (ZMQ socket monitor: ACCEPTED, and
not since DISCONNECTED). PUB/SUB has no acknowledgement: a connected peer is the strongest confirmation available.
NOTHING HERE HAS RUN AGAINST THE DEPLOY ON THE ROBOT.
"""
from __future__ import annotations

import json
import struct
import threading
import time

HEADER_SIZE = 1280
MODE_IDLE = 0


def _header(fields: list) -> bytes:
    raw = json.dumps({"v": 1, "endian": "le", "count": 1, "fields": fields}, separators=(",", ":")).encode()
    return raw.ljust(HEADER_SIZE, b"\x00")


def command_message(start: bool, stop: bool, planner: bool) -> bytes:
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    return b"command" + _header(fields) + struct.pack("BBB", int(start), int(stop), int(planner))


def planner_idle_message() -> bytes:
    fields = [{"name": "mode", "dtype": "i32", "shape": [1]}, {"name": "movement", "dtype": "f32", "shape": [3]},
              {"name": "facing", "dtype": "f32", "shape": [3]}, {"name": "speed", "dtype": "f32", "shape": [1]},
              {"name": "height", "dtype": "f32", "shape": [1]}]
    payload = struct.pack("<i", MODE_IDLE) + struct.pack("<3f", 0, 0, 0) + struct.pack("<3f", 1, 0, 0) + struct.pack("<2f", -1, -1)
    return b"planner" + _header(fields) + payload


def decode(msg: bytes) -> tuple[str, dict]:
    import math
    topic = "command" if msg.startswith(b"command") else "planner" if msg.startswith(b"planner") else None
    if topic is None:
        raise ValueError("unknown topic")
    body = msg[len(topic):]
    hdr = json.loads(body[:HEADER_SIZE].rstrip(b"\x00"))
    off, out = HEADER_SIZE, {}
    for f in hdr["fields"]:
        code, n = {"u8": ("B", 1), "i32": ("i", 4), "f32": ("f", 4)}[f["dtype"]]
        cnt = math.prod(f["shape"])
        vals = struct.unpack_from("<" + str(cnt) + code, body, off)
        off += n * cnt
        out[f["name"]] = vals[0] if cnt == 1 else tuple(vals)
    return topic, out


class ZmqTransport:
    """PUB socket bound to tcp://<bind>:<port>, with a monitor for peer connections."""

    def __init__(self, port: int = 5556, bind: str = "*"):
        import zmq
        self.zmq = zmq
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SNDHWM, 100)
        self.mon = self.sock.get_monitor_socket(zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED)
        self.sock.bind(f"tcp://{bind}:{port}")
        self.peers = 0

    def poll_peers(self) -> int:
        from zmq.utils.monitor import recv_monitor_message
        while self.mon.poll(0):
            ev = recv_monitor_message(self.mon)["event"]
            if ev == self.zmq.EVENT_ACCEPTED:
                self.peers += 1
            elif ev == self.zmq.EVENT_DISCONNECTED:
                self.peers = max(0, self.peers - 1)
        return self.peers

    def send(self, msg: bytes):
        self.sock.send(msg, flags=self.zmq.NOBLOCK)

    def close(self):
        try:
            self.sock.disable_monitor()
        except Exception:  # noqa: BLE001
            pass
        self.mon.close(0)
        self.sock.close(0)


class SonicStarter:
    IDLE_HZ = 20.0
    START_HZ = 10.0
    START_S = 1.0

    def __init__(self, transport, clock=time.monotonic):
        self.tr = transport
        self.clock = clock
        self.lock = threading.RLock()   # one lock around decide AND send: ZMQ sockets are not thread-safe
        self.gate_t: float | None = None
        self.cancelled = False
        self.sent = {"command": 0, "planner": 0}
        self.first_start_t: float | None = None
        self.errors = 0
        self._next_idle = self._next_start = 0.0
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    # --- called by the runner (any thread)
    def gate_opened(self):
        with self.lock:
            if self.gate_t is None and not self.cancelled:
                self.gate_t = self.clock()
                self._next_start = 0.0
                self.pump()              # the first start goes out now, not on the next thread tick

    def cancel_start(self):
        with self.lock:
            self.cancelled = True

    def connected(self) -> bool:
        try:
            return self.tr.poll_peers() > 0
        except Exception:  # noqa: BLE001
            return False

    # --- sending
    def _send(self, msg: bytes, topic: str):
        try:
            self.tr.send(msg)
            self.sent[topic] += 1
        except Exception:  # noqa: BLE001 - counted; the next period tries again
            self.errors += 1

    def pump(self):
        """Send whatever is due now (the thread calls this every 5 ms; tests call it directly)."""
        with self.lock:                  # held through the sends: a cancel can never be followed by a start
            now = self.clock()
            start_due = (self.gate_t is not None and not self.cancelled and now - self.gate_t <= self.START_S + 1e-9
                         and now >= self._next_start)
            if start_due:
                self._next_start = now + 1.0 / self.START_HZ
                self._send(command_message(True, False, True), "command")
                if self.first_start_t is None:
                    self.first_start_t = now
            if now >= self._next_idle:
                self._next_idle = now + 1.0 / self.IDLE_HZ
                self._send(planner_idle_message(), "planner")

    def start(self):
        def loop():
            while not self._stop.wait(0.005):
                self.pump()
        self._th = threading.Thread(target=loop, name="sonic-start", daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(1.0)
        try:
            self.tr.close()
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> dict:
        return {"gate_t": self.gate_t, "first_start_t": self.first_start_t, "cancelled": self.cancelled, "sent": dict(self.sent),
                "errors": self.errors}


def deploy_pids(proc="/proc") -> list[int]:
    import os
    import re
    out = []
    for d in os.listdir(proc):
        if d.isdigit():
            try:
                cmd = open(f"{proc}/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if re.search(r"g1_deploy_onnx_ref", cmd) and "getup_runner" not in cmd:
                out.append(int(d))
    return out


def deploy_env_check(gate_file: str, pids: list[int] | None = None, proc="/proc") -> tuple[bool, str]:
    """PROTOCOL section 3.2: every running deploy process must have SONIC_START_GATE_FILE = our gate and
    SONIC_STANDING_START_RAMP_S in [0.5, 3]. Unreadable environ (another user, e.g. root under sudo) = not confirmed."""
    import os
    import re
    if pids is None:
        pids = deploy_pids(proc)
    if not pids:
        return False, "no g1_deploy_onnx_ref process found"
    for pid in pids:
        try:
            raw = open(f"{proc}/{pid}/environ", "rb").read()
        except OSError as e:
            return False, f"cannot read /proc/{pid}/environ ({e.strerror}); run the runner as the deploy's user (or both as root)"
        env = dict(kv.split("=", 1) for kv in raw.decode(errors="replace").split("\0") if "=" in kv)
        gate_env = env.get("SONIC_START_GATE_FILE", "")
        if not os.path.isabs(gate_env) or os.path.normpath(gate_env) != os.path.abspath(gate_file):
            return False, f"deploy pid {pid}: SONIC_START_GATE_FILE is {env.get('SONIC_START_GATE_FILE')!r}, not {gate_file!r}"
        try:
            ramp = float(env.get("SONIC_STANDING_START_RAMP_S", "nan"))
        except ValueError:
            ramp = float("nan")
        if not 0.5 <= ramp <= 3.0:
            return False, (f"deploy pid {pid}: SONIC_STANDING_START_RAMP_S is {env.get('SONIC_STANDING_START_RAMP_S')!r} "
                           "(needs 0.5-3; otherwise the STOCK ramp runs and the robot folds)")
    return True, f"deploy pid(s) {pids}: gate and standing-start ramp set"
