#!/usr/bin/env python3
"""Day-1 STOP / HOLD / deadman bench (checklist section 5, tests S-1..S-7) of OUR stack, with the SONIC deploy NOT running.

  python3 scripts/safety_bench.py --token-file ~/tok --deploy-not-running            # S-1..S-6
  python3 scripts/safety_bench.py --token-file ~/tok --deploy-not-running --allow-kill --serve-pid <pid>   # + S-7

It is a read-only ZMQ SUB sniffer (tcp://127.0.0.1:5556, the planner/command topics `serve --groot` publishes) plus an HTTP client of the
already running `serve` process (the operator UI API: /api/arm/request, /api/arm/confirm, /api/heartbeat, /api/stop, /api/disarm,
/api/reset_stop, /api/status). It never starts `serve`; it kills it only for S-7 (--allow-kill and --serve-pid, pid checked against
/api/status). Heartbeats come from their own thread (10 Hz). It prints a PASS/FAIL table, writes a JSON result file and exits 0 only
if S-1..S-6 all PASS (1 = a FAIL, 2 = could not run, 3 = nothing failed but a test was skipped).

SAFETY: tests that send a velocity command (0.1 m/s for at most 2 s) need --deploy-not-running. Without the flag S-3 is skipped and the
others run with a zero command (HOLD held, vx = 0). numpy-free; stdlib + zmq only (humanoid_arc_bme is used for decode_message when importable).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BANNER = """
################################################################################
#                                                                              #
#               SONIC DEPLOY MUST NOT BE RUNNING  (nothing may listen          #
#               on tcp://127.0.0.1:5556 except this bench's sniffer)           #
#               Robot on the gantry / powered down; E-stop within reach.       #
#                                                                              #
################################################################################"""
MOVE_VX, MOVE_S = 0.1, 2.0          # the ONLY velocity command this script ever sends: forward --s3-speed (default 0.1 m/s), at most 2 s
S3_SPEED_MAX = 0.5                  # hard cap of --s3-speed
MODE_IDLE = 0
HB_MODE = "teleop"


# ----------------------------------------------------------------------------------------------------------- decoding
def _load_decoder():
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from humanoid_arc_bme.onboard.runtime.groot_controller import decode_message
        return decode_message, "humanoid_arc_bme.onboard.runtime.groot_controller.decode_message"
    except Exception as e:  # noqa: BLE001
        return _fallback_decode, f"built-in fallback decoder (import failed: {type(e).__name__}: {e})"


def _fallback_decode(msg: bytes):
    import struct
    topic = "command" if msg.startswith(b"command") else "planner" if msg.startswith(b"planner") else None
    if topic is None:
        raise ValueError("unknown topic")
    body = msg[len(topic):]
    hdr = json.loads(body[:1280].rstrip(b"\x00"))
    off, out = 1280, {}
    sizes = {"u8": ("B", 1), "i32": ("i", 4), "f32": ("f", 4)}
    for f in hdr["fields"]:
        code, n = sizes[f["dtype"]]
        cnt = math.prod(f["shape"])
        vals = struct.unpack_from("<" + str(cnt) + code, body, off)
        off += n * cnt
        out[f["name"]] = vals[0] if cnt == 1 else tuple(vals)
    return topic, out


class Msg:
    __slots__ = ("t", "topic", "mode", "mv", "speed", "ub", "stop", "start", "err")

    def __init__(self, t, topic, f=None, err=None):
        f = f or {}
        self.t, self.topic, self.err = t, topic, err
        self.mode = f.get("mode")
        mv = f.get("movement")
        self.mv = tuple(mv) if isinstance(mv, (tuple, list)) else None
        self.speed = f.get("speed")
        self.ub = "upper_body_position" in f
        self.stop = f.get("stop")
        self.start = f.get("start")

    @property
    def planner(self):
        return self.topic == "planner"

    @property
    def moving(self):
        """A planner message that asks for motion: a non-IDLE mode or a non-zero movement vector."""
        if not self.planner:
            return False
        if self.mode is not None and self.mode != MODE_IDLE:
            return True
        return self.mv is not None and math.sqrt(sum(c * c for c in self.mv)) > 1e-6

    def row(self, t0=0.0):
        return [round(self.t - t0, 4), self.topic, self.mode, None if self.mv is None else [round(c, 4) for c in self.mv],
                self.speed if self.speed is None else round(float(self.speed), 4), self.ub, self.stop, self.start, self.err]


class Sniffer(threading.Thread):
    """Read-only SUB socket; records (monotonic receive time, topic, decoded fields)."""

    def __init__(self, endpoint: str, decode):
        super().__init__(name="zmq-sniffer", daemon=True)
        import zmq
        self._zmq = zmq
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVTIMEO, 20)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.connect(endpoint)
        self.decode = decode
        self.msgs: list[Msg] = []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                raw = self.sock.recv()
            except self._zmq.Again:
                continue
            except Exception:  # noqa: BLE001
                break
            t = time.monotonic()
            try:
                topic, f = self.decode(raw)
                self.msgs.append(Msg(t, topic, f))
            except Exception as e:  # noqa: BLE001
                self.msgs.append(Msg(t, "undecodable", err=f"{type(e).__name__}: {e}"))

    def mark(self) -> int:
        return len(self.msgs)

    def since(self, mark: int, t_from: float | None = None, t_to: float | None = None) -> list[Msg]:
        out = list(self.msgs[mark:])
        return [m for m in out if (t_from is None or m.t >= t_from) and (t_to is None or m.t <= t_to)]

    def last_t(self):
        return self.msgs[-1].t if self.msgs else None

    def close(self):
        self._halt.set()
        self.join(timeout=1.0)
        try:
            self.sock.close(0)
            self.ctx.term()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------------------------------------- HTTP
class Api:
    def __init__(self, base: str, token: str, client: str):
        self.base, self.token, self.client = base.rstrip("/"), token, client
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback only: never via a proxy

    def call(self, method: str, path: str, body=None, auth: bool = True, timeout: float = 3.0):
        hdr = {"Content-Type": "application/json", "X-Client": self.client}
        if auth:
            hdr["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body if body is not None else {}).encode() if method == "POST" else None
        req = urllib.request.Request(self.base + path, data=data, headers=hdr, method=method)
        try:
            with self.opener.open(req, timeout=timeout) as r:
                raw = r.read()
                code = r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read(), e.code
        except Exception as e:  # noqa: BLE001 - connection refused / timeout
            return 0, {"error": f"{type(e).__name__}: {e}"}
        try:
            return code, json.loads(raw or b"{}")
        except ValueError:
            return code, {"raw": raw[:200].decode("latin1")}

    def status(self):
        code, j = self.call("GET", "/api/status")
        return j if code == 200 else None


class Heartbeat(threading.Thread):
    """UI heartbeat from its own thread (>= 5 Hz needed to arm; 10 Hz default). `update` changes the payload and sends one at once."""

    def __init__(self, api: Api, hz: float):
        super().__init__(name="heartbeat", daemon=True)
        self.api, self.period = api, 1.0 / hz
        self.held, self.vx = False, 0.0
        self.paused = False
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.quit = False
        self.last_send = None          # monotonic time the last heartbeat REQUEST started (earlier than the server's receipt)
        self.ok_since = None           # start of the current run of accepted heartbeats
        self.last_ok = None
        self.sent = self.errors = 0
        self.last_error = None
        self.last_resp = None          # JSON of the last accepted heartbeat answer
        self.seq = int(time.time() * 1000)   # per-client monotonic heartbeat number; ms epoch base so a RESTARTED bench is never "older" than a previous run

    def _send(self):
        with self.lock:
            if self.paused:
                return
            t = time.monotonic()
            self.last_send = t
            self.seq += 1
            code, j = self.api.call("POST", "/api/heartbeat", {"held": self.held, "mode": HB_MODE, "vx": self.vx, "vy": 0.0, "wz": 0.0, "seq": self.seq},
                                    timeout=1.0)
            self.sent += 1
            if code == 200:
                self.last_ok = time.monotonic()
                self.last_resp = j
                if self.ok_since is None:
                    self.ok_since = t
            else:
                self.errors += 1
                self.ok_since = None
                self.last_error = f"HTTP {code}: {j}"

    def run(self):
        nxt = time.monotonic()
        while not self.quit:
            self._send()
            nxt += self.period
            d = nxt - time.monotonic()
            if d < -self.period:
                nxt = time.monotonic()
            self.wake.wait(max(0.0, d))
            self.wake.clear()

    def update(self, held: bool, vx: float = 0.0) -> float:
        """New payload, sent at once. Returns the monotonic time just before the request (the 'press' / 'release' instant)."""
        with self.lock:
            self.held, self.vx = held, float(vx)
        t = time.monotonic()
        self.wake.set()
        return t

    def pause(self):
        """Stop sending (after the request in flight). Returns the start time of the last heartbeat sent."""
        with self.lock:
            self.paused = True
            return self.last_send

    def resume(self):
        with self.lock:
            self.paused = False
            self.ok_since = None
        self.wake.set()

    def healthy_for(self) -> float:
        if self.ok_since is None or self.last_ok is None or time.monotonic() - self.last_ok > 0.5:
            return 0.0
        return time.monotonic() - self.ok_since


# ----------------------------------------------------------------------------------------------------------- results
class BenchError(Exception):
    pass


class Result:
    def __init__(self, tid: str, name: str):
        self.id, self.name = tid, name
        self.status = "SKIP"
        self.reason = ""
        self.checks: list[dict] = []
        self.meas: dict = {}
        self.detail: list[str] = []
        self.t_wall0 = None

    def check(self, name: str, ok: bool, value=None, limit=None):
        self.checks.append({"name": name, "ok": bool(ok), "value": value, "limit": limit})
        return ok

    def finish(self):
        self.status = "PASS" if self.checks and all(c["ok"] for c in self.checks) else "FAIL"
        return self

    def skip(self, why: str):
        self.status, self.reason = "SKIP", why
        return self

    def to_json(self):
        return {"id": self.id, "name": self.name, "status": self.status, "reason": self.reason, "checks": self.checks,
                "measurements": self.meas, "detail": self.detail}


def r3(x):
    return None if x is None else round(float(x), 3)


def stream_stats(msgs: list[Msg]) -> dict:
    ts = [m.t for m in msgs]
    if len(ts) < 2:
        return {"n": len(ts), "rate_hz": None, "max_gap_s": None, "span_s": 0.0}
    span = ts[-1] - ts[0]
    return {"n": len(ts), "rate_hz": (len(ts) - 1) / span if span > 0 else None, "max_gap_s": max(b - a for a, b in zip(ts, ts[1:])), "span_s": span}


def mode_runs(msgs: list[Msg], n: int = 20) -> str:
    """Observed mode of the last n messages as run-length text: 'planner:0x18 command:- x2'."""
    out, last = [], None
    for m in msgs[-n:]:
        key = f"{m.topic}:{'-' if m.mode is None else m.mode}"
        if out and last == key:
            out[-1][1] += 1
        else:
            out.append([key, 1])
        last = key
    return " ".join(f"{k}x{c}" for k, c in out) or "(no messages)"



# ----------------------------------------------------------------------------------------------------------- deploy guard
DEPLOY_NAME = "g1_deploy_onnx_ref"          # NOT pgrep -x: comm is cut at 15 chars; the /proc scan matches comm prefixes and argv0
DEPLOY_PREFIXES = ("g1_deploy", "gear_sonic_deploy")      # argv0 basename / comm (comm is cut at 15 chars: g1_deploy_onnx_)

CONFIRM_BANNER = """
################################################################################
#  --i-confirm-deploy-stopped: the bench could NOT verify (ss / /proc    #
#  missing or the endpoint is not local) that the SONIC deploy is stopped.       #
#  YOU are vouching for it. If the deploy is running, ARM can START THE POLICY   #
#  (start_control) and a velocity step WALKS THE ROBOT.                          #
################################################################################"""


class GuardRefused(BenchError):
    """The bench refuses to ARM / move: the deploy is (or may be) running, or start_control is unknown / true."""


def scan_processes(proc_root: str = "/proc"):
    """Process-name scan of /proc. Returns (hits [(pid, name)], readable)."""
    root = Path(proc_root)
    hits, n = [], 0
    try:
        entries = [e for e in root.iterdir() if e.name.isdigit()]
    except OSError:
        return [], False
    for e in entries:
        try:
            comm = (e / "comm").read_text().strip()
        except OSError:
            comm = ""
        try:
            argv0 = os.path.basename((e / "cmdline").read_bytes().split(b"\0")[0].decode("latin1"))
        except OSError:
            argv0 = ""
        n += 1
        for name in (comm, argv0):
            if name and (name == DEPLOY_NAME or name.startswith(DEPLOY_PREFIXES)):
                hits.append((int(e.name), name))
                break
    return hits, n > 0


def port_clients(port: int, ss: str = "ss"):
    """Established TCP connections whose peer port is `port` = SUB clients of the planner PUB. Returns a list of {"local", "pid"} or None when
    `ss` is missing/unusable. Both ends of a loopback connection show up; only the client end (peer port == port) is kept."""
    import re
    import shutil
    import subprocess
    if shutil.which(ss) is None:
        return None
    try:
        p = subprocess.run([ss, "-H", "-tnp", "state", "established", f"( sport = :{port} or dport = :{port} )"], capture_output=True, text=True,
                           timeout=5)
    except Exception:  # noqa: BLE001
        return None
    if p.returncode != 0:
        return None
    out = []
    for ln in p.stdout.splitlines():
        f = ln.split()
        if len(f) < 4:
            continue
        local, peer = f[2], f[3]
        if peer.rsplit(":", 1)[-1] == str(port):
            m = re.search(r"pid=(\d+)", ln)
            out.append({"local": local, "peer": peer, "pid": int(m.group(1)) if m else None})
    return out


def new_guard_state(port: int, ss: str = "ss") -> dict:
    """Call BEFORE the sniffer connects: the client ends already on the planner port (anybody else = the deploy?), by local address:port."""
    cl = port_clients(port, ss)
    return {"baseline": None if cl is None else [c["local"] for c in cl], "own": None}


def deploy_guard(a, state: dict | None = None, wait_own_s: float = 2.5, proc_root: str | None = None) -> dict:
    """Can we show that nothing but our own sniffer is connected to the planner port and no deploy process runs?
    The sniffer's own connection is identified WITHOUT relying on pids: it is the one client end that appeared after `state["baseline"]` was
    taken (before the sniffer connected); its local ip:port is then pinned, and from then on every client end with another local port is a
    foreign client. (pids from `ss -p`, when visible, are an extra cross-check.) A deploy that connects at exactly the same moment as the
    sniffer cannot be told apart when pids are hidden: two new ends = REFUSED (ambiguous).
    -> {"ok", "problems", "evidence", "needs_confirm", "tools_missing"}."""
    ev, problems, tools_missing = [], [], []
    zhost, _, zport = a.zmq.split("://", 1)[-1].rpartition(":")
    port, ss = int(zport), getattr(a, "ss_path", "ss")
    if not is_loopback(zhost):
        tools_missing.append("zmq endpoint is not local: ss and /proc on this host cannot see the deploy")
    st = state if state is not None else new_guard_state(port, ss)
    if st["baseline"] is None:
        tools_missing.append("`ss` not available")
    else:
        end = time.monotonic() + wait_own_s
        cl = []
        while True:
            cl = port_clients(port, ss)
            if cl is None:
                tools_missing.append("`ss` failed")
                break
            if st["own"] is None:
                new = [c for c in cl if c["local"] not in st["baseline"]]
                known = [c for c in new if c["pid"] is not None]
                cands = [c for c in new if c["pid"] == os.getpid()] if known else new
                if len(cands) == 1:
                    st["own"] = cands[0]["local"]
                elif len(cands) > 1:
                    problems.append(f"{len(cands)} new clients appeared on :{port} together: cannot tell which one is this bench's sniffer")
                    break
            if st["own"] is not None or time.monotonic() >= end:
                break
            time.sleep(0.1)
        if cl is not None:
            others = [c for c in cl if c["local"] != st["own"]]
            ev.append(f"connections to :{port}: {len(cl)} client end(s); own sniffer {st['own']}; others {len(others)}; "
                      f"before the sniffer connected: {len(st['baseline'])}")
            for c in others:
                problems.append(f"another client is connected to the planner port :{port} (local {c['local']}, pid {c['pid']}): the deploy may be running")
            mine = [c for c in cl if c["local"] == st["own"]]
            if st["own"] is None:
                problems.append(f"this bench's own sniffer is not connected to :{port} (is `serve --groot` publishing there?): cannot show the port is clean")
            elif mine and mine[0]["pid"] is not None and mine[0]["pid"] != os.getpid():
                problems.append(f"the connection taken for the sniffer belongs to pid {mine[0]['pid']}, not to this bench")
    hits, readable = scan_processes(proc_root or "/proc")
    ev.append(f"process scan: {len(hits)} deploy process(es){'' if readable else ' (/proc not readable)'}")
    for pid, name in hits:
        problems.append(f"deploy process running: pid {pid} {name}")
    if not readable:
        tools_missing.append("/proc not readable")
    ok = not problems and (not tools_missing or bool(getattr(a, "i_confirm_deploy_stopped", False)))
    if tools_missing and not problems:
        ev.append("checks incomplete: " + "; ".join(tools_missing) + (" -> accepted because of --i-confirm-deploy-stopped"
                  if ok else " -> REFUSED: pass --i-confirm-deploy-stopped after checking yourself"))
    return {"ok": ok, "problems": problems, "evidence": ev, "needs_confirm": bool(tools_missing) and not problems, "tools_missing": tools_missing}


# ----------------------------------------------------------------------------------------------------------- bench
class Bench:
    def __init__(self, a, api: Api, sniffer: Sniffer, hb: Heartbeat):
        self.a, self.api, self.sn, self.hb = a, api, sniffer, hb
        self.t0 = time.monotonic()
        self.events: list[dict] = []
        self.countdown_done = False
        self.guard_info = None
        self.gs = None                                # guard state (baseline of planner-port clients before the sniffer connected)
        self.guard_printed = False
        self.proc_root = getattr(a, "proc_root", None)

    def ev(self, name: str, **kw):
        self.events.append({"t": r3(time.monotonic() - self.t0), "event": name, **kw})

    # ---- helpers
    def sleep_until(self, t):
        d = t - time.monotonic()
        if d > 0:
            time.sleep(d)

    def wait_quiet(self, quiet_s: float, max_s: float):
        """Wait until the sniffer saw nothing for quiet_s (the IDLE burst is over) or max_s passed."""
        end = time.monotonic() + max_s
        while time.monotonic() < end:
            lt = self.sn.last_t()
            if lt is None or time.monotonic() - lt >= quiet_s:
                return True
            time.sleep(0.05)
        return False

    def settle(self):
        """Back to a clean disarmed state: input released, disarm, reset a latched STOP, let the post-disarm burst pass."""
        self.hb.resume()
        self.hb.update(False, 0.0)
        st = self.api.status()
        if st and st["supervisor"]["state"] == "armed":
            self.api.call("POST", "/api/disarm")
            self.ev("cleanup_disarm")
        st = self.api.status()
        if st and st["supervisor"]["stop_latched"]:
            self.api.call("POST", "/api/reset_stop")
            self.ev("cleanup_reset_stop")
        if self.a.idle_after_stop == "burst":
            self.wait_quiet(self.a.idle_burst_s + 0.4, self.a.idle_burst_s + 4.0)
        else:                                         # the stand hold may stream for ever: just let the first second pass
            time.sleep(min(1.5, self.a.idle_burst_s + 0.5))

    def arm(self) -> float:
        """Select the controller, request + type the ARM code, confirm. Heartbeats (released) must already be flowing. Returns t of arming."""
        a = self.a
        self.check_deploy_stopped()                   # ARM sends command(start_control): never with a deploy that may be listening
        self.hb.update(False, 0.0)
        end = time.monotonic() + 5.0
        while self.hb.healthy_for() < 1.3 and time.monotonic() < end:
            time.sleep(0.05)
        if self.hb.healthy_for() < 1.3:
            raise BenchError(f"heartbeats are not being accepted (last error: {self.hb.last_error})")
        code, j = self.api.call("POST", "/api/controller", {"name": a.controller})
        if code != 200:
            raise BenchError(f"cannot select controller {a.controller!r}: HTTP {code} {j} (is serve running with --groot?)")
        code, j = self.api.call("POST", "/api/arm/request")
        if code != 200 or "code" not in j:
            raise BenchError(f"arm request refused: HTTP {code} {j}")
        t = time.monotonic()
        code, j = self.api.call("POST", "/api/arm/confirm", {"text": f"ARM {j['code']}"}, timeout=5.0)
        if code != 200:
            st = self.api.status() or {}
            failed = [c["name"] + ": " + c["detail"] for c in st.get("preflight", []) if c.get("required", True) and c.get("status") != "ok"]
            raise BenchError(f"arm refused: HTTP {code} {j.get('reason', j)}; failing preflight: {failed}")
        t = time.monotonic()
        self.ev("armed")
        time.sleep(0.35)                              # released heartbeats after arming clear 'need_neutral'
        return t

    def check_deploy_stopped(self):
        g = deploy_guard(self.a, state=self.gs, proc_root=self.proc_root)
        self.guard_info = g
        self.ev("deploy_guard", ok=g["ok"], problems=g["problems"], evidence=g["evidence"])
        if not self.guard_printed:
            self.guard_printed = True
            for e in g["evidence"]:
                print("  deploy guard: " + e)
            if g["ok"] and g["tools_missing"]:
                print(CONFIRM_BANNER)
        if not g["ok"]:
            raise GuardRefused("REFUSED to ARM: " + ("; ".join(g["problems"]) if g["problems"] else
                                                      "cannot verify the deploy is stopped (" + "; ".join(g["tools_missing"]) + "): pass --i-confirm-deploy-stopped"))

    def start_control_state(self):
        """True / False / None (unknown): status controller_status.start_control, or a command(start=1) the sniffer has seen."""
        if any(m.topic == "command" and m.start for m in self.sn.msgs):
            return True
        st = self.api.status() or {}
        v = (st.get("controller_status") or {}).get("start_control")
        return v if isinstance(v, bool) else None

    def need_motion(self, r: Result) -> bool:
        if self.a.deploy_not_running:
            sc = self.start_control_state()
            if sc is True and not self.a.allow_start_control:
                raise GuardRefused("REFUSED motion step: groot start_control is TRUE (ARM would start the policy). Set groot.start_control: false, "
                                   "or --allow-start-control if the deploy is verified stopped and you accept it")
            if sc is None and not self.a.assume_start_control_false:
                raise GuardRefused("REFUSED motion step: /api/status does not report controller_status.start_control. Check config/robot_runtime.yaml "
                                   "groot.start_control: false yourself and pass --assume-start-control-false")
            self.check_deploy_stopped()
            if not self.countdown_done and self.a.countdown_s > 0:
                print(BANNER)
                print(f"  velocity test {r.id} starts in {self.a.countdown_s:.0f} s (Ctrl-C aborts; 0.1 m/s for <= 2 s)", flush=True)
                time.sleep(self.a.countdown_s)
            self.countdown_done = True
            return True
        return False

    def hold(self, motion: bool) -> float:
        return self.hb.update(True, self.a.s3_speed if motion else 0.0)

    def release(self) -> float:
        return self.hb.update(False, 0.0)

    # ---- shared checks
    def check_safe_messages(self, r: Result, msgs: list[Msg], label: str, post: list[Msg] | None = None):
        """After a STOP/deadman (`post`: the messages after it; default all): only zero-movement IDLE planner messages, no upper-body
        fields, never stop=1 (checked over every message `msgs` of the test)."""
        planners = [m for m in (msgs if post is None else post) if m.planner]
        r.check(f"{label}: only IDLE / zero-movement planner messages", all(not m.moving for m in planners),
                sum(1 for m in planners if m.moving), 0)
        r.check(f"{label}: no upper_body_position field", not any(m.ub for m in msgs), sum(1 for m in msgs if m.ub), 0)
        r.check(f"{label}: no control-stop (stop=1) message", not any(m.stop for m in msgs if m.topic == "command"),
                sum(1 for m in msgs if m.topic == "command" and m.stop), 0)
        r.check(f"{label}: all messages decodable", not any(m.topic == "undecodable" for m in msgs),
                sum(1 for m in msgs if m.topic == "undecodable"), 0)

    def check_after_trip(self, r: Result, t_ref: float, mark: int, tag: str, t_lat_ref: float | None = None, lat_limit: float | None = None):
        """The behaviour after a STOP / deadman disarm, per --idle-after-stop. t_ref = when the trip happened (burst clock);
        t_lat_ref = the instant the latencies are measured from (the last heartbeat for the deadman; default t_ref). Waits for the window."""
        a = self.a
        t_lat_ref = t_ref if t_lat_ref is None else t_lat_ref
        lim_first = a.first_idle_s if lat_limit is None else lat_limit
        lim_zero = a.zero_s if lat_limit is None else lat_limit
        win = a.idle_burst_s * (1 + a.burst_tol) + 2.0
        self.sleep_until(t_ref + win + 0.1)
        msgs = self.sn.since(mark, t_from=min(t_ref, t_lat_ref))
        allm = self.sn.since(mark)
        planners = [m for m in msgs if m.planner]
        cut = t_ref + a.idle_burst_s * (1 + a.burst_tol)
        late = [m for m in msgs if m.t > cut]
        main = [m for m in msgs if m.t <= cut]
        first_idle = next((m for m in planners if not m.moving), None)
        last_moving = max((m.t for m in planners if m.moving), default=None)
        t_zero = None
        if last_moving is not None:
            nxt = next((m for m in planners if m.t > last_moving and not m.moving), None)
            t_zero = None if nxt is None else nxt.t
        elif first_idle is not None:
            t_zero = first_idle.t
        fi = None if first_idle is None else max(0.0, first_idle.t - t_lat_ref)
        tz = None if t_zero is None else max(0.0, t_zero - t_lat_ref)
        r.meas[f"{tag}_first_idle_s"] = r3(fi)
        r.meas[f"{tag}_zero_movement_s"] = r3(tz)
        r.check(f"{tag}: first IDLE within {lim_first:.2f} s", fi is not None and fi <= lim_first, r3(fi), lim_first)
        r.check(f"{tag}: zero movement within {lim_zero:.2f} s", tz is not None and tz <= lim_zero, r3(tz), lim_zero)
        pl_main = [m for m in main if m.planner]
        bs = stream_stats(pl_main)
        ls = stream_stats([m for m in msgs if m.planner])
        kind = "stream" if late else "burst"
        r.meas[f"{tag}_idle_after_stop_seen"] = kind
        r.meas[f"{tag}_last_msg_after_ref_s"] = r3(max((m.t for m in msgs), default=t_ref) - t_ref)
        r.meas[f"{tag}_last20_modes"] = mode_runs(allm, 20)
        r.detail.append(f"{tag}: observed after the trip: {kind.upper()}; last 20 messages (mode): {mode_runs(allm, 20)}")
        want = a.idle_after_stop
        r.check(f"{tag}: post-trip behaviour is allowed ({want}); seen {kind}", want == "either" or want == kind, kind, want)
        lo, hi = a.idle_rate_hz * (1 - a.rate_tol), a.idle_rate_hz * (1 + a.rate_tol)
        if kind == "burst":
            dur = max((m.t for m in main), default=t_ref) - t_ref
            r.meas[f"{tag}_burst_s"] = r3(dur)
            r.meas[f"{tag}_burst_rate_hz"] = r3(bs["rate_hz"])
            r.meas[f"{tag}_burst_n"] = bs["n"]
            r.check(f"{tag}: IDLE burst lasts ~{a.idle_burst_s:.1f} s (+-{a.burst_tol * 100:.0f}%)",
                    a.idle_burst_s * (1 - a.burst_tol) <= dur <= a.idle_burst_s * (1 + a.burst_tol), r3(dur),
                    [r3(a.idle_burst_s * (1 - a.burst_tol)), r3(a.idle_burst_s * (1 + a.burst_tol))])
            r.check(f"{tag}: burst rate ~{a.idle_rate_hz:.0f} Hz", bs["rate_hz"] is not None and lo <= bs["rate_hz"] <= hi,
                    r3(bs["rate_hz"]), [lo, hi])
            r.check(f"{tag}: silence after the burst", not late, len(late), 0)
        else:
            end_gap = (t_ref + win) - max(m.t for m in msgs)
            r.meas[f"{tag}_stream_rate_hz"] = r3(ls["rate_hz"])
            r.meas[f"{tag}_stream_max_gap_s"] = r3(ls["max_gap_s"])
            r.check(f"{tag}: IDLE keeps streaming at ~{a.idle_rate_hz:.0f} Hz", ls["rate_hz"] is not None and lo <= ls["rate_hz"] <= hi,
                    r3(ls["rate_hz"]), [lo, hi])
            r.check(f"{tag}: stream has no gap > {a.max_gap_s:.2f} s", ls["max_gap_s"] is not None and ls["max_gap_s"] <= a.max_gap_s,
                    r3(ls["max_gap_s"]), a.max_gap_s)
            r.check(f"{tag}: stream still running at the end of the window", end_gap <= a.max_gap_s, r3(end_gap), a.max_gap_s)
        self.check_safe_messages(r, allm, tag, post=[m for m in msgs if t_zero is None or m.t >= t_zero])   # after zero movement: never moves again
        return msgs

    # ---- tests
    def s1(self) -> Result:
        a = self.a
        r = Result("S-1", f"disarmed {a.s1_seconds:.0f} s: no traffic")
        self.settle()
        mark = self.sn.mark()
        st = self.api.status()
        r.check("serve is DISARMED", bool(st) and st["supervisor"]["state"] == "disarmed", st and st["supervisor"]["state"], "disarmed")
        time.sleep(a.s1_seconds)
        msgs = self.sn.since(mark)
        r.meas["messages"] = len(msgs)
        r.meas["last20_modes"] = mode_runs(msgs, 20)
        if a.idle_after_stop == "burst":
            r.check("no messages on the planner/command topics", len(msgs) == 0, len(msgs), 0)
        else:   # a stand hold may stream IDLE even when disarmed: allowed, but then it must be safe
            self.check_safe_messages(r, msgs, "S-1")
            r.meas["idle_after_stop_seen"] = "stream" if msgs else "silent"
            r.detail.append(f"S-1: {len(msgs)} messages while disarmed; last 20 (mode): {mode_runs(msgs, 20)}")
        return r.finish()

    def s2(self) -> Result:
        a = self.a
        r = Result("S-2", f"ARM, HOLD not pressed, {a.s2_seconds:.0f} s: IDLE only")
        self.settle()
        mark = self.sn.mark()
        t_arm = self.arm()
        t_end = t_arm + a.s2_seconds
        self.sleep_until(t_end)
        msgs = self.sn.since(mark, t_from=t_arm)
        allm = self.sn.since(mark)
        pl = [m for m in msgs if m.planner]
        s = stream_stats(pl)
        r.meas.update(planner_n=len(pl), rate_hz=r3(s["rate_hz"]), max_gap_s=r3(s["max_gap_s"]), last20_modes=mode_runs(allm, 20))
        lo, hi = a.idle_rate_hz * (1 - a.rate_tol), a.idle_rate_hz * (1 + a.rate_tol)
        r.check("planner messages are streaming", len(pl) >= 5, len(pl), ">= 5")
        r.check(f"rate ~{a.idle_rate_hz:.0f} Hz", s["rate_hz"] is not None and lo <= s["rate_hz"] <= hi, r3(s["rate_hz"]), [lo, hi])
        self.check_safe_messages(r, allm, "S-2")
        r.detail.append(f"S-2: last 20 messages (mode): {mode_runs(allm, 20)}; command messages: "
                        f"{[(round(m.t - t_arm, 2), m.start, m.stop) for m in allm if m.topic == 'command']} (t after arm, start, stop)")
        return r.finish()

    def s3(self) -> Result:
        a = self.a
        r = Result("S-3", "HOLD + 0.1 m/s forward 2 s, release")
        if not self.need_motion(r):
            return r.skip("needs --deploy-not-running (sends a velocity step)")
        self.settle()
        mark = self.sn.mark()
        self.arm()
        t_hold = self.hold(True)
        time.sleep(MOVE_S)
        t_rel = self.release()
        time.sleep(1.5)
        msgs = self.sn.since(mark)
        pl = [m for m in msgs if m.planner]
        mov = [m for m in pl if m.moving]
        r.meas["moving_messages"] = len(mov)
        r.check("motion was requested while HOLD was held", len(mov) >= 5, len(mov), ">= 5")
        before = [m for m in mov if m.t < t_hold]
        r.check("no movement before HOLD", not before, len(before), 0)
        after = [m for m in mov if m.t > t_rel + a.release_zero_s]
        r.check(f"no movement later than {a.release_zero_s:.2f} s after release", not after, len(after), 0)
        if mov:
            last = max(m.t for m in mov)
            nxt = next((m for m in pl if m.t > last and not m.moving), None)
            lat = None if nxt is None else max(0.0, nxt.t - t_rel)
            r.meas["release_to_zero_s"] = r3(lat)
            r.check(f"release -> zero movement <= {a.release_zero_s:.2f} s", lat is not None and lat <= a.release_zero_s, r3(lat), a.release_zero_s)
            sp = max((abs(m.speed) for m in mov if m.speed is not None), default=0.0)
            r.meas["max_speed_mps"] = r3(sp)
            r.check(f"speed field never above {a.s3_speed} m/s (+10%)", sp <= a.s3_speed * 1.1 + 1e-6, r3(sp), a.s3_speed * 1.1)
            r.meas["first_motion_after_hold_s"] = r3(min(m.t for m in mov) - t_hold)
        else:
            r.check(f"release -> zero movement <= {a.release_zero_s:.2f} s", False, None, a.release_zero_s)
            r.detail.append(f"S-3: no motion seen at {a.s3_speed} m/s: below the controller's min_walk_speed dead band? (real robot: use --s3-speed 0.35)")
        self.check_safe_messages_nonstop(r, msgs, "S-3")
        r.meas["last20_modes"] = mode_runs(msgs, 20)
        return r.finish()

    def check_safe_messages_nonstop(self, r: Result, msgs: list[Msg], label: str):
        r.check(f"{label}: no control-stop (stop=1) message", not any(m.stop for m in msgs if m.topic == "command"), 0, 0)
        r.check(f"{label}: no upper_body_position field", not any(m.ub for m in msgs), 0, 0)

    def _stop_test(self, tid: str, with_token: bool) -> Result:
        a = self.a
        r = Result(tid, "STOP while armed" + (" (with token)" if with_token else " (/api/stop, no token)"))
        self.settle()
        motion = self.need_motion(r)
        mark = self.sn.mark()
        self.arm()
        if motion:
            self.hold(True)
            time.sleep(1.0)
        else:
            self.hold(False)
            time.sleep(0.6)
        st = self.api.status()
        r.check("armed before STOP", bool(st) and st["supervisor"]["state"] == "armed", st and st["supervisor"]["state"], "armed")
        t_stop = time.monotonic()
        code, j = self.api.call("POST", "/api/stop", auth=with_token)
        t_resp = time.monotonic()
        self.ev("stop", token=with_token, http=code)
        r.meas.update(stop_http=code, stop_http_s=r3(t_resp - t_stop), moving_before_stop=motion)
        r.check("POST /api/stop answered 200 ok", code == 200 and j.get("ok") is True, code, 200)
        r.check("stop confirmed (state != armed)", bool(j.get("confirmed")) and j.get("state") != "armed", j.get("state"), "disarmed")
        st = self.api.status()
        r.check("STOP LATCHED in /api/status", bool(st) and st["supervisor"]["stop_latched"], st and st["supervisor"]["stop_latched"], True)
        self.hb.update(False, 0.0)
        self.check_after_trip(r, t_stop, mark, "STOP")
        return r.finish()

    def s4(self):
        return self._stop_test("S-4", True)

    def s5(self):
        return self._stop_test("S-5", False)

    def s6(self) -> Result:
        a = self.a
        r = Result("S-6", "deadman: heartbeats stop while HOLD is held")
        self.settle()
        motion = self.need_motion(r)
        mark = self.sn.mark()
        self.arm()
        self.stale_seq_check(r, motion)
        self.hold(motion)
        time.sleep(1.0)
        st = self.api.status()
        sup = st["supervisor"] if st else {}
        r.check("armed and HOLD held before the heartbeats stop", bool(st) and sup["state"] == "armed" and sup["held"],
                st and (sup["state"], sup["held"]), ("armed", True))
        detected = sup.get("deadman_action")
        expected = detected if a.deadman_action == "either" else a.deadman_action
        r.meas["deadman_action_reported"] = detected
        if a.deadman_action != "either" and detected is not None:
            r.check(f"serve reports deadman_action={a.deadman_action}", detected == a.deadman_action, detected, a.deadman_action)
        t_last = self.hb.pause()                      # start of the last heartbeat request = the deadman clock (conservative)
        lim = a.deadman_s + a.deadman_margin_s
        t_seen, seen, st = None, None, None
        end = time.monotonic() + lim + 1.5
        while time.monotonic() < end:
            st = self.api.status()
            sp = st["supervisor"] if st else {}
            if sp.get("state") == "disarmed":
                t_seen, seen = time.monotonic(), "disarm"
                break
            if sp.get("inhibited"):
                t_seen, seen = time.monotonic(), "inhibit"
                break
            time.sleep(0.01)
        self.ev("deadman", seen=seen)
        r.meas["deadman_action_seen"] = seen
        r.check("heartbeat loss was acted on (disarm or inhibit)", seen is not None, seen, "disarm|inhibit")
        if expected is not None:
            r.check(f"deadman action is {expected}", seen == expected, seen, expected)
        if seen == "inhibit":
            self._s6_inhibit(r, mark, t_last, t_seen, lim, motion)
        else:
            d = None if t_seen is None else t_seen - t_last
            reason = (st or {}).get("supervisor", {}).get("reason")
            r.meas.update(last_heartbeat_to_disarm_s=r3(d), disarm_reason=reason)
            r.check(f"disarmed <= {a.deadman_s:.2f} s deadman + {a.deadman_margin_s:.2f} s margin after the last heartbeat",
                    d is not None and d <= lim, r3(d), lim)
            r.check("disarm reason is deadman_timeout", bool(reason) and str(reason).startswith("deadman_timeout"), reason, "deadman_timeout")
            r.check("deadman disarm is not a latched STOP (informational: expected not latched)", bool(st) and not st["supervisor"]["stop_latched"],
                    st and st["supervisor"]["stop_latched"], False)
            t_ref = t_seen if t_seen is not None else t_last + a.deadman_s
            self.check_after_trip(r, t_ref, mark, "deadman", t_lat_ref=t_last, lat_limit=lim)
        return r.finish()

    def stale_seq_check(self, r: Result, motion: bool):
        """S-6 sub-check (armed, before the deadman test): after a RELEASE a stale / out-of-order heartbeat with held=true (old seq) must not
        start motion. Needs the server to report `heartbeat_seq` (status top level or supervisor); else skipped with a note."""
        a = self.a
        st = self.api.status() or {}
        if "heartbeat_seq" not in st and "heartbeat_seq" not in st.get("supervisor", {}) and not getattr(a, "force_stale_seq_check", False):
            r.detail.append("S-6 stale-seq sub-check SKIPPED: this server does not report heartbeat_seq")
            r.meas["stale_seq_check"] = "skipped (no heartbeat_seq in /api/status)"
            return
        v = a.s3_speed if motion else 0.0
        self.hb.update(False, 0.0)
        time.sleep(0.4)
        self.hb.pause()                               # manual heartbeats for ~0.6 s; a DROPPED stale frame does not feed the deadman, so a fresh
        seq = self.hb.seq                             # released heartbeat (new, higher seq) follows every stale one (gap <= 0.1 s < deadman)
        nxt = seq + 1
        c0, j0 = self.api.call("POST", "/api/heartbeat", {"held": False, "mode": HB_MODE, "vx": 0.0, "vy": 0.0, "wz": 0.0, "seq": nxt}, timeout=1.0)
        stale = []
        m2 = self.sn.mark()
        for _ in range(5):                            # stale: seq of BEFORE the release, held=true, motion requested
            time.sleep(0.05)
            stale.append(self.api.call("POST", "/api/heartbeat", {"held": True, "mode": HB_MODE, "vx": v, "vy": 0.0, "wz": 0.0, "seq": seq}, timeout=1.0))
            time.sleep(0.05)
            nxt += 1
            self.api.call("POST", "/api/heartbeat", {"held": False, "mode": HB_MODE, "vx": 0.0, "vy": 0.0, "wz": 0.0, "seq": nxt}, timeout=1.0)
        self.hb.seq = nxt                             # ONE monotonic counter: normal heartbeats continue above the highest seq ever sent
        self.hb.held, self.hb.vx = False, 0.0
        self.hb.resume()
        time.sleep(0.3)
        ok_resp = all(c != 200 or j.get("stale_seq") is True or (list(j.get("target", [1])) == [0.0, 0.0, 0.0] and not j.get("held")) for c, j in stale)
        moved = sum(1 for m in self.sn.since(m2) if m.moving)
        st2 = self.api.status() or {}
        seq_now = st2.get("heartbeat_seq", st2.get("supervisor", {}).get("heartbeat_seq"))
        r.meas["stale_seq_check"] = {"stale_codes": [c for c, _ in stale], "moving_messages": moved, "heartbeat_seq_after": seq_now, "sent_release_seq": seq + 1, "highest_seq_sent": nxt}
        r.check("S-6 stale heartbeat (held=true, old seq) after a release: rejected or zero target", c0 == 200 and ok_resp, [c for c, _ in stale], "rejected / target 0")
        r.check("S-6 stale heartbeat: no motion message", moved == 0, moved, 0)
        r.check("S-6 stale heartbeat: server heartbeat_seq did not go back", seq_now is None or seq_now >= nxt, seq_now, f">= {nxt}")
        if not motion:
            r.detail.append("S-6 stale-seq sub-check ran with vx=0 (no --deploy-not-running): weak, only the seq handling is exercised")

    def _s6_inhibit(self, r: Result, mark: int, t_last: float, t_seen: float, lim: float, motion: bool):
        """deadman_action=inhibit: zero + IDLE at once, STAY ARMED, a late held=true heartbeat must not move, motion only after held=false."""
        a = self.a
        sp = lambda: (self.api.status() or {}).get("supervisor", {})   # noqa: E731
        self.sleep_until(t_last + 1.4)                # observation window with no heartbeat at all
        st = self.api.status() or {}
        s = st.get("supervisor", {})
        win_msgs = self.sn.since(mark)
        modes20 = mode_runs(win_msgs, 20)
        msgs = [m for m in win_msgs if m.t >= t_last]
        pl = [m for m in msgs if m.planner]
        last_mov = max((m.t for m in pl if m.moving), default=None)
        nxt = next((m for m in pl if (last_mov is None or m.t > last_mov) and not m.moving), None)
        lat = None if nxt is None else max(0.0, nxt.t - t_last)
        r.meas.update(last_heartbeat_to_inhibit_s=r3(t_seen - t_last), first_idle_s=r3(lat), last20_modes=modes20)
        r.check(f"first IDLE <= {a.deadman_s:.2f} s + {a.deadman_margin_s:.2f} s margin after the last heartbeat", lat is not None and lat <= lim,
                r3(lat), lim)
        r.check(f"inhibit seen <= {lim:.2f} s after the last heartbeat", t_seen - t_last <= lim, r3(t_seen - t_last), lim)
        r.check("supervisor stays ARMED", s.get("state") == "armed", s.get("state"), "armed")
        r.check("status shows inhibited + 'NO HEARTBEAT' message", bool(s.get("inhibited")) and "NO HEARTBEAT" in str(s.get("inhibit_message")),
                [s.get("inhibited"), s.get("inhibit_message")], "inhibited")
        age = st.get("heartbeat_age_ms")
        r.check("status heartbeat_age_ms > deadman_timeout_s", age is not None and age > 1000 * st.get("deadman_timeout_s", a.deadman_s), age, a.deadman_s * 1000)
        r.check("heartbeat_lost event logged", any(e.get("event") == "heartbeat_lost" for e in st.get("events", [])), None, "present")
        after = [m for m in pl if nxt is not None and m.t >= nxt.t]
        r.check("planner stream stays IDLE after the loss", bool(after) and not any(m.moving for m in after), sum(1 for m in after if m.moving), 0)
        ss = stream_stats(after)
        lo, hi = a.idle_rate_hz * (1 - a.rate_tol), a.idle_rate_hz * (1 + a.rate_tol)
        r.check("IDLE keeps streaming at ~20 Hz while inhibited", ss["rate_hz"] is not None and lo <= ss["rate_hz"] <= hi, r3(ss["rate_hz"]), [lo, hi])
        self.check_safe_messages(r, win_msgs, "inhibit", post=after)
        # the late heartbeat with held=true must NOT start motion (after the loss a RELEASED heartbeat is needed first)
        v = a.s3_speed if motion else 0.0
        m2 = self.sn.mark()
        self.hb.held, self.hb.vx = True, v
        self.hb.resume()
        time.sleep(0.8)
        resp = self.hb.last_resp or {}
        r.check("late heartbeat held=true: applied target is zero, need_neutral", list(resp.get("target", [1])) == [0.0, 0.0, 0.0] and bool(resp.get("need_neutral")),
                resp, "target 0, need_neutral")
        r.check("late heartbeat held=true: no motion message", not any(m.moving for m in self.sn.since(m2)), sum(1 for m in self.sn.since(m2) if m.moving), 0)
        s = sp()
        r.check("still armed, no longer inhibited after the heartbeat is back", s.get("state") == "armed" and not s.get("inhibited"),
                [s.get("state"), s.get("inhibited")], ["armed", False])
        r.check("heartbeat_back event logged", any(e.get("event") == "heartbeat_back" for e in (self.api.status() or {}).get("events", [])), None, "present")
        self.hb.update(False, 0.0)                    # released heartbeat: motion allowed again
        time.sleep(0.4)
        resp = self.hb.last_resp or {}
        r.check("after held=false heartbeat: need_neutral cleared", resp.get("need_neutral") is False, resp.get("need_neutral"), False)
        if motion:
            m3 = self.sn.mark()
            self.hb.update(True, v)
            time.sleep(1.6)                           # ramp (0.5 m/s^2) has to cross the walking dead band
            n = sum(1 for m in self.sn.since(m3) if m.moving)
            self.hb.update(False, 0.0)
            r.check("motion accepted again after the released heartbeat", n >= 3, n, ">= 3")
        else:
            r.detail.append("S-6: 'motion accepted again' not tested (needs --deploy-not-running)")
        r.detail.append(f"S-6 inhibit: last 20 messages (mode) at the end of the loss window: {modes20}")

    def s7(self) -> Result:
        a = self.a
        r = Result("S-7", "kill -9 serve while armed")
        if not a.allow_kill or not a.serve_pid:
            return r.skip("needs --allow-kill and --serve-pid (off by default)")
        st = self.api.status()
        if not st or st.get("pid") != a.serve_pid:
            r.check("--serve-pid matches the pid serve reports in /api/status", False, st and st.get("pid"), a.serve_pid)
            return r.finish()
        self.settle()
        self.arm()
        self.hold(False)
        time.sleep(1.0)
        mark = self.sn.mark()
        t_kill = time.monotonic()
        os.kill(a.serve_pid, signal.SIGKILL)
        self.ev("kill -9", pid=a.serve_pid)
        time.sleep(a.kill_window_s)
        msgs = self.sn.since(mark)
        last = max((m.t for m in msgs), default=t_kill)
        lat = max(0.0, last - t_kill)
        r.meas.update(kill_to_last_message_s=r3(lat), messages_after_kill=len(msgs),
                      worst_case_deploy_idle_s=r3(lat + a.planner_timeout_s), last20_modes=mode_runs(msgs, 20))
        r.check(f"messages stop <= {a.kill_stop_s:.2f} s after kill -9", lat <= a.kill_stop_s, r3(lat), a.kill_stop_s)
        r.check("silence for the rest of the window", (t_kill + a.kill_window_s) - last >= a.kill_window_s - a.kill_stop_s - 0.05,
                r3(t_kill + a.kill_window_s - last), f">= {a.kill_window_s - a.kill_stop_s:.2f}")
        r.check("no motion message after the kill", not any(m.moving for m in msgs), sum(1 for m in msgs if m.moving), 0)
        r.detail.append(f"S-7: worst-case stop latency = kill->last message {lat:.3f} s + deploy PLANNER_TIMEOUT {a.planner_timeout_s:.1f} s "
                        f"= {lat + a.planner_timeout_s:.3f} s (the deploy then falls back to IDLE by itself)")
        return r.finish()


# ----------------------------------------------------------------------------------------------------------- CLI
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8080", help="serve's operator API (default %(default)s)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--token", help="serve's token (visible in `ps`: prefer --token-file or env G1_RUNTIME_TOKEN)")
    g.add_argument("--token-file")
    p.add_argument("--zmq", default="tcp://127.0.0.1:5556", help="the planner PUB endpoint of serve --groot")
    p.add_argument("--controller", default="groot")
    p.add_argument("--client-id", default="safety_bench")
    p.add_argument("--tests", default="S-1,S-2,S-3,S-4,S-5,S-6,S-7", help="comma list (default all; S-7 also needs --allow-kill)")
    p.add_argument("--deploy-not-running", action="store_true",
                   help="CONFIRM the SONIC deploy is NOT running; required for any test that sends a velocity command (S-3, motion in S-4/5/6)")
    p.add_argument("--i-confirm-deploy-stopped", action="store_true",
                   help="only needed when ss / /proc cannot show that no deploy runs: YOU vouch for it (loud banner); never overrides a positive finding")
    p.add_argument("--assume-start-control-false", action="store_true",
                   help="motion steps: /api/status does not report controller_status.start_control: assume groot.start_control is false (check the config!)")
    p.add_argument("--allow-start-control", action="store_true",
                   help="allow motion steps although start_control is TRUE (ARM then starts the policy; only with the deploy verified stopped). Default off")
    p.add_argument("--force-stale-seq-check", action="store_true",
                   help="S-6: run the stale-seq sub-check although /api/status has no heartbeat_seq (a server that implements seq in /api/heartbeat only)")
    p.add_argument("--ss-path", default="ss", help=argparse.SUPPRESS)          # test hook: a fake ss
    p.add_argument("--proc-root", default="/proc", help=argparse.SUPPRESS)      # test hook: a fake /proc
    p.add_argument("--allow-kill", action="store_true", help="enable S-7 (kill -9 of --serve-pid)")
    p.add_argument("--serve-pid", type=int, default=0)
    p.add_argument("--allow-nonlocal", action="store_true", help="allow a non-loopback --base-url / --zmq")
    p.add_argument("--out", default=None, help="JSON result file (default ./safety_bench_<time>.json)")
    p.add_argument("--save-messages", action="store_true", help="put every sniffed message in the JSON")
    p.add_argument("--countdown-s", type=float, default=5.0, help="pause before the first velocity command")
    p.add_argument("--hb-hz", type=float, default=10.0)
    p.add_argument("--deadman-action", choices=["disarm", "inhibit", "either"], default="either",
                   help="S-6: disarm (old: DISARMED + stand hold) or inhibit (stay ARMED, zero + IDLE, motion only after a held=false heartbeat); "
                        "either = whatever /api/status reports (or accept both if it does not)")
    p.add_argument("--s3-speed", type=float, default=MOVE_VX, help=f"forward speed of every motion step (max {S3_SPEED_MAX}); the real robot has a 0.3 m/s "
                                                                    "dead band: use >= 0.35 there (needs a limits file allowing it, e.g. g1_limits_day1.yaml)")
    p.add_argument("--min-walk-speed", type=float, default=0.3, help="dead band assumed for the warning when /api/status does not report it")
    p.add_argument("--idle-after-stop", choices=["burst", "stream", "either"], default="either",
                   help="burst: IDLE ~idle-burst-s then silence; stream: IDLE keeps streaming at ~20 Hz (stand hold); either: accept both, report")
    # limits (defaults from INSTALL_CHECKLIST section 5 / operator limits / groot_controller)
    p.add_argument("--s1-seconds", type=float, default=10.0)
    p.add_argument("--s2-seconds", type=float, default=5.0)
    p.add_argument("--idle-rate-hz", type=float, default=20.0)
    p.add_argument("--rate-tol", type=float, default=0.25, help="relative tolerance on the 20 Hz rate")
    p.add_argument("--max-gap-s", type=float, default=0.25, help="longest gap allowed inside a stream / burst")
    p.add_argument("--idle-burst-s", type=float, default=1.0)
    p.add_argument("--burst-tol", type=float, default=0.25, help="relative tolerance on the burst duration")
    p.add_argument("--first-idle-s", type=float, default=0.2, help="STOP -> first IDLE message")
    p.add_argument("--zero-s", type=float, default=0.2, help="STOP -> zero movement")
    p.add_argument("--release-zero-s", type=float, default=0.3, help="HOLD release -> zero movement")
    p.add_argument("--deadman-s", type=float, default=0.3, help="deadman_timeout_s")
    p.add_argument("--deadman-margin-s", type=float, default=0.1,
                   help="tick + HTTP jitter on top of the deadman: the supervisor disarms when the heartbeat is OLDER than the timeout, so >= 0.3 s by design")
    p.add_argument("--kill-stop-s", type=float, default=0.25)
    p.add_argument("--kill-window-s", type=float, default=3.0)
    p.add_argument("--planner-timeout-s", type=float, default=1.0, help="the deploy's PLANNER_TIMEOUT (for the S-7 worst case)")
    return p.parse_args(argv)


def is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1", "[::1]")


def table(results: list[Result]) -> str:
    rows = [("ID", "TEST", "RESULT", "KEY MEASUREMENTS")]
    keys = ("STOP_first_idle_s", "STOP_zero_movement_s", "STOP_burst_s", "STOP_burst_rate_hz", "STOP_stream_rate_hz", "deadman_first_idle_s",
            "deadman_zero_movement_s", "deadman_burst_s", "deadman_stream_rate_hz", "last_heartbeat_to_disarm_s", "release_to_zero_s",
            "rate_hz", "messages", "kill_to_last_message_s", "STOP_idle_after_stop_seen", "deadman_idle_after_stop_seen")
    for r in results:
        m = "; ".join(f"{k.replace('_s', '').replace('_hz', 'Hz')}={r.meas[k]}" for k in keys if k in r.meas and r.meas[k] is not None)
        rows.append((r.id, r.name, r.status + (f" ({r.reason})" if r.reason else ""), m))
    w = [max(len(str(row[i])) for row in rows) for i in range(3)]
    out = []
    for i, row in enumerate(rows):
        out.append("  ".join(str(row[j]).ljust(w[j]) for j in range(3)) + "  " + row[3])
        if i == 0:
            out.append("-" * (sum(w) + 6 + 40))
    return "\n".join(out)


def main(argv=None) -> int:
    a = parse(argv)
    if not (0.0 < a.s3_speed <= S3_SPEED_MAX):
        print(f"error: --s3-speed must be in (0, {S3_SPEED_MAX}]", file=sys.stderr)
        return 2
    token = a.token or (Path(a.token_file).expanduser().read_text().strip() if a.token_file else os.environ.get("G1_RUNTIME_TOKEN", ""))
    if not token:
        print("error: no token (--token-file, --token or G1_RUNTIME_TOKEN)", file=sys.stderr)
        return 2
    host = urllib.parse.urlparse(a.base_url).hostname or ""
    zhost = a.zmq.split("://", 1)[-1].rsplit(":", 1)[0]
    if not a.allow_nonlocal and not (is_loopback(host) and is_loopback(zhost)):
        print("error: base-url and zmq endpoint must be loopback (use an SSH tunnel) or pass --allow-nonlocal", file=sys.stderr)
        return 2
    try:
        import zmq  # noqa: F401
    except ImportError:
        print("error: pyzmq is not installed", file=sys.stderr)
        return 2
    print(BANNER)
    if not a.deploy_not_running:
        print("  --deploy-not-running NOT given: no velocity command will be sent (S-3 skipped; HOLD is held with vx=0 elsewhere).")
    decode, dec_src = _load_decoder()
    api = Api(a.base_url, token, a.client_id)
    code, _ = api.call("GET", "/api/ping", auth=False)
    if code != 200:
        print(f"error: serve not reachable at {a.base_url} (ping HTTP {code})", file=sys.stderr)
        return 2
    st = api.status()
    if st is None:
        print("error: /api/status refused: wrong token?", file=sys.stderr)
        return 2
    if st["supervisor"]["state"] != "disarmed":
        print("error: serve is ARMED (by someone else?). Disarm it first.", file=sys.stderr)
        return 2
    if a.controller not in st.get("controllers", []):
        print(f"error: controller {a.controller!r} not available ({st.get('controllers')}); start serve with --groot", file=sys.stderr)
        return 2
    dead = (st.get("controller_status") or {}).get("min_walk_speed")
    dead = a.min_walk_speed if dead is None else dead
    if a.s3_speed < dead:
        print(f"  WARNING: --s3-speed {a.s3_speed} m/s is below the walking dead band ({dead} m/s, min_walk_speed): the controller sends IDLE for it, "
              "so S-3/S-4/S-6 will see NO motion and S-3 fails. On the real robot use --s3-speed 0.35 (with --min-walk-speed 0 for a stack without dead band).")
    if a.deploy_not_running and a.assume_start_control_false and (st.get("controller_status") or {}).get("start_control") is None:
        print("  WARNING: --assume-start-control-false: assuming groot.start_control is FALSE (not reported by /api/status). If it is true, every ARM "
              "sends start-control and a running deploy would start the policy.")
    gs = None
    if set(t.strip().upper() for t in a.tests.split(",")) - {"S-1", ""}:
        gs = new_guard_state(int(a.zmq.rpartition(":")[2]), a.ss_path)     # BEFORE the sniffer connects
    sn = Sniffer(a.zmq, decode)
    sn.start()
    hb = Heartbeat(api, a.hb_hz)
    hb.start()
    time.sleep(0.4)                                     # SUB slow-joiner
    bench = Bench(a, api, sn, hb)
    bench.gs = gs
    wanted = [t.strip().upper() for t in a.tests.split(",") if t.strip()]
    refused = False
    all_wanted = list(wanted)
    if set(wanted) - {"S-1"}:
        g = deploy_guard(a, state=gs, proc_root=a.proc_root)
        bench.guard_info = g
        for e in g["evidence"]:
            print("  deploy guard: " + e)
        if not g["ok"]:
            print("\nREFUSED: " + ("; ".join(g["problems"]) if g["problems"] else "cannot verify the deploy is stopped (" + "; ".join(g["tools_missing"]) +
                                  "): pass --i-confirm-deploy-stopped after checking yourself"), file=sys.stderr)
            wanted = [t for t in wanted if t == "S-1"]            # S-1 never arms: it may still run
            refused = True
        elif g["tools_missing"]:
            print(CONFIRM_BANNER)
            bench.guard_printed = True
    fns = {"S-1": bench.s1, "S-2": bench.s2, "S-3": bench.s3, "S-4": bench.s4, "S-5": bench.s5, "S-6": bench.s6, "S-7": bench.s7}
    results: list[Result] = []
    wall0 = time.time()
    try:
        for tid in sorted(fns):
            if tid not in wanted:
                continue
            print(f"running {tid} ...", flush=True)
            bench.ev("test_start", id=tid)
            try:
                r = fns[tid]()
            except GuardRefused as e:
                refused = True
                r = Result(tid, "REFUSED (safety guard)")
                r.check("safety guard allows ARM / motion", False, str(e), "ok")
                r.finish()
            except BenchError as e:
                r = Result(tid, "could not run")
                r.check("test could run", False, str(e), "ok")
                r.finish()
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001
                r = Result(tid, "internal error")
                r.check("no exception", False, f"{type(e).__name__}: {e}", "none")
                r.finish()
            bench.ev("test_end", id=tid, status=r.status)
            results.append(r)
    finally:
        try:
            hb.resume()
            hb.update(False, 0.0)
            s = api.status()
            if s and s["supervisor"]["state"] == "armed":
                api.call("POST", "/api/disarm")
            time.sleep(0.2)
        except Exception:  # noqa: BLE001
            pass
        hb.quit = True
        hb.wake.set()
    for tid in sorted(set(all_wanted) - set(wanted)):
        r = Result(tid, "REFUSED (deploy guard)")
        r.check("deploy verified stopped before ARM", False, "; ".join((bench.guard_info or {}).get("problems", [])) or "cannot verify", "ok")
        results.append(r.finish())
    all_stop = [m for m in sn.msgs if m.topic == "command" and m.stop]
    sn_total = len(sn.msgs)
    sn.close()
    print("\n" + table(results))
    for r in results:
        bad = [c for c in r.checks if not c["ok"]]
        if bad or r.detail:
            print(f"\n{r.id} {r.status}:")
            for c in bad:
                print(f"   FAIL {c['name']}: value={c['value']} limit={c['limit']}")
            for d in r.detail:
                print("   " + d)
    n_fail = sum(r.status == "FAIL" for r in results)
    core = [r for r in results if r.id != "S-7"]
    core_ids = {f"S-{i}" for i in range(1, 7)} & set(wanted)
    incomplete = any(r.status == "SKIP" and r.id in core_ids for r in results)
    print(f"\nstop=1 control-stop messages seen in the whole run: {len(all_stop)}  |  messages sniffed: {sn_total}  |  decoder: {dec_src}")
    print(f"idle-after-stop mode requested: {a.idle_after_stop}")
    verdict = "FAIL" if n_fail else ("INCOMPLETE" if incomplete else "PASS")
    print(f"OVERALL: {verdict}  ({sum(r.status == 'PASS' for r in results)} pass, {n_fail} fail, {sum(r.status == 'SKIP' for r in results)} skipped)")
    out = Path(a.out) if a.out else Path(f"safety_bench_{time.strftime('%Y%m%d_%H%M%S')}.json")
    args_json = {k: v for k, v in vars(a).items() if k not in ("token", "token_file")}
    doc = {"wall_start": wall0, "overall": verdict, "args": args_json, "decoder": dec_src, "tests": [r.to_json() for r in results],
           "events": bench.events, "deploy_guard": bench.guard_info, "refused": refused, "sniffer": {"messages": sn_total, "stop_flag_messages": len(all_stop)},
           "heartbeat": {"sent": hb.sent, "errors": hb.errors, "last_error": hb.last_error}}
    if a.save_messages:
        doc["messages"] = [m.row(bench.t0) for m in sn.msgs]
    out.write_text(json.dumps(doc, indent=1, default=str))
    print(f"result file: {out}")
    del core
    if refused:
        print("A safety guard REFUSED to ARM / move: nothing was armed by the bench for the refused tests (exit 2).")
    return 2 if refused else (1 if n_fail else (3 if incomplete else 0))


if __name__ == "__main__":
    sys.exit(main())
