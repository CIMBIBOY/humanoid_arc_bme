"""Keyboard-latency probe of the operator stack on a local fake stack (FakeRobotIO + the real GrootPlannerController on a loopback ZMQ PUB).

Measures, from the moment a client sends a velocity request (the same /api/heartbeat call the web UI uses):
  http_ms     request -> HTTP response received
  to_move_ms  request -> first planner message that asks for motion (non-IDLE mode / movement != 0), as seen by a ZMQ sniffer
  to_idle_ms  release (held=false, vx=0) request -> first IDLE planner message
and computes what the same chain gives with changed server parameters (model: the real RateLimiter at the control rate + a uniform sender phase).

  python tests/onboard/ui_latency_probe.py [--trials 10] [--limits config/g1_limits_firstwalk.yaml] [--json out.json]

Loopback only. No robot, no SONIC deploy. The numbers exclude the browser (key-repeat, timers) and SONIC's own response; see docs/ui_latency.md.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

LAUNCHER = textwrap.dedent('''
    import json, os, sys, time, signal, types
    from pathlib import Path
    from humanoid_arc_bme.onboard.runtime import cli
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController, ZmqPubTransport
    root, tmp, ep, limits = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    a = types.SimpleNamespace(io="fake", iface=None, camera="none", config_dir=None, limits=limits,
        models=None, shadow=None, autonomy=None, groot=True, token="t" * 24, lan=False, lan_plain_http_ack=False, port=0, foxglove=None,
        allow_lowcmd=False, log_root=tmp)
    rt, app, token = cli.build_operator(a)
    def mk():
        return GrootPlannerController(ZmqPubTransport(ep), enabled=True, limits=rt.safety.limits, stand_on_disarm="stream")
    rt._factories["groot"] = mk
    rt.select_controller("groot")
    rt.start(); app.make_server(); app.start()
    print(json.dumps({"port": app.port, "token": token}), flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.2)
''')


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _stats(xs):
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": round(xs[0], 1), "median": round(statistics.median(xs), 1), "mean": round(statistics.fmean(xs), 1),
            "p90": round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 1), "max": round(xs[-1], 1)}


def model_ramp(accel: float, stop_factor: float, target: float, move_eps: float = 0.02, control_hz: float = 50.0, sender_hz: float = 20.0,
               brake_on_release: bool = False, trials: int = 2000) -> dict:
    """Server-side part of the chain (ms, request arrival -> first message), with the real RateLimiter and a uniform phase of the 20 Hz sender."""
    from humanoid_arc_bme.onboard.runtime.operator import RateLimiter
    dt = 1.0 / control_hz
    r = RateLimiter((accel, accel, 1.0), stop_factor)
    n = 0
    while r.step((target, 0.0, 0.0), dt)[0] <= move_eps:
        n += 1
    ramp_up = (n + 1) * dt
    r.reset()
    for _ in range(int(2.0 * control_hz)):
        r.step((target, 0.0, 0.0), dt)
    n = 0
    while r.step((0.0, 0.0, 0.0), dt)[0] > move_eps:
        n += 1
    ramp_down = 0.0 if brake_on_release else (n + 1) * dt
    # arrival phase inside one control tick (0..dt) + sender phase (0..1/sender_hz): mean = (dt + 1/sender_hz) / 2
    jitter_mean = (dt + 1.0 / sender_hz) / 2
    jitter_max = dt + 1.0 / sender_hz
    return {"ramp_up_ms": round(ramp_up * 1e3, 1), "ramp_down_ms": round(ramp_down * 1e3, 1),
            "start_mean_ms": round((ramp_up + jitter_mean) * 1e3, 1), "start_max_ms": round((ramp_up + jitter_max) * 1e3, 1),
            "stop_mean_ms": round((ramp_down + jitter_mean) * 1e3, 1), "stop_max_ms": round((ramp_down + jitter_max) * 1e3, 1)}


def measure(trials: int = 10, limits: str | None = None, vx: float | None = None, hz: float = 25.0, verbose: bool = False) -> dict:
    import safety_bench as sb
    limits = str(limits or ROOT / "config" / "g1_limits_firstwalk.yaml")
    tmp = Path(tempfile.mkdtemp(prefix="ui_latency_"))
    ep = f"tcp://127.0.0.1:{_free_port()}"
    script = tmp / "launch.py"
    script.write_text(LAUNCHER)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp / "runs"), ep, limits], stdout=subprocess.PIPE, text=True, env=env)
    sniffer = None
    hb = None
    try:
        info = json.loads(proc.stdout.readline())
        api = sb.Api(f"http://127.0.0.1:{info['port']}", info["token"], "probe-ui")
        decode, _ = sb._load_decoder()
        sniffer = sb.Sniffer(ep, decode)
        sniffer.start()
        hb = sb.Heartbeat(api, hz)                       # the UI's drive timer: `update` sends at once, like a key event does
        hb.start()
        end = time.monotonic() + 5
        while hb.healthy_for() < 1.3 and time.monotonic() < end:
            time.sleep(0.05)
        code, j = api.call("POST", "/api/controller", {"name": "groot"})
        assert code == 200, (code, j)
        code, j = api.call("POST", "/api/arm/request")
        code, j = api.call("POST", "/api/arm/confirm", {"text": f"ARM {j['code']}"}, timeout=5.0)
        assert code == 200, (code, j)
        time.sleep(0.6)                                  # released heartbeats clear need_neutral
        st = api.status()
        vmax = float(st["limits"]["vx_max"])
        vx = min(float(vx or vmax), vmax)
        http, start, stop, rtt_idle = [], [], [], []
        for _ in range(trials):
            time.sleep(1.2)                              # let the robot settle in IDLE and phases decorrelate
            mark = sniffer.mark()
            t0 = hb.update(True, vx)
            t_resp = None
            deadline = t0 + 2.0
            first = None
            while time.monotonic() < deadline and first is None:
                time.sleep(0.002)
                for m in sniffer.since(mark, t_from=t0):
                    if m.moving:
                        first = m.t
                        break
            if first is not None:
                start.append((first - t0) * 1e3)
            time.sleep(1.2)                              # ramp is complete (vx / accel <= 0.4 s) and the planner streams the walk
            mark = sniffer.mark()
            t1 = hb.update(False, 0.0)
            first = None
            deadline = t1 + 2.0
            while time.monotonic() < deadline and first is None:
                time.sleep(0.002)
                for m in sniffer.since(mark, t_from=t1):
                    if m.planner and not m.moving:
                        first = m.t
                        break
            if first is not None:
                stop.append((first - t1) * 1e3)
        # plain HTTP round trip of a heartbeat (no hb thread help): sequential requests
        hb.pause()
        for _ in range(40):
            t = time.monotonic()
            api.call("POST", "/api/heartbeat", {"held": False, "mode": "teleop", "vx": 0.0, "vy": 0.0, "wz": 0.0}, timeout=1.0)
            http.append((time.monotonic() - t) * 1e3)
            time.sleep(0.01)
        hb.resume()
        api.call("POST", "/api/disarm")
        import yaml
        op = yaml.safe_load(Path(limits).read_text())["operator"]
        res = {"limits": Path(limits).name, "vx_cmd": vx, "accel_vx": op["accel"]["vx"], "stop_factor": op["accel"].get("stop_factor", 1.0),
               "drive_hz": hz, "http_roundtrip_ms": _stats(http), "request_to_first_moving_msg_ms": _stats(start),
               "release_request_to_first_idle_msg_ms": _stats(stop)}
        return res
    finally:
        if hb:
            hb.quit = True
        if sniffer:
            sniffer.close()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--limits", default=None)
    ap.add_argument("--vx", type=float, default=None)
    ap.add_argument("--hz", type=float, default=25.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = measure(a.trials, a.limits, a.vx, a.hz)
    res["model"] = {
        "current (accel 0.5, stop x3)": model_ramp(res["accel_vx"], res["stop_factor"], res["vx_cmd"]),
        "accel 1.5": model_ramp(1.5, res["stop_factor"], res["vx_cmd"]),
        "accel 1.5 + brake on release": model_ramp(1.5, res["stop_factor"], res["vx_cmd"], brake_on_release=True),
    }
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
