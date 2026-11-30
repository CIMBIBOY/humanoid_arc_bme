"""The lidar obstacle guard in its OWN process (robot session decision 2026-11-27: the runtime process ran at ~112 % CPU with the lidar
spinner, the guard and the web server in one interpreter). numpy + stdlib only.

    guard process:   lidar scans -> corridor_distances() -> one small datagram per tick   (GuardPublisher, `python -m ...guard_process`)
    control process: GuardClient(...) is the ObstacleStage `distance` callable: it reads only the newest summary

Channel: a UNIX datagram socket (default path /tmp/g1/guard.sock, directory 0700, socket 0600): connectionless, so a restarting or missing publisher simply stops
the messages, and every message is self-contained JSON {v, seq, stamp, pid, fwd, rear, n, ok}. stamp is time.monotonic() of the
publisher (CLOCK_MONOTONIC is system-wide on Linux, so both processes share it).

FAIL CLOSED (the client returns None = "no reading", which ObstacleStage turns into a zero command, a pure turn included, because the
existing turn-in-place rule needs a healthy reading): no message yet; the newest one older than max_age_s (0.3 s); a message that is
garbage, has the wrong version, or ok = false (the publisher itself has no fresh scan); a publisher RESTART (pid changed or seq went
backwards) for restart_hold_s; a seq that does not advance (a stuck publisher re-sending the same summary). Every state change is in
`status()` and `events`, and the caps / margins / rules of ObstacleStage are unchanged.

Distances: the same corridor rule as the runtime's inline LidarDistance (body frame, |y| <= half_width, min_range <= |x| <= max_range,
z_min <= z <= z_max, the min_hits-th nearest per direction, math.inf = nothing in range).
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
from dataclasses import dataclass, field

import numpy as np

VERSION = 2
DEFAULT_PATH = "/tmp/g1/guard.sock"            # under a 0700 directory, socket 0600 (review LOW-4)
HEADINGS_DEG = (-45, -30, -15, 0, 15, 30, 45)  # corridor turned into the travel direction atan2(vy, vx) (review MEDIUM-2)


@dataclass(frozen=True)
class Corridor:
    half_width: float = 0.35
    z_min: float = 0.15
    z_max: float = 1.3
    min_range: float = 0.4
    max_range: float = 3.0
    min_hits: int = 3
    # review HIGH-3: a scan is plausible only with at least min_points points and min_floor_points floor returns (|z| <= floor_tol at
    # floor_range); a covered lidar, an empty cloud or all points dropped is NO reading (fail closed), never "clear"
    min_points: int = 200
    min_floor_points: int = 20
    floor_tol: float = 0.08
    floor_range: tuple = (0.8, 3.0)
    # review P4 MEDIUM-C: a corridor WITHOUT hits counts as clear only if its own sector (+-45 deg around the travel direction) shows at
    # least min_sector_floor floor returns (a hand or tape over the front half no longer reads "clear" ahead); with hits it stands.
    min_sector_floor: int = 10
    # 2026-11-28 sim c2g: lidar self-hits of SONIC's hanging hands (nav/self_bands.py). () = OFF, the shipped teleop default: the
    # min_range 0.4 drop already removes the hits Isaac saw (x 0.30-0.38); turn on with self_bands.HAND_BANDS only if the Monday step-1
    # check ("guard clear with nothing ahead") shows a hand return (status `near`: |y| 0.12-0.35, x 0.4-0.55, z 0.45-1.4).
    self_bands: tuple = ()


def plausible(p: np.ndarray, c: Corridor) -> bool:
    if len(p) < c.min_points:
        return False
    r = np.hypot(p[:, 0], p[:, 1])
    floor = (np.abs(p[:, 2]) <= c.floor_tol) & (r >= c.floor_range[0]) & (r <= c.floor_range[1])
    return int(floor.sum()) >= c.min_floor_points


def corridor_distances(points, c: Corridor = Corridor(), headings_deg=(0,), detail: dict | None = None) -> dict | None:
    """{(direction, heading_deg): distance} (m; math.inf = nothing in range) for body-frame points (N, 3); the corridor of heading h is
    the band |y'| <= half_width after rotating the points by -h (h = 0: straight ahead / behind). None = implausible scan (HIGH-3)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    if not plausible(p, c):
        return None
    r_all = np.hypot(p[:, 0], p[:, 1])
    fl = p[(np.abs(p[:, 2]) <= c.floor_tol) & (r_all >= c.floor_range[0]) & (r_all <= c.floor_range[1])]
    fl_bearing = np.degrees(np.arctan2(fl[:, 1], fl[:, 0]))
    p = p[(p[:, 2] >= c.z_min) & (p[:, 2] <= c.z_max)]
    if c.self_bands:
        from .self_bands import band_keep
        keep = band_keep(p, c.self_bands)
        if detail is not None:
            detail["masked"] = int((~keep).sum())
        p = p[keep]
    out = {}
    for h in headings_deg:
        a = math.radians(h)
        xr = p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)
        yr = -p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)
        x = xr[np.abs(yr) <= c.half_width]
        for direction in (1, -1):
            ax = x * direction
            ax = ax[(ax >= c.min_range) & (ax <= c.max_range)]
            if len(ax) >= c.min_hits:
                out[(direction, h)] = float(np.partition(ax, c.min_hits - 1)[c.min_hits - 1])
                if detail is not None and h == 0 and direction > 0:
                    # the point behind the straight-ahead reading (Monday step 1: a self-hit shows up as a near point to one side)
                    sel = np.nonzero((np.abs(yr) <= c.half_width) & (xr >= c.min_range) & (xr <= c.max_range))[0]
                    k = sel[np.argsort(xr[sel])[c.min_hits - 1]]
                    detail["near"] = [round(float(p[k, 0]), 3), round(float(p[k, 1]), 3), round(float(p[k, 2]), 3)]
                continue
            centre = h if direction > 0 else h + 180.0
            dev = np.abs((fl_bearing - centre + 180.0) % 360.0 - 180.0)
            out[(direction, h)] = math.inf if int((dev <= 45.0).sum()) >= c.min_sector_floor else None   # None = this sector unseen
    return out


def _enc(d):
    """JSON value: a distance, "inf" (nothing in range) or None (this corridor is not observed: no reading)."""
    if d is None:
        return None
    return "inf" if math.isinf(d) else round(float(d), 4)


class GuardPublisher:
    """Guard-process side: `step()` reads the newest scan, computes the corridor distances once per new scan, and sends the summary
    every call (so the client also sees the publisher alive when the lidar is not: ok = false)."""

    def __init__(self, lidar, path: str = DEFAULT_PATH, corridor: Corridor = Corridor(), scan_max_age_s: float = 0.3,
                 clock=time.monotonic):
        self.lidar, self.path, self.c, self.scan_max_age_s, self.clock = lidar, path, corridor, scan_max_age_s, clock
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.seq, self._key, self._d, self.sent, self.failed = 0, None, None, 0, 0
        self._scan_stamp = None

    def step(self) -> dict:
        now = self.clock()
        f = self.lidar.latest()
        ok = f is not None and 0.0 <= now - f.stamp <= self.scan_max_age_s
        if ok and f is not self._key:
            det = {}
            self._d, self._key, self._scan_stamp = corridor_distances(f.points, self.c, HEADINGS_DEG, det), f, f.stamp
            self._near, self._masked = det.get("near"), det.get("masked")
        ok = ok and self._d is not None                    # an implausible (empty / covered) scan is no reading (HIGH-3)
        self.seq += 1
        d = self._d or {}
        msg = {"v": VERSION, "seq": self.seq, "stamp": now, "scan_stamp": self._scan_stamp, "pid": os.getpid(), "ok": bool(ok),
               "fwd": {str(h): _enc(d[(1, h)]) for h in HEADINGS_DEG} if ok else None,
               "rear": {str(h): _enc(d[(-1, h)]) for h in HEADINGS_DEG} if ok else None,
               "n": None if f is None else int(len(f.points)),
               "near": getattr(self, "_near", None) if ok else None, "masked": getattr(self, "_masked", None)}
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.path)
            self.sent += 1
        except OSError:                                   # no client bound yet: fine, the client fails closed on its side
            self.failed += 1
        return msg

    def run(self, hz: float = 20.0, stop=None) -> None:
        period = 1.0 / hz
        nxt = self.clock()
        while stop is None or not stop.is_set():
            self.step()
            nxt += period
            time.sleep(max(0.0, nxt - self.clock()))


@dataclass
class GuardClient:
    """Control-process side and the ObstacleStage `distance` callable. Non-blocking: each call drains the socket and keeps the newest."""

    path: str = DEFAULT_PATH
    max_age_s: float = 0.3
    restart_hold_s: float = 1.0
    clock: object = time.monotonic
    events: list = field(default_factory=list)

    heading_aware = True                                   # ObstacleStage passes the travel heading (MEDIUM-2)

    def __post_init__(self):
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, mode=0o700, exist_ok=True)
        import stat as _stat
        st = os.lstat(d)                                    # review P4 LOW-D: our own private directory, not a symlink
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise PermissionError(f"guard socket directory {d} must be a real directory owned by this user with mode 0700")
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(self.path)
        os.chmod(self.path, 0o600)                          # LOW-4: only this user may send summaries
        self.sock.setblocking(False)
        self.last: dict | None = None
        self._pid, self._seq, self._hold_until, self._why = None, None, -math.inf, "no message yet"
        self.garbage = 0

    def _event(self, kind: str, **kw) -> None:
        self.events.append({"t": self.clock(), "event": kind, **kw})
        del self.events[:-50]

    def _drain(self) -> None:
        while True:
            try:
                data = self.sock.recv(4096)
            except BlockingIOError:
                return
            except OSError:
                return
            try:
                m = json.loads(data)
                if not (isinstance(m, dict) and m.get("v") == VERSION and isinstance(m.get("seq"), int) and isinstance(m.get("pid"), int)
                        and isinstance(m.get("stamp"), (int, float)) and math.isfinite(m["stamp"]) and isinstance(m.get("ok"), bool)):
                    raise ValueError("schema")
                ss = m.get("scan_stamp")
                if ss is not None and not (isinstance(ss, (int, float)) and math.isfinite(ss)):
                    raise ValueError("scan_stamp")
                for k in ("fwd", "rear"):
                    v = m.get(k)
                    if v is None:
                        if m["ok"]:
                            raise ValueError(k)
                        continue
                    if not isinstance(v, dict) or set(v) != {str(h) for h in HEADINGS_DEG}:
                        raise ValueError(k)
                    for x in v.values():
                        if x is not None and x != "inf" and not (isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                 and math.isfinite(x) and x >= 0):
                            raise ValueError(k)
            except (ValueError, TypeError):
                self.garbage += 1
                self.last = None                          # garbage invalidates what we had: fail closed until a good message
                self._event("guard_garbage")
                continue
            if self._pid is not None and (m["pid"] != self._pid or m["seq"] <= (self._seq or 0)):
                if m["pid"] != self._pid or m["seq"] < (self._seq or 0):
                    self._hold_until = self.clock() + self.restart_hold_s
                    self._event("guard_restart", old_pid=self._pid, pid=m["pid"])
                else:
                    continue                              # a duplicate (same seq): ignore, it does not refresh the age
            self._pid, self._seq, self.last = m["pid"], m["seq"], m

    def reading(self, drain: bool = True) -> tuple[dict | None, str]:
        if drain:
            self._drain()
        now = self.clock()
        m = self.last
        why = ""
        if m is None:
            why = "no guard message" if self.garbage == 0 else "guard sent garbage"
        elif now < self._hold_until:
            why = "guard process restarted"
        elif not (0.0 <= now - m["stamp"] <= self.max_age_s):
            why = f"guard stale ({now - m['stamp']:.2f} s)"
        elif not m["ok"]:
            why = "guard has no fresh plausible lidar scan"
        elif m.get("scan_stamp") is None or not (0.0 <= now - m["scan_stamp"] <= self.max_age_s):
            why = "guard scan too old"                      # LOW-3: the SCAN's age counts, not only the message's (worst case 0.3 s)
        if drain and why != self._why:
            self._event("guard_state", state="ok" if not why else "fail_closed", why=why)
            self._why = why
        return (None if why else m), why

    def __call__(self, direction: int, heading: float = 0.0) -> float | None:
        """Distance in the corridor of the travel heading (rad, rounded to the nearest published bin, clamped at +-45 deg)."""
        m, _ = self.reading()
        if m is None:
            return None
        h = min(HEADINGS_DEG, key=lambda b: abs(b - max(-45.0, min(45.0, math.degrees(heading)))))
        v = (m["fwd"] if direction >= 0 else m["rear"])[str(h)]
        if v is None:
            return None                                    # this corridor's sector is not observed (MEDIUM-C): no reading
        return math.inf if v == "inf" else float(v)

    def scan_age(self) -> float | None:
        """Age of the newest summary's SCAN (s), for ObstacleStage's stopdist reaction time; None without one."""
        m = self.last
        if m is None or m.get("scan_stamp") is None:
            return None
        return max(0.0, self.clock() - m["scan_stamp"])

    def peek(self) -> dict:
        """status() without reading the socket (safe from the UI thread while the control loop owns the socket)."""
        return self.status(drain=False)

    def status(self, drain: bool = True) -> dict:
        m, why = self.reading(drain)
        nearest = None
        if m is not None:                                   # Monday step 1: the nearest reading over the heading bins and its sector
            vals = [(float(v), int(h)) for h, v in m["fwd"].items() if v is not None and v != "inf"]
            if vals:
                d, h = min(vals)
                nearest = {"distance": d, "heading_deg": h}
        near = m.get("near") if m is not None else None
        side = None
        if isinstance(near, list) and len(near) == 3 and all(isinstance(v, (int, float)) for v in near):
            side = "centre" if abs(near[1]) < 0.12 else ("left" if near[1] > 0 else "right")
        else:
            near = None
        return {"process": "separate", "ok": not why, "why": why or None, "seq": None if self.last is None else self.last["seq"],
                "age_s": None if self.last is None else round(self.clock() - self.last["stamp"], 3), "garbage": self.garbage,
                "fwd": None if m is None else m["fwd"]["0"], "rear": None if m is None else m["rear"]["0"],
                "nearest": nearest, "near_point": near, "near_side": side,
                "self_masked": None if m is None else m.get("masked")}

    def close(self) -> None:
        self.sock.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


def main(argv=None) -> int:
    """Guard process entry: `python -m humanoid_arc_bme.onboard.nav.guard_process --path /tmp/g1/guard.sock [--fake]`.
    --fake publishes a synthetic 20k-point scan at 10 Hz (CPU measurement / bench); otherwise a LivoxSource on /livox/lidar with the
    extrinsic of config/autonomy.yaml (lidar section)."""
    import argparse
    import threading

    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = forever)")
    a = ap.parse_args(argv)
    if a.fake:
        from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
        rng = np.random.default_rng(0)

        class Fake:
            def __init__(self):
                self.k, self.f = None, None

            def latest(self):
                k = int(time.monotonic() * 10)
                if k != self.k:
                    pts = rng.uniform(-5, 5, (20000, 3))
                    self.k, self.f = k, LidarFrame(time.monotonic(), pts)
                return self.f
        lidar = Fake()
    else:
        from humanoid_arc_bme.onboard.paths import CONFIG_DIR
        from humanoid_arc_bme.onboard.runtime.autonomy_main import lidar_section_pose, load_config
        from humanoid_arc_bme.onboard.sensors.livox import LivoxSource
        cfg = load_config(CONFIG_DIR / "autonomy.yaml")
        lidar = LivoxSource(lidar_section_pose(cfg["lidar"], float(cfg.get("pelvis_height_m", 0.78))), topic=cfg["lidar"].get("topic", "/livox/lidar"))
        node = lidar._node
        import rclpy
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    pub = GuardPublisher(lidar, a.path)
    stop = threading.Event()
    if a.seconds > 0:
        threading.Timer(a.seconds, stop.set).start()
    pub.run(a.hz, stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
