"""The footprint guard in its OWN PROCESS (2026-12-11: one update took 28 ms alone but ~370 ms inside the web runtime, which made every
reading too old). The child owns the depth camera and the guard; the parent sends it the lidar scan, joints, attitude and pose and gets the
two distances back. Same contract and age limits as GuardWorker: no reply, an old reply, a dead child or an error all mean None = STOP.
time.monotonic is the system-wide monotonic clock on Linux, so stamps compare across the two processes."""

from __future__ import annotations

import dataclasses
import math
import multiprocessing as mp
import os
import signal
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .footprint_guard import DepthPoints, FootprintConfig, FootprintGuard
from .usb_reset import sync_device_nodes, usb_reset

VIEW_PERIOD_S = 1.0          # the operator page's view of the guard is sent at most this often, and only while someone looks
VIEW_WANTED_S = 2.5
VIEW_OLD_S = 2.5             # a view older than this (page just reopened, child stuck) is shown as stale


def realsense_camera(cfg: dict, reset: bool = True):
    """The head depth camera from the autonomy yaml (called inside the child)."""
    from ..pipeline.perception.sensing import camera_pose_from_mount
    from ..sensors.realsense import RealSenseSource

    c = cfg["camera"]
    ground_z = float(cfg.get("pelvis_height_m", 0.78)) + float(c["mount_torso_xyz"][2])
    mount = camera_pose_from_mount((c["mount_torso_xyz"][0], c["mount_torso_xyz"][1], ground_z), math.radians(float(c["pitch_down_deg"])))
    def open_():
        return RealSenseSource(mount, width=int(c.get("width", 640)), height=int(c.get("height", 480)), fps=int(c.get("fps", 15)))

    sync_device_nodes()
    try:
        return open_()
    except RuntimeError as e:                # the firmware can stop answering after an unclean stop: reset the device, try once more
        if not reset:                        # taking it back from another program: a reset would cut that program off
            raise
        print(f"depth camera did not open ({e}); resetting it once")
        _hardware_reset()
        try:
            return open_()
        except RuntimeError as e2:           # a wedged camera ignores hardware_reset: reset it on the USB bus, like a replug
            print(f"depth camera still did not open ({e2}); USB reset")
            if not usb_reset():
                raise
            sync_device_nodes()
            return open_()


def _hardware_reset() -> None:
    """librealsense's own reset of every camera it sees, then wait for it to come back. Failures are not fatal (a wedged camera)."""
    try:
        import pyrealsense2 as rs

        for dev in rs.context().query_devices():
            dev.hardware_reset()
    except ImportError:
        return
    except Exception as e:  # noqa: BLE001 - "No device connected", a control timeout: the USB reset is next
        print(f"depth camera: hardware_reset failed ({e})")
    time.sleep(8.0)
    sync_device_nodes()                  # it came back under new /dev/video numbers: this container only has the old ones


def _reset_and_open(camera_factory, cfg):
    """A camera that went silent: reset the device (opening it again alone does not bring frames back), then open it. A camera that
    ignores that is reset on the USB bus (usb_reset.py) and opened once more."""
    _hardware_reset()
    try:
        return camera_factory(cfg)
    except Exception as e:  # noqa: BLE001
        print(f"depth camera did not open after the reset ({e}); USB reset")
        if not usb_reset():
            raise
        sync_device_nodes()
        return camera_factory(cfg)


def _switch_depth(want: bool, guard, depth, fcfg: FootprintConfig, stride: int, cfg: dict, camera_factory):
    """Page switch: give the camera to other programs (lidar + memory only meanwhile), or take it back. Returns (depth, state).
    Taking it back never resets the camera: another program may still be using it."""
    if not want:
        if depth is not None:
            guard.depth, guard.cfg = None, replace(fcfg, require_depth=False)
            for thing in (depth, depth.source):
                thing.close()
        return None, "released"
    if depth is not None:
        return depth, "on"
    try:
        camera = camera_factory(cfg, reset=False) if camera_factory is realsense_camera else camera_factory(cfg)
    except Exception as e:  # noqa: BLE001 - busy: stay without it, say why
        return None, f"not taken back: {e}"
    again = (lambda: _reset_and_open(camera_factory, cfg)) if camera_factory is realsense_camera else (lambda: camera_factory(cfg))
    depth = DepthPoints(camera, stride=stride, reopen=again)
    guard.depth, guard.cfg = depth, fcfg
    return depth, "on"


def _child(conn, fcfg: FootprintConfig, stride: int, cfg: dict, camera_factory) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)          # the parent decides when to stop; a vanished parent closes the pipe
    camera = depth = None
    inbox = SimpleNamespace(lidar=None, joints=None, attitude=None, pose=None)
    try:
        try:
            if fcfg.require_depth:
                camera = camera_factory(cfg)
                again = (lambda: _reset_and_open(camera_factory, cfg)) if camera_factory is realsense_camera else (lambda: camera_factory(cfg))
                depth = DepthPoints(camera, stride=stride, reopen=again)
            guard = FootprintGuard(SimpleNamespace(latest=lambda: inbox.lidar), depth=depth, joints_fn=lambda: inbox.joints,
                                   attitude_fn=lambda: inbox.attitude, pose_fn=(lambda: inbox.pose) if fcfg.memory else None, cfg=fcfg)
            if os.path.isdir(os.path.expanduser("~/g1_runs")):
                guard.debug_path = os.path.expanduser("~/g1_runs/guard_hits.jsonl")
        except Exception as e:  # noqa: BLE001 - the parent reports it and refuses to start
            conn.send(("error", f"{type(e).__name__}: {e}"))
            return
        conn.send(("ready", None))
        seen_gen, last_view = 0, 0.0
        depth_wanted, depth_state = True, "on" if depth is not None else None     # None = the guard never used the camera
        while True:
            msg = conn.recv()
            if msg is None:
                return
            if msg["lidar"] is not None:
                inbox.lidar = SimpleNamespace(stamp=msg["lidar"][0], points=msg["lidar"][1])
            inbox.joints, inbox.attitude, inbox.pose = msg["joints"], msg["attitude"], msg["pose"]
            out = {"gen": msg["gen"], "result": None, "error": None, "view": None}
            try:
                if depth_state is not None and msg.get("depth", True) != depth_wanted:
                    depth_wanted = msg.get("depth", True)
                    depth, depth_state = _switch_depth(depth_wanted, guard, depth, fcfg, stride, cfg, camera_factory)
                    camera = None                  # DepthPoints owns and closes it from here
                    print(f"depth camera: {depth_state}")
                guard.guide_side = msg.get("guide", 0)
                guard.person = msg.get("person")
                guard.forget_people = msg.get("forget_people", False)
                if msg["gen"] != seen_gen:
                    seen_gen = msg["gen"]
                    guard.clear_memory()
                guard.update()
                stamp, fwd, rear = guard.snapshot()
                if stamp is not None:
                    out["result"] = (guard.clock(), stamp, fwd, rear)
                    out["sides"] = guard.turn_sides()
                    out["odom"] = guard.obstacle_points()
                    out["body"] = guard.body_cells()
                if msg["view"] and time.monotonic() - last_view >= VIEW_PERIOD_S:
                    last_view = time.monotonic()
                    out["view"] = (time.monotonic(), guard.view3d(*msg["view"]))       # its age_s / stale are as of now
            except Exception as e:  # noqa: BLE001 - any failure means no reading
                out["result"], out["error"] = None, f"{type(e).__name__}: {e}"
            if msg.get("frame") and depth is not None:
                out["frame"] = getattr(depth, "raw", None)
            out["info"] = guard.info
            out["depth"] = depth_state
            conn.send(out)
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    finally:
        for thing in (depth, getattr(depth, "source", camera)):      # close the camera properly: an unclosed one has dropped off USB
            if thing is not None:
                try:
                    thing.close()
                except Exception:  # noqa: BLE001
                    pass


FRAME_HZ = 5.0                   # pictures sent to the task stack


class ProcessGuardWorker:
    def __init__(self, lidar, joints_fn, attitude_fn, pose_fn, fcfg: FootprintConfig, stride: int, cfg: dict,
                 camera_factory=realsense_camera, rate_hz: float = 10.0, max_input_age_s: float = 0.45, max_result_age_s: float = 0.3,
                 start_timeout_s: float = 60.0, clock=time.monotonic):
        self.lidar, self.joints_fn, self.attitude_fn, self.pose_fn = lidar, joints_fn, attitude_fn, pose_fn
        self.cfg, self.period, self.clock = fcfg, 1.0 / rate_hz, clock
        self.max_input_age_s, self.max_result_age_s = max_input_age_s, max_result_age_s
        self.generation = 0
        self.forget_people = False                         # page switch (FootprintGuard)
        self.person = None                                 # follow person: who is not an obstacle (FootprintGuard)
        self.guide_side = 0                                # follow hand: which side the leading person is on (FootprintGuard)
        self.depth_wanted, self.depth_state = True, "on" if fcfg.require_depth else None     # page switch (None = lidar-only guard)
        self.info: dict = {"reason": "no update yet"}
        self.error: str | None = None
        self._result: tuple | None = None                  # (computed at, input stamp, forward, rear, generation)
        self._view: tuple | None = None                    # (made at, view dict)
        self._view_args, self._view_until = (12000, 0.03), 0.0
        self._sent_stamp = None
        self._frame, self._frame_until, self._frame_sent = None, 0.0, -math.inf
        self._stop = threading.Event()
        ctx = mp.get_context("spawn")                      # never fork a process that runs DDS and threads
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_child, args=(child, fcfg, stride, cfg, camera_factory), name="footprint-guard", daemon=True)
        self._proc.start()
        child.close()
        try:
            if not self._conn.poll(start_timeout_s):
                raise RuntimeError(f"no answer from the guard process in {start_timeout_s:.0f} s")
            kind, text = self._conn.recv()
        except (RuntimeError, EOFError, OSError) as e:
            self._kill()
            raise RuntimeError(f"guard process did not start: {e}") from e
        if kind != "ready":
            self._kill()
            raise RuntimeError(text)
        self._thread = threading.Thread(target=self._pump, daemon=True, name="footprint-pipe")
        self._thread.start()

    def camera_frame(self) -> tuple:
        """(rgb, depth) of the newest picture the guard's camera sent; asking keeps them coming (at most FRAME_HZ)."""
        self._frame_until = self.clock() + VIEW_WANTED_S
        return self._frame or (None, None)

    def _frame_due(self) -> bool:
        now = self.clock()
        if now >= self._frame_until or now - self._frame_sent < 1.0 / FRAME_HZ:
            return False
        self._frame_sent = now
        return True

    def _message(self) -> dict:
        f, lidar = self.lidar.latest(), None
        if f is not None and f.stamp != self._sent_stamp:
            self._sent_stamp, lidar = f.stamp, (f.stamp, f.points)
        view = self._view_args if self.clock() < self._view_until else None
        return {"gen": self.generation, "lidar": lidar, "joints": self.joints_fn(), "attitude": self.attitude_fn(),
                "pose": self.pose_fn() if self.cfg.memory else None, "frame": self._frame_due(), "view": view,
                "depth": self.depth_wanted, "guide": self.guide_side, "person": self.person, "forget_people": self.forget_people}

    def _pump(self) -> None:
        """One request, one reply: nothing queues up when the child is slow, the result just ages out."""
        try:
            while not self._stop.is_set():
                t = time.monotonic()
                self._conn.send(self._message())
                while not self._conn.poll(0.05):
                    if self._stop.is_set():
                        return
                    if not self._proc.is_alive():
                        raise RuntimeError("guard process died")
                out = self._conn.recv()
                self.info, self.error = out["info"], out["error"]
                state = out.get("depth")
                if state and state.startswith("not taken back"):
                    self.depth_wanted = False          # the box unticks; ticking it again tries again
                self.depth_state = state
                if state != "on":
                    self._frame = None                 # no old picture may pass for a live one
                self._result = None if out["result"] is None else (*out["result"], out["gen"])
                self._sides = out.get("sides")
                if out.get("frame") is not None:
                    self._frame = out["frame"]
                self._odom = out.get("odom") or []
                self._body = out.get("body") or []
                if out["view"] is not None:
                    self._view = out["view"]
                self._stop.wait(max(0.005, self.period - (time.monotonic() - t)))
        except Exception as e:  # noqa: BLE001 - dead pipe, dead child, a source that raised: no reading from here on
            self._result, self.error = None, f"guard process: {type(e).__name__}: {e}"

    def __call__(self, direction: int) -> float | None:
        r = self._result
        if r is None or r[4] != self.generation or not self._proc.is_alive():
            return None
        now = self.clock()
        if now - r[0] > self.max_result_age_s or now - r[1] > self.max_input_age_s:
            return None
        return r[2] if direction >= 0 else r[3]

    def obstacle_points(self) -> list:
        """FootprintGuard.obstacle_points of the current result ([] without a fresh reading)."""
        return [] if self(1) is None else getattr(self, "_odom", [])

    def near_cells(self) -> list:
        """The obstacle cells [x, y] (body frame) of the current result; [] without a fresh reading."""
        return [] if self(1) is None else getattr(self, "_body", [])

    def turn_sides(self) -> tuple | None:
        """FootprintGuard.turn_sides of the current result, or None without a fresh reading."""
        return None if self(1) is None else getattr(self, "_sides", None)

    def arc_distance(self, vx: float, vy: float, wz_list, lag_s: float = 1.3, extra_half_m: float = 0.05, wz_min: float = 0.05) -> float | None:
        """Distance along the commanded path (turn included) from the current result's cells; None without a fresh reading."""
        if self(1) is None:
            return None
        from .arc_corridor import arc_distance
        c = self.cfg
        return arc_distance(np.asarray(getattr(self, "_body", []), dtype=float).reshape(-1, 2), vx, vy, wz_list, half_width=c.half_width,
                            max_range=c.max_range, cell_m=c.cell_m, lag_s=lag_s, extra_half_m=extra_half_m, wz_min=wz_min)

    def why(self, direction: int = 1) -> str | None:
        if self(direction) is not None:
            return None
        if not self._proc.is_alive():
            return "guard process died"
        reason = self.info.get("reason")
        return self.error or (reason if reason != "ok" else "result too old")

    def clear_memory(self) -> None:
        self.generation += 1                               # older results are void at once; the child clears on the next request
        self._result = self._view = None
        self.info = {"reason": "memory cleared"}

    def view3d(self, max_points: int = 12000, cell: float = 0.03) -> dict:
        self._view_args, self._view_until = (int(max_points), float(cell)), self.clock() + VIEW_WANTED_S
        c, v = self.cfg, self._view
        if v is None:
            return {"scan": False, "zone": {"half_width": c.half_width, "z_min": c.z_min, "z_max": c.z_max, "min_range": 0.0,
                                            "max_range": c.max_range, "min_hits": c.cell_min_points}}
        made, out = v[0], dict(v[1])
        # age_s = how old the data was when the view was made; the 1 s refresh of the page must not make a good reading look stale
        out["stale"] = bool(out.get("stale")) or self.clock() - made > VIEW_OLD_S
        if out["stale"]:
            for k in ("fwd", "rear"):
                out[k] = {**out.get(k, {}), "distance": None}
        out["guard"] = self.info
        return out

    def _kill(self) -> None:
        self._proc.join(2.0)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(1.0)
        self._conn.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2.0)
        self._result = None
        try:
            if not self._thread.is_alive():
                self._conn.send(None)                      # the child closes the camera and exits
        except (OSError, ValueError, BrokenPipeError):
            pass
        self._proc.join(12.0)                              # the child waits for its camera reader first
        self._kill()
