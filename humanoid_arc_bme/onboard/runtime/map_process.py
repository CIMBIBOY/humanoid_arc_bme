"""The map, costmap and route planner in their own process (2026-12-11: sharing the interpreter with the control loop they stalled it
past its 0.15 s deadline; one plan alone took 0.7 to 1.2 s). `RemoteMapView` has the MapView methods the runtime uses, plus costmap,
plan and route_clear. G1_MAP_PROCESS=0 = everything in the runtime process, as before.

The child never commands anything. A dead or silent child raises ValueError: no new route, and a goal being walked stops."""

from __future__ import annotations

import itertools
import multiprocessing
import os
import queue
import threading
import time

REPLY_S, PLAN_REPLY_S, START_S = 5.0, 15.0, 30.0


def _child(conn, view_kw: dict) -> None:
    from .costmap2d import costmap
    from .mapview import MapView
    from .planner2d import plan, route_clear

    try:
        os.nice(5)                                  # the control loop goes first
    except OSError:
        pass
    view = MapView(**view_kw)
    inbox: queue.Queue = queue.Queue()

    def receive():                                  # always draining: the sender must never block while a plan is running here
        try:
            while True:
                inbox.put(conn.recv())
        except (EOFError, OSError):
            inbox.put(None)

    threading.Thread(target=receive, daemon=True).start()
    conn.send((0, True, "ready"))
    while True:
        msg = inbox.get()
        if msg is None or msg[0] == "close":
            return
        kind, seq, args, kw = msg
        try:
            if kind == "costmap":
                idx, stamps, pose = view.arrays()
                out = costmap(idx, stamps, view.voxel, None if pose is None else (pose["x"], pose["y"]), time.monotonic())
            elif kind in ("plan", "route_clear"):
                idx, stamps, _pose = view.arrays()
                fn = plan if kind == "plan" else route_clear
                out = fn(idx, view.voxel, *args, stamps=stamps, now=time.monotonic(), **kw)
            else:                                   # update_pose, add_scan, clear, arrays, snapshot
                out = getattr(view, kind)(*args, **kw)
            ok = True
        except Exception as e:  # noqa: BLE001 - handed to the caller
            ok, out = False, (str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}")
        if seq is not None:
            conn.send((seq, ok, out))


class RemoteMapView:
    def __init__(self, **view_kw):
        from .mapview import MapView

        self.voxel = MapView(**view_kw).voxel       # also rejects bad parameters here, not in the child
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_child, args=(child, view_kw), name="g1-map", daemon=True)
        self._proc.start()
        child.close()
        self._send_lock, self._request_lock = threading.Lock(), threading.Lock()
        self._seq = itertools.count(1)
        if not self._conn.poll(START_S):
            self.close()
            raise RuntimeError("the map process did not start")
        self._conn.recv()

    def _send(self, kind, seq, args, kw) -> None:
        try:
            with self._send_lock:
                self._conn.send((kind, seq, args, kw))
        except (OSError, ValueError, BrokenPipeError) as e:
            raise ValueError(f"map process gone: {type(e).__name__}") from None

    def _ask(self, kind, *args, timeout: float = REPLY_S, **kw):
        with self._request_lock:
            seq = next(self._seq)
            self._send(kind, seq, args, kw)
            end = time.monotonic() + timeout
            try:
                while self._conn.poll(max(0.0, end - time.monotonic())):
                    got, ok, out = self._conn.recv()
                    if got == seq:                  # (an older one: the reply to a request that had timed out)
                        if not ok:
                            raise ValueError(out)
                        return out
            except (EOFError, OSError):
                raise ValueError("map process gone") from None
            raise ValueError(f"map process: no reply to {kind} in {timeout:.0f} s")

    # writers (MapService thread): one way
    def update_pose(self, pose, stamp, healthy=True, sigma_m=None) -> None:
        self._send("update_pose", None, (pose, stamp, healthy, sigma_m), {})

    def add_scan(self, pose, points_body, stamp) -> None:
        self._send("add_scan", None, (pose, points_body, stamp), {})

    def clear(self) -> None:
        self._ask("clear")

    forget_stale = False

    def set_forget_stale(self, on: bool) -> None:
        self.forget_stale = bool(on)
        self._send("set_forget_stale", None, (self.forget_stale,), {})

    # readers
    def arrays(self) -> tuple:
        return self._ask("arrays")

    def snapshot(self, since_version=-1, radius=12.0, **kw) -> dict:
        return self._ask("snapshot", since_version, radius, **kw)

    def costmap(self) -> dict:
        return self._ask("costmap")

    def plan(self, start, goal, **kw) -> list:
        return self._ask("plan", start, goal, timeout=PLAN_REPLY_S, **kw)

    def route_clear(self, path, **kw) -> bool:
        return self._ask("route_clear", path, **kw)

    def close(self) -> None:
        try:
            self._send("close", None, (), {})
        except ValueError:
            pass
        self._proc.join(timeout=2.0)
        if self._proc.is_alive():
            self._proc.terminate()
