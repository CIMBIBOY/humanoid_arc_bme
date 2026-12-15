"""Decoupled demo video, the Isaac side: log a running session (no rendering of the main view) and pose a stage from a log. Needs Kit.

Capture (see replay_log.py for the file layout and the contracts of the tracks):
  physics process   `RobotLog.attach(sim, robot, folder)`            robot root pose + all joint positions, 100 Hz, in the physics callback
  UI process        `SceneLog.attach(bench, folder)`                  movable objects + door hinge angles, 50 Hz, stamped with the physics time
                    `PanelLog.attach(sim, live, folder)`              the panel column (isaac/video_panels.py, from the same LiveSim as the page), once per
                                                                      sensor frame, stamped with the physics time
The UI process shows the robot at the NEWEST physics sample (remote.RemoteG1Sim), so the physics time of what it shows is that sample's stamp
(`physics_time`); one-process sessions have a single clock.
Cost of every sample / frame is measured (`stats()`): the callbacks only copy numbers into a preallocated block; files are written by threads.

Replay: `ScenePoser` poses the robot articulation, the movable objects and the doors from the interpolated tracks (kinematically: nothing is
simulated, the world is rendered, never stepped with forces on the posed bodies' state: gravity is off for the posed bodies and every velocity zero).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from humanoid_arc_bme.isaac import replay_log as RL

PANEL_W, PANEL_H = 640, 1080


def physics_time(sim) -> float:
    """Simulation time of the PHYSICS process of the state `sim` shows: the stamp of the newest sample (two-process render role), else `sim.t`."""
    remote = getattr(sim, "remote", None)
    last = None if remote is None else remote.last
    return float(last[0][0]) if last is not None else float(sim.t)


class _Cost:
    """Wall time of a sampling callback: count, sum and max (s)."""

    def __init__(self):
        self.n, self.sum, self.max = 0, 0.0, 0.0

    def add(self, dt: float) -> None:
        self.n += 1
        self.sum += dt
        self.max = max(self.max, dt)

    def stats(self) -> dict:
        return {"n": self.n, "mean_ms": round(1e3 * self.sum / max(self.n, 1), 3), "max_ms": round(1e3 * self.max, 3)}


class RobotLog:
    """Physics process: the robot's root pose (x y z, qw qx qy qz) and all joint positions, every `1 / hz` s of simulation time."""

    def __init__(self, robot, folder, hz: float = 100.0):
        self.robot, self.hz, self.cost = robot, hz, _Cost()
        self.w = RL.TrackWriter(folder, "robot", 1 + 7 + len(robot.dof_names),
                                {"joints": list(robot.dof_names), "quat": [3], "hz": hz, "prim": robot.prim_path})

    @classmethod
    def attach(cls, sim, robot, folder, hz: float = 100.0) -> "RobotLog":
        log = cls(robot, folder, hz)
        sim.every(1.0 / hz, log.sample)
        return log

    def sample(self, sim) -> None:
        a = time.perf_counter()
        art = self.robot.art
        pos, quat = art.get_world_poses()
        q = art.get_joint_positions()[0]
        v = np.empty(self.w.width - 1)
        v[0:3], v[3:7], v[7:] = pos[0], quat[0], q
        self.w.append(sim.t, v)
        self.cost.add(time.perf_counter() - a)

    def close(self) -> dict:
        return {"rows": self.w.close(), **self.cost.stats()}


def movable_objects(man: dict) -> list[dict]:
    """The scene objects that can move: the manifest's `mobility == "movable"` (chairs, clutter). Doors are handled by `Bench.door_angle`."""
    return [o for o in man["objects"] if o.get("mobility") == "movable"]


def scene_prim_path(obj: dict, root: str = "/World/Scene") -> str:
    return root + obj["prim_path"][len("/World"):]


class SceneLog:
    """UI process: pose of every movable object and the hinge angle of every door, every `1 / hz` s, stamped with the physics time of the shown robot.
    Row: per object x y z qw qx qy qz, then one angle per door. Objects whose body the physics view cannot read are left out (named in the meta)."""

    def __init__(self, bench, folder, hz: float = 50.0):
        from isaacsim.core.prims import RigidPrim

        self.bench, self.sim, self.cost = bench, bench.sim, _Cost()
        ok, skipped = [], []
        for o in movable_objects(bench.man):
            try:
                RigidPrim(scene_prim_path(o)).initialize()
                ok.append(o)
            except Exception:  # noqa: BLE001 - no rigid body at this prim: not logged
                skipped.append(o["id"])
        self.objs = ok
        self.view = None
        if ok:
            self.view = RigidPrim(prim_paths_expr=[scene_prim_path(o) for o in ok])
            self.view.initialize()
        self.doors = sorted(bench._door_objects())
        n = len(ok)
        self.w = RL.TrackWriter(folder, "scene", 1 + 7 * n + len(self.doors),
                                {"objects": [o["id"] for o in ok], "doors": self.doors, "skipped": skipped, "quat": [7 * i + 3 for i in range(n)],
                                 "hz": hz, "max_gap_s": 0.5})

    @classmethod
    def attach(cls, bench, folder, hz: float = 50.0) -> "SceneLog":
        log = cls(bench, folder, hz)
        bench.sim.every(1.0 / hz, log.sample)
        return log

    def sample(self, sim) -> None:
        a = time.perf_counter()
        v = np.empty(self.w.width - 1)
        n = len(self.objs)
        if n:
            p, q = self.view.get_world_poses()
            v[:7 * n].reshape(n, 7)[:, :3], v[:7 * n].reshape(n, 7)[:, 3:] = p, q
        objs = self.bench._door_objects()
        for i, d in enumerate(self.doors):
            ang = self.bench.door_angle(objs[d])
            v[7 * n + i] = 0.0 if ang is None else ang
        self.w.append(physics_time(sim), v)
        self.cost.add(time.perf_counter() - a)

    def close(self) -> dict:
        return {"rows": self.w.close(), **self.cost.stats()}


class PanelLog:
    """UI process: the panel column once per new sensor frame of the LiveSim (the same column the live video had, `video_panels.PanelSource`).
    The main thread only gathers the data (`PanelSource.gather`); a worker thread draws the column and hands it to the ffmpeg writer, so a slow draw never
    holds the simulation loop (a frame is dropped, not queued without bound, when the worker is more than `backlog` frames behind)."""

    def __init__(self, sim, live, folder, fps: int = 10, backlog: int = 4):
        import queue
        import threading

        from humanoid_arc_bme.isaac.video_panels import PanelSource

        self.sim, self.live, self.cost, self.dropped = sim, live, _Cost(), 0
        self.src = PanelSource(live)
        self.w = RL.PanelWriter(folder, PANEL_W, PANEL_H, fps)
        self._frame = None
        self._q: queue.Queue = queue.Queue(maxsize=backlog)
        self._draw = _Cost()
        self._thread = threading.Thread(target=self._worker, name="panel-draw", daemon=True)
        self._thread.start()

    @classmethod
    def attach(cls, sim, live, folder, fps: int = 10) -> "PanelLog":
        return cls(sim, live, folder, fps)

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            t, data = item
            a = time.perf_counter()
            self.w.put(t, self.src.render(data, PANEL_W, PANEL_H))
            self._draw.add(time.perf_counter() - a)

    def poll(self) -> None:
        """Call after `live.after_step()`: gathers and queues the column's data when the LiveSim has a new sensor frame."""
        import queue

        frame = self.live.snap.get("frame")
        if frame == self._frame or frame is None or frame < 0:
            return
        self._frame = frame
        a = time.perf_counter()
        item = (physics_time(self.sim), self.src.gather())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1
        self.cost.add(time.perf_counter() - a)

    def close(self) -> dict:
        self._q.put(None)
        self._thread.join(timeout=60)
        return {"frames": self.w.close(), "main_thread": self.cost.stats(), "draw_thread": self._draw.stats(), "dropped": self.dropped}


class SessionLog:
    """UI process: scene + panels + meta in `folder` (the physics process's robot log is in the same folder)."""

    def __init__(self, bench, live, folder, scene_dir: str, name: str = "", panel_fps: int = 10):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.scene = SceneLog.attach(bench, self.folder)
        self.panels = PanelLog.attach(bench.sim, live, self.folder, panel_fps)
        (self.folder / "meta.json").write_text(json.dumps({"scene": str(scene_dir), "name": name, "panel_size": [PANEL_W, PANEL_H], "panel_fps": panel_fps}))

    def poll(self) -> None:
        self.panels.poll()

    def close(self) -> dict:
        return {"scene": self.scene.close(), "panels": self.panels.close()}


# ---------------------------------------------------------------------------------------------------------------- replay
class ScenePoser:
    """Replay renderer: pose the stage from the logged tracks at a time. Built after `world.reset()`, with the robot started (isaac/robot.SimG1)."""

    def __init__(self, bench_like_man: dict, robot, robot_track: RL.Track, scene_track: RL.Track | None):
        from isaacsim.core.prims import Articulation, RigidPrim

        self.robot, self.rt, self.st = robot, robot_track, scene_track
        names = robot_track.meta["joints"]
        if list(robot.dof_names) != names:
            raise RuntimeError("the log's joint order differs from the robot asset")
        self.view = None
        self.doors: dict = {}
        self.door_cols: list = []
        if scene_track is not None:
            ids = scene_track.meta["objects"]
            objs = {o["id"]: o for o in bench_like_man["objects"]}
            if ids:
                self.view = RigidPrim(prim_paths_expr=[scene_prim_path(objs[i]) for i in ids])
                self.view.initialize()
                self.view.disable_gravities() if hasattr(self.view, "disable_gravities") else None
            n = len(ids)
            for j, did in enumerate(scene_track.meta["doors"]):
                o = objs[did]
                a = Articulation(prim_paths_expr=f"/World/Scene{o['prim_path'][len('/World'):]}/asset", name=f"door_{did}")
                a.initialize()
                self.doors[did] = a
                self.door_cols.append((did, 7 * n + j))
            self.n_obj = n
        try:                                                            # nothing here should push the shown robot around (as remote.RemoteG1Sim)
            robot.art.set_body_disable_gravities(np.ones((1, len(robot.art.body_names)), dtype=bool))
        except Exception:  # noqa: BLE001
            pass

    def pose(self, t: float):
        """Pose everything at physics time `t`; returns the robot's root (position (x, y, z), quaternion (w, x, y, z)) for the camera."""
        r = self.rt.at(t)
        art = self.robot.art
        art.set_world_poses(r[0:3][None], r[3:7][None])
        art.set_velocities(np.zeros((1, 6)))
        art.set_joint_positions(r[7:][None])
        art.set_joint_velocities(np.zeros((1, len(r) - 7)))
        if self.st is not None:
            s = self.st.at(t)
            if self.view is not None:
                m = s[:7 * self.n_obj].reshape(self.n_obj, 7)
                self.view.set_world_poses(m[:, :3], m[:, 3:])
                self.view.set_velocities(np.zeros((self.n_obj, 6)))
            for did, c in self.door_cols:
                self.doors[did].set_joint_positions(np.array([[float(s[c])]]))
                self.doors[did].set_joint_velocities(np.zeros((1, 1)))
        return r[0:3], r[3:7]
