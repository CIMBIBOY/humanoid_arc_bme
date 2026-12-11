"""The ROBOT tree's click-to-go (map, planner, follower, obstacle stage) as a separate process, for robot_nav_sim.py.

Run with PYTHONPATH = the robot tree (system python, numpy only). Length-prefixed pickles on stdin/stdout; time is the caller's (sim) time.
The pose is the simulator's truth plus noise (a stand-in for DLIO: no drift). The lidar max age is raised for the simulator's slow frames.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import struct
import sys

import numpy as np

from humanoid_arc_bme.onboard.nav.lidar_distance import LidarDistance
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.nav.runtime_hook import NavSession
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime import path_follow as PF
from humanoid_arc_bme.onboard.runtime.mapview import MapView
from humanoid_arc_bme.onboard.runtime.path_follow import NavSessionAdapter
from humanoid_arc_bme.onboard.runtime.planner2d import connect

MIN_WALK = 0.3


class Frame:
    def __init__(self, stamp, points):
        self.stamp, self.points = stamp, points


class Nav:
    def __init__(self, lidar_max_age: float):
        self.t, self.frame, self.rng = 0.0, None, np.random.default_rng(0)
        self._pose_t = self._plan_t = -1e9
        self.pose = None
        self.mv = MapView()
        self.nav = NavSessionAdapter(NavSession(), clock=lambda: self.t)
        self.stage = ObstacleStage(distance=LidarDistance(self, clock=lambda: self.t, max_age_s=lidar_max_age, z_min=0.2, z_max=1.1))
        connect(self.nav, self.mv, self.stage, MIN_WALK, lambda: self.t)
        PF.GOAL_LIMITS.update(json.loads(os.environ.get("NAV_LIMITS") or "{}"))      # test runs only
        print("GOAL_LIMITS", PF.GOAL_LIMITS, file=sys.stderr, flush=True)

    def latest(self):
        return self.frame

    def update(self, t, pose, points):
        self.t = t
        if t - self._pose_t >= 0.1 - 1e-9:
            self._pose_t = t
            x, y = np.asarray(pose[:2]) + self.rng.normal(0, 0.02, 2)
            yaw = pose[2] + self.rng.normal(0, 0.01)
            self.pose = Pose((float(x), float(y), 0.0), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
            self.mv.update_pose(self.pose, t)
            self.nav.external_pose(t, float(x), float(y), float(yaw))
        if points is not None and self.pose is not None:
            # points arrive in the world frame; the robot code wants them in its own yaw frame (z = height above the floor)
            yaw = pose[2]
            c, s = math.cos(yaw), math.sin(yaw)
            d = points[:, :2] - np.asarray(pose[:2])
            body = np.c_[d @ [c, s], d @ [-s, c], points[:, 2]]
            body = body[np.hypot(body[:, 0], body[:, 1]) > 0.35]                      # own body
            self.frame = Frame(t, body)
            self.mv.add_scan(self.pose, body, t)

    def handle(self, m: dict) -> dict:
        op = m["op"]
        self.update(m["t"], m["pose"], m.get("points"))
        if op == "goal":
            try:
                self.nav.start_goal(self.nav.plan_goal([tuple(m["goal"])]))
                return {"ok": True}
            except ValueError as e:
                return {"ok": False, "reason": str(e)}
        if op == "map":
            return {"ok": True}
        if self.t - self._plan_t >= 0.5:
            self._plan_t = self.t
            self.nav.maintain()
        res = self.stage.apply(self.nav.command(None))
        st = self.nav.status()
        return {"cmd": [float(v) for v in res.cmd], "guard": res.reason, "distance": res.distance, "state": st["state"], "stopped": st["goal_stopped"],
                "replans": st["replans"], "partial": st.get("partial"), "path": self.nav.goal_path}


def main() -> None:
    inp, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                   # anything printed goes to stderr, not into the protocol
    nav = None
    PF.TUNE.update(json.loads(os.environ.get("NAV_TUNE") or "{}"))        # test runs only: steering settings to compare
    print("NAV_TUNE", PF.TUNE, file=sys.stderr, flush=True)
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        m = pickle.loads(inp.read(struct.unpack("<I", head)[0]))
        if m["op"] == "reset":
            nav, reply = Nav(m.get("lidar_max_age", 1.0)), {"ok": True}
        else:
            reply = nav.handle(m)
        b = pickle.dumps(reply)
        out.write(struct.pack("<I", len(b)) + b)
        out.flush()


if __name__ == "__main__":
    main()
