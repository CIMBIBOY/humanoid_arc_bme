"""Fast closed-loop test of click-to-go with the ROBOT's own code: MapView, planner, follower adapter, LidarDistance, ObstacleStage.

Simulated: walls and boxes in 2D (boxes have a height), a 360 degree lidar with line of sight at several heights plus a floor ring, a
unicycle robot that delivers only part of the commanded yaw rate, lags the command, does not step below 0.3 m/s, and a noisy
localisation pose at 5 Hz. NOT simulated: the gait, falls, DLIO drift, glass, the real scan pattern.

    python3 scripts/sim2d_click_to_go.py [--runs 40] [--seed 0] [-v]
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from humanoid_arc_bme.onboard.nav.lidar_distance import LidarDistance  # noqa: E402
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage  # noqa: E402
from humanoid_arc_bme.onboard.nav.runtime_hook import NavSession  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose  # noqa: E402
from humanoid_arc_bme.onboard.runtime.mapview import MapView  # noqa: E402
from humanoid_arc_bme.onboard.runtime.path_follow import NavSessionAdapter  # noqa: E402
from humanoid_arc_bme.onboard.runtime.planner2d import connect  # noqa: E402

BODY_RADIUS = 0.25
YAW_GAIN = 0.6
DELAY_S = 0.0                                   # extra pure delay before the robot reacts (SONIC in Isaac: about 0.4 s on top of the lag)
RAMP = False                                    # the runtime's operator ramp (vx 0.5 m/s2, wz 1 rad/s2) between navigation and robot
MIN_WALK = 0.3                                  # config/robot_runtime.yaml groot.min_walk_speed
HEIGHTS = (0.3, 0.6, 0.9)
ANGLES = np.linspace(-math.pi, math.pi, 720, endpoint=False)


def box(cx, cy, w, d, h=1.5):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    return [(x0, y0, x1, y0, h), (x1, y0, x1, y1, h), (x1, y1, x0, y1, h), (x0, y1, x0, y0, h)]


def room(rng, n_boxes):
    """An 8 x 6 m room with a few boxes; start left, goal right."""
    seg = box(3.0, 0.0, 8.0, 6.0)
    start, goal = np.array([0.0, rng.uniform(-1.5, 1.5)]), np.array([6.0, rng.uniform(-1.5, 1.5)])
    boxes = []
    while len(boxes) < n_boxes:
        c = rng.uniform([1.0, -2.4], [5.0, 2.4])
        w, d = rng.uniform(0.3, 1.0, 2)
        if min(np.linalg.norm(c - start), np.linalg.norm(c - goal)) > 1.2:
            boxes.append(box(c[0], c[1], w, d, rng.uniform(0.5, 1.5)))
    return seg + [s for b in boxes for s in b], start, goal


def raycast(segs, x, y):
    """(ranges (n_heights, n_angles)) to the first segment at least as tall as each scan height."""
    s = np.asarray(segs, float)
    a, e = s[:, :2] - (x, y), s[:, 2:4] - s[:, :2]
    dx, dy = np.cos(ANGLES)[:, None], np.sin(ANGLES)[:, None]
    den = dx * e[:, 1] - dy * e[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
        u = (a[:, 0] * dy - a[:, 1] * dx) / den
    hit = (np.abs(den) > 1e-9) & (t > 0.05) & (u >= 0) & (u <= 1)
    return np.stack([np.where(hit & (s[:, 4] >= h), t, np.inf).min(axis=1) for h in HEIGHTS])


def clearance(segs, p):
    s = np.asarray(segs, float)
    a, e = s[:, :2], s[:, 2:4] - s[:, :2]
    t = np.clip(((p - a) * e).sum(axis=1) / (e * e).sum(axis=1), 0, 1)
    return float(np.linalg.norm(p - a - t[:, None] * e, axis=1).min())


class Frame:
    def __init__(self, stamp, points):
        self.stamp, self.points = stamp, points


class Sim:
    def __init__(self, segs, start, yaw, rng, yaw_gain=None, replan=True):
        self.replan = replan
        self.segs, self.rng, self.gain = list(segs), rng, YAW_GAIN if yaw_gain is None else yaw_gain
        self.t, self.p, self.yaw = 100.0, np.array(start, float), yaw
        self.vx = self.wz = 0.0
        self._rv = self._rw = 0.0
        self._queue = []
        self.frame = None
        self.mv = MapView()
        self.nav = NavSessionAdapter(NavSession(), clock=lambda: self.t)
        self.stage = ObstacleStage(distance=LidarDistance(self, clock=lambda: self.t, z_min=0.2, z_max=1.1))
        connect(self.nav, self.mv, self.stage, MIN_WALK, lambda: self.t)

    def latest(self):                                    # the lidar source
        return self.frame

    def sense(self):
        r = raycast(self.segs, *self.p)
        rel = ANGLES - self.yaw
        pts = []
        for h, rr in zip(HEIGHTS, r):
            ok = np.isfinite(rr) & (rr < 12)
            d = rr[ok] + self.rng.normal(0, 0.01, ok.sum())
            pts.append(np.c_[d * np.cos(rel[ok]), d * np.sin(rel[ok]), np.full(ok.sum(), h)])
        rr = self.rng.uniform(0.8, 7.0, 1500)                      # floor returns, only up to the first wall in that direction
        k = self.rng.integers(0, len(ANGLES), 1500)
        ok = rr < r[0][k]
        pts.append(np.c_[rr[ok] * np.cos(rel[k][ok]), rr[ok] * np.sin(rel[k][ok]), self.rng.normal(0, 0.01, ok.sum())])
        self.frame = Frame(self.t, np.vstack(pts))

    def localise(self):
        x, y = self.p + self.rng.normal(0, 0.02, 2)
        yaw = self.yaw + self.rng.normal(0, 0.02)
        pose = Pose((float(x), float(y), 0.0), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
        self.mv.update_pose(pose, self.t)
        self.nav.external_pose(self.t, float(x), float(y), float(yaw))
        self.mv.add_scan(pose, self.frame.points, self.t)

    def step(self, k, dt=0.05):
        self.t += dt
        if k % 2 == 0:
            self.sense()
        if k % 4 == 0:
            self.localise()
        if self.replan and k % 10 == 0:
            self.nav.maintain()
        res = self.stage.apply(self.nav.command(None))
        vx, _, wz = res.cmd
        a = dt / 0.3                                                # first-order lag of the gait
        if RAMP:
            self._rv += max(-0.5 * dt, min(0.5 * dt, vx - self._rv))
            self._rw += max(-1.0 * dt, min(1.0 * dt, wz - self._rw))
            vx, wz = self._rv, self._rw
        vx = 0.0 if abs(vx) < MIN_WALK else vx                       # the robot's dead band: sent as idle
        if DELAY_S > 0:
            self._queue.append((vx, wz))
            vx, wz = self._queue.pop(0) if len(self._queue) > int(round(DELAY_S / dt)) else (0.0, 0.0)
        self.vx += a * (vx - self.vx)
        self.wz += a * (wz * self.gain - self.wz)
        v = 0.0 if abs(self.vx) < 0.05 else self.vx          # coasting out of the lag
        self.p = self.p + v * dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.yaw += self.wz * dt
        return res


def run_one(seed, scenario, verbose=False):
    rng = np.random.default_rng(seed)
    segs, start, goal = room(rng, int(rng.integers(1, 5)))
    sim = Sim(segs, start, rng.uniform(-math.pi, math.pi), rng)
    for k in range(40):                                              # stand and map for 2 s
        sim.t += 0.05
        sim.sense()
        sim.localise()
    try:
        sim.nav.start_goal(sim.nav.plan_goal([tuple(goal)]))
    except ValueError as e:
        return "refused: " + str(e), math.inf, 0
    low, dropped, blocked_ticks, k = math.inf, False, 0, 0
    for k in range(int(150 / 0.05)):
        res = sim.step(k)
        if scenario == "new_box" and not dropped and np.linalg.norm(sim.p - start) > 1.0:
            path = np.asarray(sim.nav.goal_path)                      # drop a box on the route ahead, at least 1.2 m away
            dense = np.vstack([a + (b - a) * np.linspace(0, 1, 40)[:, None] for a, b in zip(path[:-1], path[1:])])
            far = [q for q in dense if 1.2 < np.linalg.norm(q - sim.p) < 1.8 and np.linalg.norm(q - goal) > 0.9]
            if far:
                sim.segs += box(far[0][0], far[0][1], 0.5, 0.5, 1.0)
                dropped = True
        low = min(low, clearance(sim.segs, sim.p))
        blocked_ticks += res.reason == "blocked"
        st = sim.nav.status()
        if low < BODY_RADIUS - 0.05:
            out = "COLLISION"
            break
        if st["state"] == "SUCCEEDED" and not st.get("partial"):
            out = "reached"
            break
        if st["goal_stopped"] and not st["goal_stopped"].startswith("waiting"):
            out = "stopped: " + (st["goal_stopped"] or st["reason"])
            break
    else:
        out = "stuck (150 s)" + (", blocked by the guard" if blocked_ticks > 200 else "")
    if scenario == "new_box" and not dropped:
        out += " [no box dropped]"
    if verbose:
        print(seed, scenario, out, f"min clearance {low:.2f}", f"t={k * 0.05:.0f}s", "replans", getattr(sim.nav, "replans", 0))
    return out, low, getattr(sim.nav, "replans", 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--yaw-gain", type=float, default=0.6, help="part of the commanded yaw rate the robot delivers")
    args = ap.parse_args()
    YAW_GAIN = args.yaw_gain
    for scenario in ("static", "new_box"):
        res = [run_one(args.seed + i, scenario, args.v) for i in range(args.runs)]
        print(f"== {scenario}: {args.runs} rooms")
        for name, n in Counter(r[0] for r in res).most_common():
            print(f"   {n:3d}  {name}")
        lows = [r[1] for r in res if math.isfinite(r[1])]
        print(f"   smallest clearance to anything: {min(lows):.2f} m (body radius {BODY_RADIUS} m); replans {sum(r[2] for r in res)}")
