"""Smooth click-to-go on a SONIC-like kinematic plant: speed floor 0.3 m/s (below it the robot steps in place), 0.5 s command delay, yaw rate cap
0.3 rad/s while walking, steady sideways drift, IDLE brake that glides a little. The sim case of 2026-11-28 (gates p1/p2): start (5, 0.95) facing
+y, waypoint (7.12, 2.83), goal (7.0, 3.3). Compares the old leg-by-leg mode with the smooth pure-pursuit mode (numbers are printed with -s)."""
import math
from collections import deque
from types import SimpleNamespace as NS

import pytest

from humanoid_arc_bme.navmap.service import SUCCEEDED, GoalConfig, GoalService
from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import RUNNING, ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")
DT = 0.05


def seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


class SonicPlant:
    FLOOR, LAG_S, WZ_WALK, DRIFT = 0.3, 0.5, 0.3, 0.05

    def __init__(self, start, yaw, cfg=None):
        self.ex = TaskExecutor(None, cfg or ExecutorConfig(min_walk_mps=0.3), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))
        self.x, self.y, self.yaw, self.t = start[0], start[1], yaw, 0.0
        self.q = deque([(0.0, 0.0, 0.0)] * int(self.LAG_S / DT))
        self.vb = (0.0, 0.0)               # actual body velocity (glides after an IDLE brake)
        self.trace, self.maxvy, self.minvx = [], 0.0, 1.0

    def obs(self):
        return TaskObservation(self.t, (self.x, self.y, self.yaw))

    def submit(self, cmd):
        return self.ex.submit(cmd, self.obs())

    def stop(self, why):
        self.ex.stop(why)

    def status(self):
        st = self.ex.status
        return {"state": st.state, "phase": st.phase, "message": st.message, "command": st.command, "safety": "ok", "reasons": []}

    def advance(self):
        out = self.ex.tick(self.obs(), DT)
        vx, vy, wz = out.base
        if out.brake:
            self.q = deque([(0.0, 0.0, 0.0)] * len(self.q))
            self.vb = (self.vb[0] * 0.5, self.vb[1] * 0.5)        # IDLE: the gait glides to a stop
        else:
            self.q.append((vx, vy, wz))
            vx, vy, wz = self.q.popleft()
            if vx != 0.0 or vy != 0.0:
                self.maxvy, self.minvx = max(self.maxvy, abs(vy)), min(self.minvx, vx)
            sp = math.hypot(vx, vy)
            self.vb = (vx, vy) if sp >= self.FLOOR - 1e-6 else (0.0, 0.0)   # under the floor SONIC steps in place
        walking = math.hypot(*self.vb) > 0.05
        wz = max(-self.WZ_WALK, min(self.WZ_WALK, wz)) if walking else max(-0.6, min(0.6, wz))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        bx = self.vb[0]
        by = self.vb[1] + (self.DRIFT if walking else 0.0)
        self.x += (c * bx - s * by) * DT
        self.y += (s * bx + c * by) * DT
        self.yaw += wz * DT
        self.t += DT
        self.trace.append((self.t, self.x, self.y, math.hypot(*self.vb)))


def run(smooth, poly, start, yaw, cfg=None, goal_xy=None, limit_s=300.0):
    pl = SonicPlant(start, yaw, cfg)
    clock = [0.0]
    env = lambda: {"pose": (pl.x, pl.y, pl.yaw), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    planner = NS(map_status=lambda: {"loaded": True},
                 plan=lambda s, g, dynamic_cells=(), profile=None: NS(ok=True, reason="", path=[tuple(s), *poly[1:]], length_m=sum(math.dist(a, b) for a, b in zip(poly, poly[1:])),
                                                                     unseen_frac=0.0),
                 turn_clear=lambda x, y, r: (True, ""))
    svc = GoalService(pl, planner, env, lambda: (0.0, 0.0, 0.0), GoalConfig(smooth_path=smooth), lambda: clock[0])
    g = poly[-1]
    r = svc.set_goal(g[0], g[1], 0.0)
    assert r["accepted"], r
    assert svc.confirm(r["id"], True)["started"]
    for i in range(int(limit_s / DT)):
        pl.advance()
        if i % 2 == 0:
            clock[0] = pl.t
            svc.tick()
        if svc.s.state != "RUNNING":
            break
    return pl, svc


def metrics(pl, poly):
    ct = max(min(seg_dist((x, y), a, b) for a, b in zip(poly, poly[1:])) for _, x, y, _ in pl.trace)
    length = sum(math.dist((a[1], a[2]), (b[1], b[2])) for a, b in zip(pl.trace, pl.trace[1:]))
    plan = sum(math.dist(a, b) for a, b in zip(poly, poly[1:]))
    # full stops on the way: speed < 0.1 m/s for >= 0.6 s after the robot has been walking (the run ends at the arrival: the final stop is not in it)
    stops, still, walked = [], 0.0, False
    for t, x, y, v in pl.trace:
        if v > 0.1:
            walked, still = True, 0.0
        elif walked:
            still += DT
            if abs(still - 0.6) < DT / 2:
                stops.append((t, x, y))
    return {"max_ct": ct, "len": length, "plan": plan, "mid_stops": len(stops),
            "final": math.dist((pl.x, pl.y), poly[-1]), "t": pl.t}


SIM = [(5.0, 0.95), (7.12, 2.83), (7.0, 3.3)]
THREE = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.5), (5.5, 2.5)]


def test_sim_case_old_vs_smooth():
    res = {}
    for name, smooth in (("old", False), ("smooth", True)):
        pl, svc = run(smooth, SIM, SIM[0], math.pi / 2)
        res[name] = metrics(pl, SIM)
        res[name]["state"], res[name]["reason"] = svc.s.state, svc.s.reason
        res[name]["maxvy"] = pl.maxvy
    for k, v in res.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
    new = res["smooth"]
    assert new["state"] == SUCCEEDED, new["reason"]
    assert new["mid_stops"] == 0
    assert new["final"] <= 0.45
    assert new["max_ct"] <= 0.35
    assert new["len"] <= new["plan"] * 1.25
    assert 0.0 < new["maxvy"] <= 0.3 + 1e-9                 # the diagonal walk uses vy within the permit


def test_three_leg_polyline_no_intermediate_stop_and_corner_rounded():
    """Written for the 0.61 rad diagonal. Since the user decision of 2026-11-30 (commit c360536: path_diag_max_rad 0.61 -> 0.2, forward + yaw only)
    the robot swings 0.35-0.36 m wide at the 90 degree corner, which this test's constant-length mock planner turns into an off-path replan
    ("no progress"). The test therefore sets the diagonal it was designed for explicitly (as the three closed-loop avoidance tests did, handoff.md)."""
    pl, svc = run(True, THREE, THREE[0], 0.0, cfg=ExecutorConfig(min_walk_mps=0.3, path_diag_max_rad=0.61, path_diag_wide_rad=0.61))
    m = metrics(pl, THREE)
    print("three-leg", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in m.items()})
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert m["mid_stops"] == 0 and m["final"] <= 0.45 and m["max_ct"] <= 0.6
    assert min(v for _, _, _, v in pl.trace[int(5 / DT):-int(3 / DT)]) >= 0.25        # never slower than ~the floor while walking


def test_smooth_without_diagonal_still_follows():
    cfg = ExecutorConfig(min_walk_mps=0.3, path_diagonal=False)
    pl, svc = run(True, SIM, SIM[0], math.pi / 2, cfg=cfg)
    m = metrics(pl, SIM)
    print("no-diagonal", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in m.items()})
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert pl.maxvy == 0.0 and m["mid_stops"] == 0
