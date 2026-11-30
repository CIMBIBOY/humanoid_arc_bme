"""F1 (spec_review): the real TaskExecutor on a kinematic plant with SONIC-like sideways drift. Per-leg Routes (the service) must keep the robot near the
planned polyline; one multi-waypoint Route (the old way) lets lateral error accumulate."""
import math
from types import SimpleNamespace as NS

from humanoid_arc_bme.navmap.service import SUCCEEDED, GoalConfig, GoalService
from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import RUNNING, ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")
POLY = [(0.0, 0.0), (2.5, 0.0), (2.5, 2.5), (5.0, 2.5), (5.0, 0.0)]
DRIFT = 0.08


def seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


class Plant:
    def __init__(self):
        self.ex = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))
        self.x, self.y, self.yaw, self.t, self.last = 0.0, 0.0, 0.0, 0.0, None
        self.worst = 0.0

    def obs(self):
        return TaskObservation(self.t, (self.x, self.y, self.yaw))

    def submit(self, cmd):
        return self.ex.submit(cmd, self.obs())

    def stop(self, why):
        self.ex.stop(why)

    def status(self):
        st = self.ex.status
        return {"state": st.state, "phase": st.phase, "message": st.message, "command": st.command, "safety": "ok", "reasons": []}

    def advance(self, dt=0.05):
        out = self.ex.tick(self.obs(), dt)
        vx, _, wz = out.base
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * vx - s * DRIFT * (1 if vx > 0 else 0)) * dt        # steady sideways drift (left) while walking
        self.y += (s * vx + c * DRIFT * (1 if vx > 0 else 0)) * dt
        self.yaw += wz * dt
        self.t += dt
        self.worst = max(self.worst, min(seg_dist((self.x, self.y), a, b) for a, b in zip(POLY, POLY[1:])))
        return out.status.state


def run_baseline():
    pl = Plant()
    pl.submit(Route(tuple(POLY[1:]), "map", relax=True))
    for _ in range(int(400 / 0.05)):
        if pl.advance() != RUNNING:
            break
    return pl


def run_service():
    pl = Plant()
    clock = [0.0]
    env = lambda: {"pose": (pl.x, pl.y, pl.yaw), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    planner = NS(map_status=lambda: {"loaded": True},
                 plan=lambda s, g, dynamic_cells=(), profile=None: NS(ok=True, reason="", path=[tuple(s), *POLY[1:]], length_m=15.0, unseen_frac=0.0),
                 turn_clear=lambda x, y, r: (True, ""))
    svc = GoalService(pl, planner, env, lambda: (0.0, 0.0, 0.0), GoalConfig(smooth_path=False), lambda: clock[0])
    r = svc.set_goal(5.0, 0.0, 0.0)
    assert r["accepted"] and svc.confirm(r["id"], True)["started"]
    for i in range(int(400 / 0.05)):
        pl.advance()
        if i % 2 == 0:
            clock[0] = pl.t
            svc.tick()
        if svc.s.state != "RUNNING":
            break
    return pl, svc


def test_per_leg_routes_keep_lateral_error_bounded_and_beat_one_long_route():
    base = run_baseline()
    pl, svc = run_service()
    print("baseline worst", round(base.worst, 3), "service worst", round(pl.worst, 3), svc.s.state, svc.s.reason)
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert pl.worst <= 0.25                                  # T4.1 bound
    assert pl.worst < base.worst                             # re-aiming each leg removes the accumulated sideways error
    assert math.hypot(pl.x - 5.0, pl.y - 0.0) <= 0.45          # tol_sonic_m 0.45 (2026-11-28); the live arrival stops inside 0.45 - 0.10
