"""GoalService tests with a fake gateway (executor), fake planner and fake clock. No Isaac, no ROS."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from humanoid_arc_bme.navmap.service import FAILED, OWN_STOP_PREFIX, PLANNED, RUNNING, STOPPED, SUCCEEDED, GoalConfig, GoalService
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.task.executor import TaskStatus


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


class FakeGateway:
    def __init__(self):
        self.state, self.phase, self.message = "idle", "", ""
        self.safety, self.reasons = "ok", []
        self.routes, self.stops, self.refuse = [], [], ""

    def submit(self, cmd):
        if self.refuse:
            return TaskStatus("failed", "", self.refuse, "Route")
        assert isinstance(cmd, Route)
        self.routes.append(cmd)
        self.state, self.phase, self.message = "running", "turn", ""
        return TaskStatus("running", "turn", "", "Route")

    def stop(self, why):
        self.stops.append(why)
        if self.state == "running":
            self.state, self.message = "failed", why

    def status(self):
        return {"state": self.state, "phase": self.phase, "message": self.message, "command": "Route", "safety": self.safety,
                "reasons": list(self.reasons)}


class FakePlanner:
    """Straight line start -> goal, with optional waypoint list; length shrinks as you get closer unless `lengths` is given."""

    def __init__(self):
        self.calls, self.lengths, self.fail, self.mid, self.turn_ok, self.goal_shift = [], [], "", [], True, (0, 0)
        self.narrow, self.door = [], None        # narrow: passages reported with every plan; door: (x, y) a dynamic cell within 0.3 m of closes it

    def map_status(self):
        return {"loaded": True, "map_id": "m"}

    def plan(self, start, goal, dynamic_cells=(), profile=None):
        self.calls.append({"start": start, "goal": goal, "dyn": list(dynamic_cells), "profile": profile})
        if self.fail:
            return NS(ok=False, reason=self.fail, path=[], length_m=0)
        if self.door and any(math.dist(c[:2], self.door) <= 0.3 for c in dynamic_cells):
            return NS(ok=False, reason="narrow passage: every route is narrower than 2 x 0.30 m", path=[], length_m=0)
        g = (goal[0] + self.goal_shift[0], goal[1] + self.goal_shift[1])
        path = [tuple(start), *self.mid, g]
        n = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        if self.lengths:
            n = self.lengths.pop(0)
        return NS(ok=True, reason="", path=path, length_m=n, unseen_frac=0.1, narrow=list(self.narrow))

    def turn_clear(self, x, y, r):
        return (True, "") if self.turn_ok else (False, "wall within 0.3 m")


def make(min_walk=0.3, **cfg):
    clock, gw, pl = Clock(), FakeGateway(), FakePlanner()
    env = {"pose": (0.0, 0.0, 0.0), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": min_walk}
    dyn = []
    cfg.setdefault("smooth_path", False)       # these tests pin the OLD leg-by-leg mode (the default is the smooth Route now: test_goal_service_smooth.py)
    svc = GoalService(gw, pl, lambda: dict(env), lambda: (0.0, 0.0, 0.0), GoalConfig(**cfg), clock, dynamic_cells=lambda: list(dyn))
    return svc, gw, pl, env, clock, dyn


def start(svc, goal=(3.0, 0.0, 0.0), accept=True):
    r = svc.set_goal(*goal)
    assert r["accepted"], r
    c = svc.confirm(r["id"], accept)
    assert c["started"], c
    return r


def finish_leg(svc, gw, env, to=None):
    """The executor reports the leg done with the robot at `to` (odom)."""
    if to is not None:
        env["pose"] = (to[0], to[1], env["pose"][2])
    gw.state = "succeeded"
    svc.tick()


# ---------------------------------------------------------------- refusals
def test_refusal_reasons():
    svc, gw, pl, env, clock, _ = make()
    env["pose_healthy"] = False
    assert svc.set_goal(1, 0, 0)["reason"] == "no healthy pose"
    env["pose_healthy"] = True
    env["armed"] = False
    assert "not armed" in svc.set_goal(1, 0, 0)["reason"]
    env["armed"] = True
    env["mode"] = "teleop"
    assert "not ros" in svc.set_goal(1, 0, 0)["reason"]
    env["mode"] = "ros"
    gw.state = "running"
    assert "busy" in svc.set_goal(1, 0, 0)["reason"]
    gw.state = "idle"
    pl.fail = "wall / furniture"
    assert svc.set_goal(1, 0, 0)["reason"] == "wall / furniture"
    pl.fail = ""
    assert "finite" in svc.set_goal(float("nan"), 0, 0)["reason"]
    svc.t_fn = lambda: None
    assert "relocalise" in svc.set_goal(1, 0, 0)["reason"]
    assert not gw.routes


def test_no_map_refused():
    svc, gw, pl, *_ = make()
    pl.map_status = lambda: {"loaded": False}
    assert svc.set_goal(1, 0, 0)["reason"] == "no map loaded"


def test_confirm_requires_relaxation_under_sonic_and_ttl():
    svc, gw, pl, env, clock, _ = make()
    r = svc.set_goal(3, 0, 0)
    assert "SONIC" in r["relaxations"][0] and r["confirm_with"]["accept_relaxations"] is True
    assert "accept the relaxations" in svc.confirm(r["id"], False)["reason"]
    assert svc.s.state == PLANNED
    clock.t += 31
    assert "expired" in svc.confirm(r["id"], True)["reason"]
    assert not gw.routes
    assert svc.confirm("nope", True)["started"] is False


def test_wbc_profile_tolerance_and_no_relax_needed():
    svc, gw, pl, env, clock, _ = make(min_walk=0.0)
    r = svc.set_goal(3, 0, 0)
    assert r["goal_tolerance_m"] == 0.15 and r["relaxations"] == []
    assert svc.confirm(r["id"], False)["started"]
    assert gw.routes[0].relax is False
    assert pl.calls[0]["profile"]["min_leg_m"] == 0.2


def test_submit_refused_fails_session():
    svc, gw, *_ = make()
    r = svc.set_goal(3, 0, 0)
    gw.refuse = "no walking profile configured"
    c = svc.confirm(r["id"], True)
    assert not c["started"] and "submit refused" in c["reason"] and svc.s.state == FAILED


# ---------------------------------------------------------------- leg re-aim (F1)
def test_each_leg_is_its_own_single_waypoint_route_from_current_pose():
    svc, gw, pl, env, clock, _ = make()
    pl.mid = [(2.0, 0.0), (2.0, 2.0)]
    start(svc, (4.0, 2.0, 0.0))
    assert len(gw.routes) == 1 and gw.routes[0].waypoints == ((2.0, 0.0),) and gw.routes[0].frame == "map"
    finish_leg(svc, gw, env, to=(1.85, -0.2))              # arrived with sideways error
    assert len(gw.routes) == 2 and gw.routes[1].waypoints == ((2.0, 2.0),)
    finish_leg(svc, gw, env, to=(2.2, 1.9))
    assert len(gw.routes) == 3 and gw.routes[2].waypoints == ((4.0, 2.0),)
    assert all(len(r.waypoints) == 1 for r in gw.routes)
    finish_leg(svc, gw, env, to=(3.9, 2.0))
    assert svc.s.state == SUCCEEDED


def test_legs_are_converted_with_T_gmap_odom():
    svc, gw, pl, env, clock, _ = make()
    svc.t_fn = lambda: (1.0, 2.0, math.pi / 2)             # p_gmap = R(90deg) p_odom + (1, 2)
    env["pose"] = (0.0, 0.0, 0.0)                          # gmap (1, 2)
    pl.mid = []
    r = svc.set_goal(1.0, 5.0, 0.0)                        # gmap goal 3 m "ahead" in +y_g = +x_odom... odom (3, 0)
    assert pl.calls[0]["start"] == pytest.approx((1.0, 2.0))
    svc.confirm(r["id"], True)
    assert gw.routes[0].waypoints[0] == pytest.approx((3.0, 0.0), abs=1e-9)


def test_long_leg_is_chunked_under_the_route_limit():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (40.0, 0.0, 0.0))
    assert gw.routes[0].waypoints[0] == pytest.approx((25.0, 0.0))
    finish_leg(svc, gw, env, to=(25.0, 0.0))
    assert gw.routes[1].waypoints[0] == pytest.approx((40.0, 0.0))
    finish_leg(svc, gw, env, to=(40.0, 0.0))
    assert svc.s.state == SUCCEEDED


def test_turn_footprint_checked_against_map_on_turns_only():
    svc, gw, pl, env, clock, _ = make()
    pl.turn_ok = False
    r = svc.set_goal(3, 0, 0)                              # heading 0, goal straight ahead: no turn needed
    assert svc.confirm(r["id"], True)["started"]
    svc2, gw2, pl2, env2, *_ = make()
    pl2.turn_ok = False
    r = svc2.set_goal(0, 3, 0)                             # needs a 90 degree turn
    c = svc2.confirm(r["id"], True)
    assert not c["started"] and "no room to turn" in c["reason"] and not gw2.routes


# ---------------------------------------------------------------- arrival
def test_arrival_tolerances():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    finish_leg(svc, gw, env, to=(2.75, 0.0))
    assert svc.s.state == SUCCEEDED
    svc, gw, pl, env, clock, _ = make(min_walk=0.0)
    start(svc, accept=False)
    finish_leg(svc, gw, env, to=(2.75, 0.0))               # 0.25 m: fine for SONIC, not for WBC (0.15) -> final approach replan
    assert svc.s.state == RUNNING and svc.s.replans == 1
    assert svc.events[-2]["trigger"] == "arrival"


def test_arrival_too_far_fails():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    finish_leg(svc, gw, env, to=(2.0, 0.0))
    assert svc.s.state == FAILED and "1.00 m from the goal" in svc.s.reason


# ---------------------------------------------------------------- revoke
@pytest.mark.parametrize("change,word", [({"armed": False}, "disarmed"), ({"fault": "tilt"}, "fault"), ({"mode": "teleop"}, "mode"),
                                         ({"pose_healthy": False}, "localizer")])
def test_revoke_on_env_changes_and_no_resume(change, word):
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    env.update(change)
    svc.tick()
    assert svc.s.state == STOPPED and word in svc.s.reason
    assert gw.stops and gw.stops[-1].startswith(OWN_STOP_PREFIX)
    n = len(gw.routes)
    env.update(armed=True, fault="", mode="ros", pose_healthy=True)
    for _ in range(50):
        clock.t += 1
        svc.tick()
    assert len(gw.routes) == n and svc.s.state == STOPPED


def test_operator_stop_is_not_mistaken_for_own_stop():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    gw.stop("operator stop (gateway)")                    # what /api/stop does: executor FAILED with that message
    svc.tick()
    assert svc.s.state == STOPPED and "operator stop" in svc.s.reason
    assert svc.s.replans == 0 and len(gw.routes) == 1


def test_own_stop_tagged_and_flag_cleared():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    svc.cancel()
    assert gw.stops[-1].startswith(OWN_STOP_PREFIX) and svc._own_stop is False and svc.s.state == STOPPED


def test_hold_release_over_one_second_revokes():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    env["held"] = False
    svc.tick()
    clock.t += 0.8
    svc.tick()
    assert svc.s.state == RUNNING
    env["held"] = True
    clock.t += 0.1
    svc.tick()                                             # a short release does not revoke
    env["held"] = False
    clock.t += 0.1
    svc.tick()
    clock.t += 1.2
    svc.tick()
    assert svc.s.state == STOPPED and "HOLD" in svc.s.reason


def test_unknown_executor_failure_stops_not_replans():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    gw.state, gw.message = "failed", "pose estimate lost"
    svc.tick()
    assert svc.s.state == STOPPED and svc.s.replans == 0


def test_localizer_reloc_lost_revokes():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    svc.t_fn = lambda: None
    svc.tick()
    assert svc.s.state == STOPPED and "relocalisation" in svc.s.reason


# ---------------------------------------------------------------- caps
def test_session_deadline():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))                               # deadline = 2*3/0.3 + 90 = 110 s
    clock.t += 109
    env["pose"] = (0.5, 0, 0)
    svc.tick()
    assert svc.s.state == RUNNING
    clock.t += 2
    svc.tick()
    assert svc.s.state == FAILED and "deadline" in svc.s.reason


def test_deadline_capped_at_600():
    svc, gw, pl, *_ = make()
    r = svc.set_goal(100, 0, 0)
    assert r["limits"]["deadline_s"] == 600 and r["limits"]["distance_cap_m"] == 60.0


def test_distance_cap_across_resubmits():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))                               # cap = min(60, 2*3) = 6 m
    for i in range(14):
        env["pose"] = (0.0, 0.0 if i % 2 else 0.9, 0.0)   # walks 0.9 m per tick back and forth (below the 1 m jump filter)
        clock.t += 0.1
        svc.tick()
        if svc.s.state != RUNNING:
            break
    assert svc.s.state == FAILED and "distance cap" in svc.s.reason


# ---------------------------------------------------------------- replans
def blocked(svc, gw, clock, secs=3.2, reasons=("obstacle_stop",)):
    gw.safety, gw.reasons = "stop", list(reasons)
    svc.tick()
    clock.t += secs
    svc.tick()


def test_blocked_replan_adds_dynamic_cells_and_resubmits_with_same_relax():
    svc, gw, pl, env, clock, dyn = make()
    dyn.extend([(1.0, 0.0), (1.1, 0.0)])
    pl.mid = [(3.0, 0.0)]
    start(svc, (3.0, 0.0, 0.0), accept=True)
    pl.lengths = [2.0]                                     # first plan was 3.0 -> replan 2.0: progress 1.0 >= 0.5
    env["pose"] = (0.4, 0.0, 0.0)
    blocked(svc, gw, clock)
    assert svc.s.state == RUNNING and svc.s.replans == 1
    assert len(gw.routes) == 2 and gw.routes[1].relax is True
    assert [c[:2] for c in pl.calls[-1]["dyn"]] == [(1.0, 0.0), (1.1, 0.0)]
    assert any(e["kind"] == "replan" and e["trigger"] == "blocked" and e["added_cells"] == 2 for e in svc.events)
    assert any(s.startswith(OWN_STOP_PREFIX) for s in gw.stops)


def test_blocked_before_3s_does_not_replan():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    blocked(svc, gw, clock, secs=2.0)
    assert svc.s.replans == 0 and len(gw.routes) == 1
    gw.safety = "ok"
    svc.tick()
    assert svc.s.blocked_since is None


def test_replan_never_relaxes_if_operator_declined():
    svc, gw, pl, env, clock, _ = make(min_walk=0.0)
    start(svc, accept=False)
    pl.lengths = [1.0]
    env["pose"] = (0.5, 0, 0)
    blocked(svc, gw, clock)
    assert svc.s.replans == 1 and gw.routes[-1].relax is False


def test_replan_cap_three_then_fail():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (30.0, 0, 0))
    lens = [29.0, 27.0, 25.0]
    for i in range(3):
        pl.lengths = [lens[i]]
        env["pose"] = (0.6 * (i + 1), 0.0, 0.0)           # the robot moves between stops (same-place stops would be a persistent obstacle)
        blocked(svc, gw, clock)
        assert svc.s.replans == i + 1 and svc.s.state == RUNNING
        gw.safety = "ok"
        gw.state = "running"
        svc.tick()
    env["pose"] = (2.4, 0.0, 0.0)
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "replan cap" in svc.s.reason
    assert len(gw.routes) == 4


def test_progress_rule_rejects_replan_that_is_not_shorter():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))                               # plan 5.0
    pl.lengths = [4.7]                                     # only 0.3 shorter
    env["pose"] = (0.4, 0.0, 0.0)                          # the robot has moved >= 0.3 m: the rule applies
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "no progress" in svc.s.reason
    assert any(e["kind"] == "replan_failed" and e["why"] == "no progress" for e in svc.events)


def test_same_goal_rule():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    pl.goal_shift = (0.5, 0.0)                             # planner snaps the goal 0.5 m away: refused
    pl.lengths = [3.0]
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "move the goal" in svc.s.reason
    assert pl.calls[-1]["goal"] == (5.0, 0.0, 0.0)         # replans always aim at the confirmed click


def test_replan_no_path_fails_with_reason():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    pl.fail = "doorway blocked: no path"
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "no path" in svc.s.reason and svc.s.replans == 0


def test_floor_missing_writes_drop_corridor_and_logs():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    pl.lengths = [4.0]
    blocked(svc, gw, clock, reasons=("ground_not_ok",))
    dyn = pl.calls[-1]["dyn"]
    assert dyn and all(d[2] == "drop" for d in dyn)
    assert min(d[0] for d in dyn) > 0.05 and max(d[0] for d in dyn) == pytest.approx(1.0, abs=0.01)
    assert max(abs(d[1]) for d in dyn) <= 0.31
    assert svc.events[-2]["trigger"] == "floor-missing" if svc.events[-1]["kind"] == "leg" else True


def test_executor_blocked_failure_also_replans():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    pl.lengths = [4.0]
    gw.state, gw.message = "failed", "blocked: the safety layer has stopped the robot"
    svc.tick()
    assert svc.s.replans == 1


def test_stuck_triggers_replan_and_off_path():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    gw.phase = "go"
    svc.tick()
    clock.t += 16
    pl.lengths = [4.0]
    svc.tick()
    assert svc.s.replans == 1 and any(e.get("trigger") == "stuck" for e in svc.events)
    # off path: leg from (0,0) to (5,0); robot drifts 0.5 m sideways while progressing
    gw.phase = "go"
    env["pose"] = (1.0, 0.5, 0.0)
    pl.lengths = [3.0]
    svc.tick()
    assert svc.s.replans == 2 and any(e.get("trigger") == "off-path" for e in svc.events)


def test_status_contains_log_and_limits():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    st = svc.status()
    assert st["state"] == RUNNING and st["limits"]["max_replans"] == 3 and st["events"] and st["path"]


# ---------------------------------------------------------------- walked_m: anchor-based progress
def test_walked_ignores_localizer_noise():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))
    gw.phase = "turn"
    rng = np.random.default_rng(1)
    for _ in range(1200):                                  # 60 s at 20 Hz, 5 mm jitter per axis around a standing robot
        env["pose"] = (0.003 + rng.normal(0, 0.005), 0.003 + rng.normal(0, 0.005), 0.0)
        clock.t += 0.05
        svc.tick()
        if svc.s.state != RUNNING:
            break
    assert svc.s.walked_m < 0.1, svc.s.walked_m
    assert svc.s.raw_path_m > 2.0                          # the old measure would have claimed this much


def test_walked_counts_real_motion_with_noise():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (9.0, 0, 0))
    rng = np.random.default_rng(2)
    for i in range(300):                                   # 3 m at 0.2 m/s with 5 mm jitter
        env["pose"] = (0.01 * i + rng.normal(0, 0.005), rng.normal(0, 0.005), 0.0)
        clock.t += 0.05
        svc.tick()
    assert abs(svc.s.walked_m - 3.0) <= 0.1, svc.s.walked_m


def test_walked_ignores_pose_jump():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (9.0, 0, 0))
    env["pose"] = (5.0, 0.0, 0.0)
    clock.t += 0.05
    svc.tick()
    env["pose"] = (5.5, 0.0, 0.0)
    clock.t += 0.05
    svc.tick()
    assert abs(svc.s.walked_m - 0.5) <= 0.06


# ---------------------------------------------------------------- runner stops: bounded cells, retries, persistence
def stop_with_cell(gw, xy, reasons=("obstacle_stop",), n=30):
    gw.safety, gw.reasons = "stop", list(reasons)
    gw.nearest_cell = {"xy": list(xy), "z": [0.1, 1.2], "n_points": n}


def tick_for(svc, clock, secs, dt=0.1):
    for _ in range(int(secs / dt)):
        clock.t += dt
        svc.tick()


def patch_status(gw):
    base = gw.status
    gw.nearest_cell = None

    def status():
        st = base()
        if gw.nearest_cell is not None and gw.safety == "stop":
            st["nearest_cell"] = gw.nearest_cell
        return st
    gw.status = status


def test_false_stop_at_start_adds_nothing_then_retries_then_proceeds():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    start(svc, (3.0, 0, 0))
    stop_with_cell(gw, (0.05, 0.0))                         # the whole disc is inside the start footprint (0.4 m)
    tick_for(svc, clock, 3.3)
    assert svc.s.state == RUNNING and svc.s.replans == 0 and svc.s.retries == 1      # not counted as a replan, not failed
    assert not pl.calls[-1]["dyn"] and any(e["kind"] == "replan_retry_wait" and e["added_cells"] == 0 for e in svc.events)
    assert len(gw.routes) == 1
    gw.safety, gw.nearest_cell = "ok", None                 # the stop clears (it was false)
    tick_for(svc, clock, 3.2)
    assert len(gw.routes) == 2 and any(e["kind"] == "retry" for e in svc.events)
    env["pose"] = (1.0, 0.0, 0.0)
    gw.phase = "go"
    tick_for(svc, clock, 1.0)
    assert svc.s.state == RUNNING and svc.s.retries == 1


def test_stop_cells_are_a_small_capped_disc_around_the_reported_cell():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    start(svc, (6.0, 0, 0))
    pl.lengths = [5.0]
    env["pose"] = (0.5, 0.0, 0.0)
    stop_with_cell(gw, (1.5, 0.2))
    tick_for(svc, clock, 3.3)
    dyn = [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]
    assert 0 < len(dyn) <= 40 and all(math.dist(c[:2], (1.5, 0.2)) <= 0.36 for c in dyn)


def test_blocked_cells_expire_by_time_and_distance():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    start(svc, (9.0, 0, 0))
    pl.lengths = [8.0]
    env["pose"] = (0.5, 0.0, 0.0)
    stop_with_cell(gw, (1.5, 0.0))
    tick_for(svc, clock, 3.3)
    assert [c for c in svc.s.dynamic if c[2] == "blocked"]
    gw.safety, gw.nearest_cell, gw.state = "ok", None, "running"
    clock.t += 21.0
    pl.lengths = [7.0]
    env["pose"] = (0.9, 0.0, 0.0)
    stop_with_cell(gw, (1.3, 2.0), reasons=("lidar_stop",))   # other cause, other place
    tick_for(svc, clock, 3.3)
    assert all(math.dist(c[:2], (1.3, 2.0)) <= 0.36 for c in svc.s.dynamic if c[2] == "blocked")   # the old disc expired
    # distance: robot walks > 1.5 m away from the second disc
    gw.safety, gw.nearest_cell, gw.state = "ok", None, "running"
    pl.lengths = [5.0]
    env["pose"] = (3.5, 0.0, 0.0)
    stop_with_cell(gw, (4.5, 0.0), reasons=("third",))
    tick_for(svc, clock, 3.3)
    assert all(math.dist(c[:2], (4.5, 0.0)) <= 0.36 for c in svc.s.dynamic if c[2] == "blocked")


def test_doorway_stays_open_after_a_single_false_stop():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    pl.narrow, pl.door = [{"centre": [1.2, 0.0], "width_m": 0.85}], (1.2, 0.0)
    start(svc, (3.0, 0, 0))
    pl.lengths = [2.4]
    env["pose"] = (0.5, 0.0, 0.0)
    stop_with_cell(gw, (1.2, 0.0))                          # the stop is reported IN the doorway
    tick_for(svc, clock, 3.3)
    assert svc.s.state == RUNNING and svc.s.replans == 1, svc.s.reason
    assert not [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]


def test_doorway_closes_if_planner_would_fail_and_robot_did_not_move():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    pl.door = (1.2, 0.0)                                    # no narrow info: the guard cannot help, the fallback must
    start(svc, (3.0, 0, 0))
    stop_with_cell(gw, (1.2, 0.0))
    tick_for(svc, clock, 3.3)
    assert svc.s.state == RUNNING and any(e["kind"] == "blocked_cells_dropped" for e in svc.events)


def test_repeated_stop_at_the_same_place_fails_persistent_obstacle():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    start(svc, (3.0, 0, 0))
    env["pose"] = (0.5, 0.0, 0.0)
    for i in range(3):
        gw.state = "running"
        stop_with_cell(gw, (1.5, 0.0))
        pl.lengths = [2.0 - 0.6 * i]
        tick_for(svc, clock, 3.3)
        if svc.s.state != RUNNING:
            break
    assert svc.s.state == FAILED and "persistent obstacle at (1.50, 0.00)" in svc.s.reason, svc.s.reason


def test_same_place_stops_outside_the_window_are_not_persistent():
    svc, gw, pl, env, clock, _ = make()
    patch_status(gw)
    start(svc, (30.0, 0, 0))
    env["pose"] = (0.5, 0.0, 0.0)
    for i in range(3):
        gw.state, gw.safety = "running", "ok"
        clock.t += 16.0
        stop_with_cell(gw, (1.5, 0.0))
        pl.lengths = [29.0 - 2 * i]
        tick_for(svc, clock, 3.3)
    assert "persistent" not in svc.s.reason


def test_progress_rule_after_movement_and_retry_limit_before():
    # moved >= 0.3 m: a not-shorter plan fails at once
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    env["pose"] = (0.5, 0.0, 0.0)
    pl.lengths = [4.8]
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "no progress" in svc.s.reason and svc.s.retries == 0
    # not moved: two retries (3 s apart), then the rule applies; different stop causes so it is not a persistent obstacle
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    for i, why in enumerate(("a_stop", "b_stop", "c_stop")):
        gw.state, gw.safety, gw.reasons = "running", "ok", []
        blocked(svc, gw, clock, reasons=(why,))
        if i < 2:
            assert svc.s.state == RUNNING and svc.s.retries == i + 1
            clock.t += 3.1
            svc.tick()
            assert len(gw.routes) == i + 2
    assert svc.s.state == FAILED and "no progress" in svc.s.reason and svc.s.replans == 0


# ---------------------------------------------------------------- agreed stop fields (nearest_cell, guard, turn_only, messages)
def patch_guard(gw):
    """status()['nearest_cell'] and status()['guard'] like StackCommandService."""
    base = gw.status
    gw.cell, gw.guard_extra = None, {}

    def status():
        st = base()
        if gw.safety == "stop":
            st["nearest_cell"] = gw.cell
            st["guard"] = {"nearest_cell": gw.cell, "turn_allowed": True, **gw.guard_extra}
        return st
    gw.status = status


def cell(xy, source="costmap", z=(0.1, 0.8), frame="odom", n=20):
    return {"xy": list(xy), "z": list(z) if z else None, "n_points": n, "frame": frame, "source": source}


def test_reads_nearest_cell_from_status_and_copies_guard_into_events():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    start(svc, (6.0, 0, 0))
    pl.lengths = [5.0]
    env["pose"] = (0.5, 0.0, 0.0)
    gw.cell = cell((1.5, 0.2))
    gw.guard_extra = {"lidar_hit": True}
    blocked(svc, gw, clock)
    dyn = [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]
    assert dyn and all(math.dist(c[:2], (1.5, 0.2)) <= 0.36 for c in dyn)
    ev = [e for e in svc.events if e["kind"] == "replan"][-1]
    assert ev["guard"]["lidar_hit"] is True and ev["guard"]["nearest_cell"]["source"] == "costmap"


def test_body_frame_cell_is_rotated_into_odom():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    start(svc, (6.0, 0, 0))
    pl.lengths = [5.0]
    env["pose"] = (2.0, 0.0, math.pi / 2)                  # facing +y: body +x = odom +y
    gw.cell = cell((1.0, 0.0), frame="body")
    blocked(svc, gw, clock)
    dyn = [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]
    assert dyn and all(math.dist(c[:2], (2.0, 1.0)) <= 0.36 for c in dyn)


def test_turn_only_stop_in_turn_phase_is_not_blocked():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    start(svc)
    assert svc.s.leg_phase == "turn"
    gw.cell = cell((0.4, 0.3))
    blocked(svc, gw, clock, secs=10.0, reasons=("obstacle_stop", "turn_only"))
    assert svc.s.blocked_since is None and svc.s.replans == 0 and svc.s.retries == 0 and len(gw.routes) == 1
    assert svc.s.state == RUNNING


def test_turn_only_stop_counts_in_go_phase_or_when_turn_not_allowed():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    start(svc, (5.0, 0, 0))
    gw.phase = "go"
    gw.cell = cell((1.0, 0.0))
    pl.lengths = [4.0]
    env["pose"] = (0.5, 0.0, 0.0)
    blocked(svc, gw, clock, reasons=("obstacle_stop", "turn_only"))
    assert svc.s.replans == 1
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    start(svc, (5.0, 0, 0))
    gw.guard_extra = {"turn_allowed": False}
    gw.cell = cell((1.0, 0.0))
    pl.lengths = [4.0]
    env["pose"] = (0.5, 0.0, 0.0)
    blocked(svc, gw, clock, reasons=("obstacle_stop", "turn_only"))
    assert svc.s.replans == 1


def test_disarm_message_goes_into_the_end_reason():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    env["armed"] = False
    gw.message = "disarmed (tilt_limit: 21.3 deg > 20 deg)"
    svc.tick()
    assert svc.s.state == STOPPED and svc.s.reason == "disarmed (tilt_limit: 21.3 deg > 20 deg)"
    assert any(e["kind"] == "end" and "tilt_limit" in e["reason"] for e in svc.events)


def test_disarm_without_message_keeps_plain_reason():
    svc, gw, pl, env, clock, _ = make()
    start(svc)
    env["armed"] = False
    svc.tick()
    assert svc.s.reason == "disarmed"


def test_doorway_jamb_in_footprint_adds_no_cells_and_says_so():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    pl.narrow, pl.door = [{"centre": [1.2, 0.0], "width_m": 0.85}], (1.2, 0.0)
    start(svc, (3.0, 0, 0))
    pl.lengths = [2.0]
    env["pose"] = (0.5, 0.0, 0.0)
    gw.cell = cell((1.1, 0.3), source="camera_obstacle", z=(0.0, 0.9))
    blocked(svc, gw, clock)
    assert not [c for c in pl.calls[-1]["dyn"] if c[2] == "blocked"]
    ev = [e for e in svc.events if e["kind"] == "replan"][-1]
    assert ev["jamb"] is True and "jamb in footprint" in ev["detail"] and ev["added_cells"] == 0


def test_tall_or_drop_source_near_a_doorway_is_not_a_jamb():
    svc, gw, pl, env, clock, _ = make()
    patch_guard(gw)
    pl.narrow = [{"centre": [1.2, 0.0], "width_m": 0.85}]
    start(svc, (3.0, 0, 0))
    pl.lengths = [2.0]
    env["pose"] = (0.5, 0.0, 0.0)
    gw.cell = cell((1.1, 0.3), source="camera_drop", z=None)
    blocked(svc, gw, clock)
    ev = [e for e in svc.events if e["kind"] == "replan"][-1]
    assert ev["jamb"] is False


# ---------------------------------------------------------------- stop_settle (executor brakes, waits for the pose to settle, then SUCCEEDED)
def test_stop_settle_is_not_stuck_blocked_or_off_path():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (5.0, 0, 0))
    env["pose"] = (4.9, 0.6, 0.0)                          # far off the line while braking: no off-path replan either
    gw.phase = "stop_settle"
    gw.safety, gw.reasons = "stop", ["obstacle_stop"]
    for _ in range(300):                                   # 30 s of zero command
        clock.t += 0.1
        svc.tick()
        if svc.s.state != RUNNING:
            break
    assert svc.s.state == RUNNING and svc.s.replans == 0 and svc.s.retries == 0 and svc.s.blocked_since is None
    assert len(gw.routes) == 1 and not gw.stops


def test_arrival_is_judged_on_the_settled_pose():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))
    env["pose"] = (2.5, 0.0, 0.0)                          # at the last command the robot was 0.5 m short (would be a final-approach replan)
    gw.phase = "stop_settle"
    svc.tick()
    assert svc.s.state == RUNNING and svc.s.replans == 0
    env["pose"] = (2.9, 0.0, 0.0)                          # settled 0.1 m from the goal
    gw.state, gw.message = "succeeded", "settled 0.10 m from the goal"
    svc.tick()
    assert svc.s.state == SUCCEEDED and "0.10 m" in svc.s.reason            # (live arrival, 2026-11-28, ends it first: still judged on the pose)


def test_final_approach_replan_uses_the_settled_pose():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))
    env["pose"] = (2.35, 0.0, 0.0)                         # settled 0.65 m short: inside 0.45-0.80 (tol_sonic_m 0.45, 2026-11-28)
    pl.lengths = [0.65]
    gw.state = "succeeded"
    svc.tick()
    assert svc.s.state == RUNNING and any(e.get("trigger") == "arrival" and e.get("detail") == "0.65 m off" for e in svc.events)
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))
    env["pose"] = (2.1, 0.0, 0.0)
    gw.state = "succeeded"
    svc.tick()
    assert svc.s.state == FAILED and "arrived 0.90 m" in svc.s.reason


def test_next_leg_starts_from_the_settled_pose_from_rest():
    svc, gw, pl, env, clock, _ = make()
    pl.mid = [(2.0, 0.0)]
    start(svc, (2.0, 2.0, 0.0))                            # legs: (0,0) -> (2,0) -> (2,2)
    gw.phase = "stop_settle"
    clock.t += 25.0                                        # a long settle must not age the stuck clock into the next leg
    svc.tick()
    env["pose"] = (1.93, 0.04, 0.0)                        # settled a little short and sideways
    gw.state = "succeeded"
    svc.tick()
    assert svc.s.state == RUNNING and len(gw.routes) == 2
    assert svc.s.leg_start_odom == (1.93, 0.04) and svc.s.leg_phase == "turn"
    assert gw.routes[1].waypoints[0] == pytest.approx((2.0, 2.0)) if hasattr(gw.routes[1], "waypoints") else True
    clock.t += 5.0
    gw.phase = "turn"
    svc.tick()
    assert svc.s.replans == 0                              # no stale stuck timer from the settle


def test_live_arrival_on_the_last_leg_brakes_and_succeeds_inside_tolerance_minus_margin():
    svc, gw, pl, env, clock, _ = make()
    start(svc, (3.0, 0, 0))
    gw.state = "running"
    env["pose"] = (2.5, 0.0, 0.0)                          # 0.5 m short: outside 0.45 - 0.10, keep going
    svc.tick()
    assert svc.s.state == RUNNING
    env["pose"] = (2.7, 0.0, 0.0)                          # 0.3 m short: inside -> arrived (live), not FAILED later by the distance cap
    svc.tick()
    assert svc.s.state == SUCCEEDED and "live" in svc.s.reason
