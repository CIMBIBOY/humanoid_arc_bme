"""Round 3: the goal service's seamless replan (swap into the running walk), its fallbacks and give-up rules, the no-room-to-turn walk-off, and a closed
loop on the SONIC-like plant: a swap mid-walk gives no zero command and the robot ends on the new route. Fake gateway / planner / clock for the unit part."""
import math
from types import SimpleNamespace as NS

import pytest

from humanoid_arc_bme.navmap.service import FAILED, RUNNING, SUCCEEDED, GoalConfig, GoalService
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig

from tests.navmap.test_goal_service import Clock, FakeGateway, FakePlanner, blocked, start
from tests.navmap.test_smooth_path_plant import DT, SonicPlant, seg_dist


class SwapGateway(FakeGateway):
    def __init__(self):
        super().__init__()
        self.swaps, self.can, self.accept, self.reason = [], "", True, "heading error 1.00 rad to the new carrot"

    def can_swap_route(self):
        return self.can

    def update_route(self, cmd, why="", anchor=None):
        if not self.accept:
            return False, self.reason
        self.swaps.append((cmd, why, anchor))
        return True, ""


def mk(gw_cls=SwapGateway, yaw=0.0, **cfg):
    clock, gw, pl = Clock(), gw_cls(), FakePlanner()
    env = {"pose": (0.0, 0.0, yaw), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    cfg.setdefault("smooth_path", True)
    svc = GoalService(gw, pl, lambda: dict(env), lambda: (0.0, 0.0, 0.0), GoalConfig(**cfg), clock)
    pl.mid = [(2.0, 0.0), (2.0, 2.0)]
    return svc, gw, pl, env, clock


def walking(svc, gw, env, pose=(1.0, 0.0, 0.0)):
    gw.phase = "path"
    env["pose"] = pose
    svc.tick()


def events(svc, kind):
    return [e for e in svc.events if e.get("kind") == kind or e.get("ev") == kind or kind in str(e)[:60]]


def test_defaults_off_the_old_stop_and_submit_even_with_a_swapping_gateway():
    svc, gw, pl, env, clock = mk()
    assert GoalConfig().seamless_replan is False
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert svc.s.replans == 1 and gw.stops and len(gw.routes) == 2 and not gw.swaps


def test_blocked_replan_swaps_without_stop_or_new_submit():
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert svc.s.state == RUNNING and svc.s.replans == 1
    assert not gw.stops and len(gw.routes) == 1                                  # no stop, no second submit: the walk was never interrupted
    (cmd, why, anchor), = gw.swaps
    assert cmd.continuous and cmd.relax and cmd.waypoints[0] == (1.0, 1.0) and why == "blocked" and anchor == (1.0, 0.0)
    assert svc.s.leg_phase == "path" and svc.s.route_odom[0] == (1.0, 0.0)
    ev = [e for e in svc.events if e["kind"] == "replan_swap"]
    assert len(ev) == 1 and ev[0]["reason"] == "blocked"


def test_off_path_and_stuck_replans_swap_too():
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env, (1.0, 0.5, 0.0))                                       # 0.5 m off the first segment
    assert svc.s.replans == 1 and [w[1] for w in gw.swaps] == ["off-path"] and not gw.stops
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.lengths = [1.0]
    clock.t += 16.0                                                               # no progress for stuck_window_s
    svc.tick()
    assert [w[1] for w in gw.swaps] == ["stuck"] and not gw.stops and svc.s.replans == 1


def test_stage_cut_early_replan_swaps():
    svc, gw, pl, env, clock = mk(seamless_replan=True, avoid_replan_s=1.0)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    st0 = gw.status
    gw.status = lambda: {**st0(), "stage_cut": {"reason": "stopdist", "cut_s": 1.2, "cell": [1.4, 0.0]}}
    svc.tick()
    clock.t += 1.1
    svc.tick()
    assert svc.s.replans == 1 and [w[1] for w in gw.swaps] == ["blocked"] and not gw.stops


def test_executor_declines_then_the_old_stop_and_submit_follows():
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    gw.accept = False
    blocked(svc, gw, clock)
    assert svc.s.state == RUNNING and svc.s.replans == 1 and gw.stops and len(gw.routes) == 2 and not gw.swaps
    assert [e for e in svc.events if e["kind"] == "replan_swap_declined"][0]["why"].startswith("heading error")
    assert gw.routes[-1].continuous and svc.s.leg_phase == "turn"                 # the ordinary new route (starts with the executor's own logic)


def test_standstill_phase_or_executor_veto_never_swaps():
    for veto in ("turning in place", "settle gate", "not walking"):
        svc, gw, pl, env, clock = mk(seamless_replan=True)
        start(svc, goal=(2.0, 3.0, 0.0))
        walking(svc, gw, env)
        gw.can = veto
        pl.mid = [(1.0, 1.0)]
        blocked(svc, gw, clock)
        assert gw.stops and not gw.swaps and len(gw.routes) == 2, veto
    svc, gw, pl, env, clock = mk(seamless_replan=True)                           # the turn phase: standing, gated: old behaviour
    start(svc, goal=(2.0, 3.0, 0.0))
    env["pose"] = (1.0, 0.0, 0.0)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert gw.stops and not gw.swaps
    svc, gw, pl, env, clock = mk(gw_cls=FakeGateway, seamless_replan=True)       # a gateway without update_route (the old fakes, the HTTP clients)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert gw.stops and svc.s.replans == 1 and len(gw.routes) == 2


def test_floor_missing_and_the_leg_mode_never_swap():
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    blocked(svc, gw, clock, reasons=("ground_not_ok",))
    assert gw.stops and not gw.swaps and svc.s.replans == 1
    svc, gw, pl, env, clock = mk(seamless_replan=True, smooth_path=False)
    start(svc, goal=(2.0, 3.0, 0.0))
    gw.phase = "go"
    env["pose"] = (1.0, 0.5, 0.0)
    svc.tick()
    assert not gw.swaps


def test_give_up_rules_still_halt_the_robot_before_they_end_the_session():
    # replan cap
    svc, gw, pl, env, clock = mk(seamless_replan=True, max_replans=0)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "replan cap" in svc.s.reason and gw.stops and not gw.swaps
    # persistent obstacle
    svc, gw, pl, env, clock = mk(seamless_replan=True, persist_stops=1)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "persistent" in svc.s.reason and gw.stops and not gw.swaps
    # no progress (the new plan is far longer than what is left)
    svc, gw, pl, env, clock = mk(seamless_replan=True, max_retries=0)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.lengths = [50.0]
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and "no progress" in svc.s.reason and gw.stops and not gw.swaps
    # retry wait: the robot stands while it waits
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env, (0.0, 0.0, 0.0))                                       # has not moved since the plan: a retry, not a give-up
    pl.lengths = [50.0]
    blocked(svc, gw, clock)
    assert svc.s.state == RUNNING and svc.s.retry_until is not None and gw.stops and not gw.swaps
    # no path
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    walking(svc, gw, env)
    pl.fail = "no way"
    blocked(svc, gw, clock)
    assert svc.s.state == FAILED and gw.stops and not gw.swaps
    # the session distance cap and deadline are the service's own and unchanged by a swap
    svc, gw, pl, env, clock = mk(seamless_replan=True)
    start(svc, goal=(2.0, 3.0, 0.0))
    d0, cap0 = svc.s.deadline, svc.s.distance_cap_m
    walking(svc, gw, env)
    pl.mid = [(1.0, 1.0)]
    blocked(svc, gw, clock)
    assert gw.swaps and svc.s.deadline == d0 and svc.s.distance_cap_m == cap0


# ------------------------------------------------------------------------------------------------ no room to turn (C ii)
def test_no_room_to_turn_refuses_by_default_and_walks_off_when_enabled():
    svc, gw, pl, env, clock = mk(yaw=1.0)
    pl.turn_ok = False
    pl.mid = []
    r = svc.set_goal(3.0, 0.0, 0.0)
    assert not svc.confirm(r["id"], True)["started"] and "no room to turn here" in svc.s.reason and not gw.routes      # shipped behaviour
    svc, gw, pl, env, clock = mk(yaw=1.0, no_room_walk_off_rad=1.2)
    pl.turn_ok = False
    pl.mid = []
    start(svc, goal=(3.0, 0.0, 0.0))
    assert gw.routes[0].continuous and gw.routes[0].no_turn and svc.s.state == RUNNING
    assert any(e["kind"] == "turn_walk_off" for e in svc.events)
    svc, gw, pl, env, clock = mk(yaw=1.5, no_room_walk_off_rad=1.2)                       # beyond the walk-off limit: still refused
    pl.turn_ok = False
    pl.mid = []
    r = svc.set_goal(3.0, 0.0, 0.0)
    assert not svc.confirm(r["id"], True)["started"] and "no room to turn here" in svc.s.reason
    svc, gw, pl, env, clock = mk(yaw=1.0, no_room_walk_off_rad=1.2)                       # room to turn: the turn is allowed (no_turn stays False)
    pl.mid = []
    start(svc, goal=(3.0, 0.0, 0.0))
    assert not gw.routes[0].no_turn


def test_start_turn_rad_stops_the_service_refusing_what_the_executor_would_simply_walk():
    svc, gw, pl, env, clock = mk(yaw=0.45)                                                # 0.45 rad: above turn_first_rad 0.35, below the executor's 0.5
    pl.turn_ok = False
    pl.mid = []
    r = svc.set_goal(3.0, 0.0, 0.0)
    assert not svc.confirm(r["id"], True)["started"]
    svc, gw, pl, env, clock = mk(yaw=0.45, start_turn_rad=1.2)
    pl.turn_ok = False
    pl.mid = []
    start(svc, goal=(3.0, 0.0, 0.0))
    assert gw.routes and not gw.routes[0].no_turn


# ------------------------------------------------------------------------------------------------ closed loop
class SwapPlant(SonicPlant):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cmds, self.stops, self.updates = [], [], []
        orig = self.ex.tick

        def tick(o, dt):
            out = orig(o, dt)
            self.cmds.append((o.stamp, out.base, out.brake))
            return out
        self.ex.tick = tick

    def stop(self, why):
        self.stops.append((self.t, why))
        super().stop(why)

    def update_route(self, cmd, why="", anchor=None):
        r = self.ex.update_route(cmd, self.obs(), why, anchor)
        self.updates.append((self.t, why, r))
        return r

    def can_swap_route(self):
        return self.ex.can_swap_route()


def run_loop(seamless, t_swap=7.0, limit_s=120.0, ex_cfg=None):
    old = [(0.0, 0.0), (10.0, 0.0)]
    new = [(0.0, 0.0), (5.0, 0.9), (10.0, 0.0)]               # a detour route that leaves the old line (the swap happens at x ~ 2)
    pl = SwapPlant((0.0, 0.0), 0.0, ex_cfg or ExecutorConfig(min_walk_mps=0.3, path_gate_skip_s=1.0))
    cur = [old]
    clock = [0.0]
    env = lambda: {"pose": (pl.x, pl.y, pl.yaw), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    planner = NS(map_status=lambda: {"loaded": True},
                 plan=lambda s, g, dynamic_cells=(), profile=None: NS(ok=True, reason="", path=[tuple(s), *cur[0][1:]] if cur[0] is old else
                                                                      [tuple(s), *new[1:]], length_m=10.0 if cur[0] is old else 10.3, unseen_frac=0.0),
                 turn_clear=lambda x, y, r: (True, ""))
    svc = GoalService(pl, planner, env, lambda: (0.0, 0.0, 0.0), GoalConfig(smooth_path=True, seamless_replan=seamless, detour_max_m=3.0), lambda: clock[0])
    r = svc.set_goal(10.0, 0.0, 0.0)
    assert r["accepted"], r
    assert svc.confirm(r["id"], True)["started"]
    swapped = False
    for i in range(int(limit_s / DT)):
        pl.advance()
        if i % 2 == 0:
            clock[0] = pl.t
            if not swapped and pl.t >= t_swap:
                cur[0] = new
                swapped = True
                svc._replan(env(), clock[0], "off-path", detail="test: the route changes")
            else:
                svc.tick()
        if svc.s.state != "RUNNING":
            break
    return pl, svc


def test_closed_loop_swap_mid_walk_no_zero_command_and_ends_on_the_new_route():
    pl, svc = run_loop(True)
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert [u[1] for u in pl.updates] == ["off-path"] and pl.updates[0][2] == (True, "") and not pl.stops[:-1]
    assert pl.ex.swaps == 1
    # no zero command from the first step until the arrival brake
    cmds = pl.cmds
    first = next(i for i, c in enumerate(cmds) if math.hypot(*c[1][:2]) > 0.0)
    end = next(i for i, r in enumerate(pl.trace) if math.dist((r[1], r[2]), (10.0, 0.0)) <= 0.7)      # until the arrival zone
    assert end > first + 200
    assert all(math.hypot(*c[1][:2]) >= 0.3 - 1e-6 for c in cmds[first:end]), "a zero or sub-floor command in the middle of the walk"
    # the robot follows the NEW route to its end
    assert math.dist((pl.x, pl.y), (10.0, 0.0)) <= 0.45
    late = [(x, y) for t, x, y, v in pl.trace if x > 6.0]
    assert late and max(seg_dist(p, (5.0, 0.9), (10.0, 0.0)) for p in late) <= 0.4
    assert min(math.dist((x, y), (5.0, 0.9)) for _, x, y, _ in pl.trace) <= 0.4
    assert any(y > 0.5 for _, _, y, _ in pl.trace)                                      # it really left the old line
    # no mid stop in the speed trace after the walk started
    started = next(i for i, r in enumerate(pl.trace) if r[3] > 0.25)
    assert min(r[3] for r in pl.trace[started + 20:end]) >= 0.25


def test_closed_loop_without_the_swap_does_stop_and_submit():
    pl, svc = run_loop(False)
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert pl.ex.swaps == 0 and len(pl.stops) >= 1 and pl.stops[0][1].startswith("navmap: replan")


def run_start(yaw, turn_ok, ex_cfg, svc_cfg, goal=(8.0, 0.0), limit_s=120.0):
    pl = SwapPlant((0.0, 0.0), yaw, ex_cfg)
    clock = [0.0]
    env = lambda: {"pose": (pl.x, pl.y, pl.yaw), "pose_healthy": True, "held": True, "mode": "ros", "armed": True, "fault": "", "min_walk_mps": 0.3}
    planner = NS(map_status=lambda: {"loaded": True},
                 plan=lambda s, g, dynamic_cells=(), profile=None: NS(ok=True, reason="", path=[tuple(s), goal], length_m=math.dist(s, goal), unseen_frac=0.0),
                 turn_clear=lambda x, y, r: (turn_ok, "" if turn_ok else "wall within 0.3 m"))
    svc = GoalService(pl, planner, env, lambda: (0.0, 0.0, 0.0), GoalConfig(smooth_path=True, **svc_cfg), lambda: clock[0])
    r = svc.set_goal(goal[0], goal[1], 0.0)
    assert r["accepted"], r
    started = svc.confirm(r["id"], True)
    for i in range(int(limit_s / DT)):
        if not started["started"]:
            break
        pl.advance()
        if i % 2 == 0:
            clock[0] = pl.t
            svc.tick()
        if svc.s.state != "RUNNING":
            break
    return pl, svc, started


def test_closed_loop_goal_area_no_room_to_turn_walks_the_error_off_without_an_in_place_turn():
    base = dict(min_walk_mps=0.3, path_gate_skip_s=1.0)
    # shipped config: the service refuses (no room) -> the task fails at the start, as before
    pl, svc, st = run_start(1.1, False, ExecutorConfig(**base), {})
    assert not st["started"] and "no room to turn here" in svc.s.reason
    # round 3: no_turn route; the executor walks the error off: translation all the way, wz but never a pure in-place turn
    pl, svc, st = run_start(1.1, False, ExecutorConfig(**base, path_start_turn_rad_wide=1.2), dict(no_room_walk_off_rad=1.2, start_turn_rad=1.2))
    assert st["started"] and svc.s.state == SUCCEEDED, svc.s.reason
    first = next(i for i, c in enumerate(pl.cmds) if math.hypot(*c[1][:2]) > 0.0)
    assert all(c[1][0] > 0.0 for c in pl.cmds[first:first + 160])                  # the first 8 s of the walk: never vx 0 (= in-place turn)
    assert math.dist((pl.x, pl.y), (8.0, 0.0)) <= 0.45


def test_closed_loop_wide_settings_follow_the_sim_route_like_the_old_ones():
    from tests.navmap.test_smooth_path_plant import SIM, metrics, run
    cfg = ExecutorConfig(min_walk_mps=0.3, path_diag_wide_rad=0.79, path_start_turn_rad_wide=1.2, path_k_yaw=0.5)
    pl, svc = run(True, SIM, SIM[0], math.pi / 2, cfg=cfg)
    m = metrics(pl, SIM)
    assert svc.s.state == SUCCEEDED, svc.s.reason
    assert m["mid_stops"] == 0 and m["final"] <= 0.45 and m["max_ct"] <= 0.35 and 0.0 < pl.maxvy <= 0.3 + 1e-9 and pl.minvx > 0.0


def test_plan_heading_stub_plans_from_a_point_ahead_along_the_heading_and_falls_back():
    """2026-11-29: a replan took only a position (first leg 0.2-1.5 rad off the heading). With plan_heading_stub_m the plan starts with a stub along the heading."""
    import math
    from types import SimpleNamespace as NS
    from humanoid_arc_bme.navmap.service import GoalConfig, GoalService
    calls = []

    def fake_plan(start, goal, dyn, e):
        calls.append(tuple(start))
        return NS(ok=bool(start[1] > -0.1), path=[tuple(start), tuple(goal[:2])], length_m=math.dist(start, goal[:2]))
    svc = GoalService.__new__(GoalService)
    svc._plan = fake_plan
    svc._ev = lambda *a, **k: None
    svc.cfg = GoalConfig(plan_heading_stub_m=0.5)
    out = svc._plan_heading((0.0, 0.0), math.pi / 2, (4.0, 0.0, 0.0), [], {})      # facing +y, goal +x: stub (0, 0.5)
    assert all(abs(a - b) < 1e-9 for a, b in zip(calls[0], (0.0, 0.5))) and out.path[0] == (0.0, 0.0) and abs(out.path[1][1] - 0.5) < 1e-9 and out.path[-1] == (4.0, 0.0)
    assert abs(out.length_m - (math.dist((0, 0.5), (4, 0)) + 0.5)) < 1e-9
    calls.clear()
    out = svc._plan_heading((0.0, 0.0), 0.1, (4.0, 0.0, 0.0), [], {})              # roughly ahead: plain plan
    assert calls == [(0.0, 0.0)]
    calls.clear()
    out = svc._plan_heading((0.0, 0.0), -math.pi / 2, (4.0, 0.0, 0.0), [], {})     # the stub point is not plannable: plain plan from the start
    assert len(calls) == 2 and abs(calls[0][1] + 0.5) < 1e-9 and calls[1] == (0.0, 0.0) and out.path[0] == (0.0, 0.0)
    svc.cfg = GoalConfig(plan_heading_stub_m=0.0)
    calls.clear()
    svc._plan_heading((0.0, 0.0), math.pi / 2, (4.0, 0.0, 0.0), [], {})
    assert calls == [(0.0, 0.0)]                                                    # off = the old behaviour


def test_live_cells_near_mapped_obstacles_are_not_painted_again():
    """p50: live lidar cells of walls the map already has thickened them and closed every route; replan_live_map_margin_m drops live cells near a mapped obstacle."""
    from types import SimpleNamespace as NS
    from humanoid_arc_bme.navmap.service import GoalConfig, GoalService
    svc = GoalService.__new__(GoalService)
    svc.cfg = GoalConfig(replan_live_cells=True, replan_live_map_margin_m=0.25)
    svc.dynamic_cells = lambda: [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    svc.planner = NS(turn_clear=lambda x, y, r: (x != 2.0, ""))          # (2, 0) is next to a mapped wall
    out = svc._live_cells((0.0, 0.0))
    assert [(a, b) for a, b, _ in out] == [(1.0, 0.0), (3.0, 0.0)]
    svc.cfg = GoalConfig(replan_live_cells=True, replan_live_map_margin_m=0.0)
    assert len(svc._live_cells((0.0, 0.0))) == 3                           # 0 = paint all (the old behaviour)
