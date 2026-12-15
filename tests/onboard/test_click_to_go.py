"""Click-to-go on the robot: A* on the voxel map, then the follower closed loop on a localisation pose."""
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.runtime_hook import NavSession
from humanoid_arc_bme.onboard.runtime.path_follow import NavSessionAdapter
from humanoid_arc_bme.onboard.runtime.planner2d import plan

V = 0.1


def room(walls=(), size=(-3.0, 6.0, -3.0, 3.0)):
    x0, x1, y0, y1 = size
    pts = [(x, y, -0.65) for x in np.arange(x0, x1, V) for y in np.arange(y0, y1, V)]
    for (ax, ay, bx, by) in walls:
        for t in np.linspace(0, 1, int(math.hypot(bx - ax, by - ay) / 0.05) + 1):
            pts += [(ax + (bx - ax) * t, ay + (by - ay) * t, z) for z in (-0.45, -0.15, 0.15)]
    return np.unique(np.floor(np.array(pts) / V + 1e-6).astype(np.int32), axis=0)


def clearance(p, walls):
    out = math.inf
    for ax, ay, bx, by in walls:
        d = np.array([bx - ax, by - ay])
        t = np.clip(((p[0] - ax) * d[0] + (p[1] - ay) * d[1]) / (d @ d), 0, 1)
        out = min(out, math.hypot(p[0] - ax - t * d[0], p[1] - ay - t * d[1]))
    return out


WALL = [(1.5, -3.0, 1.5, 1.0)]


def test_plan_goes_around_and_refuses_bad_goals():
    idx = room(WALL)
    path = plan(idx, V, (0.0, 0.0), (3.0, 0.0))
    assert path[0] == (0.0, 0.0) and path[-1] == (3.0, 0.0) and max(y for _x, y in path) > 1.3
    dense = [np.array(a) + (np.array(b) - a) * t for a, b in zip(path[:-1], path[1:]) for t in np.linspace(0, 1, 50)]
    assert min(clearance(p, WALL) for p in dense) > 0.3
    for goal, why in (((1.5, 0.0), "within"), ((0.1, 0.0), "closer"), ((40.0, 0.0), "farther"), ((5.0, 5.5), "never seen")):
        with pytest.raises(ValueError, match=why):
            plan(idx, V, (0.0, 0.0), goal)
    box = [(2.5, -0.6, 3.7, -0.6), (3.7, -0.6, 3.7, 0.6), (3.7, 0.6, 2.5, 0.6), (2.5, 0.6, 2.5, -0.6)]
    with pytest.raises(ValueError, match="no route"):
        plan(room(box), V, (0.0, 0.0), (3.1, 0.0))


class Robot:
    """Unicycle that delivers only part of the commanded yaw rate (as measured on the G1) with a localisation pose at 5 Hz."""

    def __init__(self, walls, yaw_gain=0.6, yaw=0.0):
        self.t, self.x, self.y, self.yaw, self.gain = 100.0, 0.0, 0.0, yaw, yaw_gain
        self.localised = True
        self.nav = NavSessionAdapter(NavSession(), clock=lambda: self.t)
        idx = room(walls)
        self.nav.planner = lambda a, b, extra=(), **kw: plan(idx, V, a, b, extra_xy=extra, **kw)
        self.fix()

    def fix(self):
        self.nav.external_pose(self.t, self.x, self.y, self.yaw)

    def run(self, seconds, dt=0.02):
        low, vmax = math.inf, 0.0
        for k in range(int(seconds / dt)):
            self.t += dt
            if self.localised and k % 10 == 0:
                self.fix()
            vx, vy, wz = self.nav.command(None)
            assert vy == 0.0
            vx = 0.0 if abs(vx) < 0.3 else vx                        # the robot does not step below 0.3 m/s
            self.x += vx * math.cos(self.yaw) * dt
            self.y += vx * math.sin(self.yaw) * dt
            self.yaw += self.gain * wz * dt
            low, vmax = min(low, clearance((self.x, self.y), WALL)), max(vmax, abs(vx))
        return low, vmax


@pytest.mark.parametrize("yaw0", [0.0, math.pi, -1.6])
def test_closed_loop_reaches_the_goal_around_the_wall(yaw0):
    r = Robot(WALL, yaw=yaw0)
    ask, sent = r.nav.command, []                                    # the G1 answers about 1.3 s late (robot logs, 2026-12-14)

    def late(state):
        sent.append((r.t, ask(state)))
        while len(sent) > 1 and r.t - sent[1][0] >= 1.3:
            sent.pop(0)
        return sent[0][1] if r.t - sent[0][0] >= 1.3 else (0.0, 0.0, 0.0)

    r.nav.command = late
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    low, vmax = r.run(90.0)
    assert math.hypot(r.x - 3.0, r.y) < 0.4, (r.x, r.y, r.nav.status()["state"], r.nav.status()["reason"])
    assert low > 0.25 and 0.3 <= vmax <= 0.5 + 1e-6
    assert r.nav.status()["state"] == "SUCCEEDED"


def test_lost_or_jumping_localisation_stops_and_does_not_resume():
    r = Robot(WALL)
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    r.run(5.0)
    r.localised = False
    r.run(1.0)
    at = (r.x, r.y)
    r.localised = True
    r.run(3.0)
    assert (r.x, r.y) == at and r.nav.status()["goal_stopped"] == "localisation lost"
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    r.run(2.0)
    r.x += 0.6
    r.run(0.4)
    assert r.nav.status()["goal_stopped"] == "localisation jumped" and r.nav.command(None) == (0.0, 0.0, 0.0)


def test_no_goal_without_pose_or_planner_and_waypoint_panel_still_works():
    r = Robot(WALL)
    r.t += 2.0
    with pytest.raises(ValueError, match="localisation"):
        r.nav.plan_goal([(3.0, 0.0)])
    nav = NavSessionAdapter(NavSession(), clock=lambda: 1.0)
    with pytest.raises(ValueError, match="planner"):
        nav.plan_goal([(3.0, 0.0)])
    assert nav.set_waypoints([(1.0, 0.0)])["segments"]


def test_stop_during_planning_and_old_goals_never_run():
    r = Robot(WALL)
    route = r.nav.plan_goal([(3.0, 0.0)])
    r.nav.stop()                                                     # STOP / cancel while planning
    with pytest.raises(ValueError, match="cancelled"):
        r.nav.start_goal(route)
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    for _ in range(650):                                             # loaded, never started
        r.t += 0.1
        r.fix()
    assert r.nav.command(None) == (0.0, 0.0, 0.0) and r.nav.status()["goal_stopped"] == "goal expired"


def test_blocked_replans_around_and_gives_up_after_the_limit():
    r = Robot([])
    stop = [None]
    r.nav.blocked_fn = lambda: stop[0]
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    r.run(0.5)
    straight = list(r.nav.goal_path)
    stop[0] = 0.7                                                    # the guard stops for something the map does not hold
    r.nav.maintain()
    r.t += 2.5
    r.fix()
    assert r.nav.maintain().startswith("replanned (blocked)")
    assert max(abs(y) for _x, y in r.nav.goal_path) > 0.3 and r.nav.goal_path != straight and r.nav.virtual
    for _ in range(60):
        r.t += 2.5
        r.fix()
        r.nav.command(None)
        r.nav.maintain()
    assert r.nav.command(None) == (0.0, 0.0, 0.0) and r.nav.status()["goal_stopped"]


def test_never_through_unseen_space_and_floor_on_a_layer_boundary():
    idx = room()
    gap = idx[~((idx[:, 0] >= 20) & (idx[:, 0] < 40))]               # a 2 m strip the map has never seen
    with pytest.raises(ValueError, match="no route"):
        plan(gap, V, (0.0, 0.0), (5.0, 0.0))
    rng = np.random.default_rng(0)
    for off in (0.0, 0.03, 0.05, 0.07):
        pts = np.c_[rng.uniform(-1, 4, 40000), rng.uniform(-2, 2, 40000), rng.normal(off, 0.015, 40000)]
        assert len(plan(np.unique(np.floor(pts / V).astype(np.int32), axis=0), V, (0.0, 0.0), (3.0, 0.0))) == 2, off


def test_a_replan_never_overwrites_a_newer_goal_or_waypoint_path():
    for newer in ("goal", "waypoints"):
        r = Robot([])
        r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
        r.run(0.5)

        def check(path, extra, r=r, newer=newer):                    # the operator acts while the replan is running
            r.nav.route_clear = None
            if newer == "goal":
                r.nav.start_goal(r.nav.plan_goal([(0.0, 2.0)]))
            else:
                r.nav.set_waypoints([(1.0, 0.0)])
            return False
        r.nav.route_clear = check
        r.t += 2.5
        r.fix()
        r.nav.maintain()
        assert (r.nav.goal_path[-1] == [0.0, 2.0]) if newer == "goal" else r.nav.goal_path is None


def test_no_way_round_means_stand_and_no_replan_without_hold():
    r = Robot([])
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    r.run(3.0)
    assert r.nav.command(None)[0] > 0.3

    def no_route(a, b, extra=(), **kw):
        raise ValueError("no route to the goal in the map")
    r.nav.planner, r.nav.route_clear = no_route, lambda path, extra: False
    r.t += 2.5
    r.fix()
    assert r.nav.maintain() is None                            # one look is not enough: the map flickers
    r.t += 1.1
    r.fix()
    assert r.nav.maintain() == "no route" and r.nav.command(None) == (0.0, 0.0, 0.0)
    held = [False]
    r.nav.held_fn = lambda: held[0]
    n = r.nav.replans
    for _ in range(20):
        r.t += 2.5
        r.fix()
        r.nav.maintain()
        r.nav.command(None)
    assert r.nav.replans == n and r.nav.command(None) == (0.0, 0.0, 0.0)
    r.t += 61.0
    r.fix()
    r.nav.command(None)
    assert r.nav.status()["goal_stopped"] == "goal expired"


def test_partial_route_stays_in_mapped_space_and_is_not_arrival():
    from humanoid_arc_bme.onboard.runtime.planner2d import plan

    idx = np.array([(i, j, 0) for i in range(-10, 40) for j in range(-15, 15)], dtype=np.int32)   # floor mapped to x = 4 m
    route = plan(idx, 0.1, (0.0, 0.0), (8.0, 0.0), partial=True)
    assert route.partial and 3.0 < route[-1][0] <= 4.2 and abs(route[-1][1]) < 0.5
    with pytest.raises(ValueError):
        plan(idx, 0.1, (0.0, 0.0), (8.0, 0.0))


def test_a_gap_too_narrow_for_the_wide_clearance_is_still_used():
    from humanoid_arc_bme.onboard.runtime.planner2d import plan

    floor = [(i, j, 0) for i in range(-10, 40) for j in range(-15, 15)]
    wall = [(15, j, k) for j in range(-15, 15) if not -4 <= j <= 3 for k in range(3, 10)]          # a 0.8 m door
    route = plan(np.array(floor + wall, dtype=np.int32), 0.1, (0.0, 0.0), (3.0, 0.0))
    assert not route.partial and route[-1] == (3.0, 0.0)


def test_part_route_ends_on_seen_floor_and_never_serves_a_seen_goal():
    from humanoid_arc_bme.onboard.runtime.planner2d import plan

    floor = [(i, j, 0) for i in range(-10, 20) for j in range(-15, 15)]                      # seen to x = 2 m
    far = [(i, j, 0) for i in range(60, 80) for j in range(-15, 15)]                         # and again from 6 m: a gap between
    seen_goal = plan(np.array(floor + far, dtype=np.int32), 0.1, (0.0, 0.0), (7.0, 0.0), partial=True)
    assert seen_goal.partial and seen_goal[-1][0] <= 2.2                                     # seen goal, unseen between: to the edge
    at = (0.0, 0.0)
    for _ in range(6):                                                                        # re-planning from the end never creeps on
        try:
            at = plan(np.array(floor, dtype=np.int32), 0.1, at, (8.0, 0.0), partial=True)[-1]
        except ValueError:
            break
    assert at[0] <= 2.2


def test_speed_is_carried_through_a_replan_only_while_walking_that_way():
    for goal, walks in (((3.5, 0.0), True), ((0.0, 2.4), False)):
        r = Robot([])
        r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
        r.run(3.0)
        assert r.nav.command(None)[0] > 0.3
        r.nav.goals = [goal]
        r.nav._load_route(r.nav.plan_goal([goal]))
        r.t += 0.02
        r.fix()
        assert (r.nav.command(None)[0] > 0.3) is walks


def test_goal_speed_default_lowered_by_env_and_clipped_by_the_limits():
    from humanoid_arc_bme.onboard.runtime import path_follow as PF

    try:
        assert PF.set_goal_speed(env="") == 0.5 and PF.GOAL_LIMITS["wz_max"] == 0.5
        assert PF.set_goal_speed(env="0.35") == 0.35 and PF.GOAL_LIMITS["wz_max"] == 0.45
        assert PF.set_goal_speed(env="0,5") == 0.35
        assert PF.set_goal_speed(vx_limit=0.4, wz_limit=0.3, env="") == 0.4 and PF.GOAL_LIMITS["wz_max"] == 0.3
        assert PF.set_goal_speed(env="9") == 0.5 and PF.set_goal_speed(env="0.1") == 0.32
    finally:
        PF.set_goal_speed()


def test_unseen_goal_heads_for_the_edge_that_leads_on_not_for_a_wall():
    # seen: x < 2 m; a wall across x = 1.8 up to y = 1; nothing known behind it. The way on is round the wall's end.
    walls = [(1.8, -6.0, 1.8, 1.0)]
    idx = room(walls, size=(-1.0, 1.8, -3.0, 3.0))
    route = plan(idx, V, (0.0, -1.0), (5.0, -1.0), partial=True)
    assert route.partial and route[-1][1] > 1.0, route
    with pytest.raises(ValueError):                       # sealed off by walls the map has seen: refused
        box_ = [(2.5, -0.6, 3.7, -0.6), (3.7, -0.6, 3.7, 0.6), (3.7, 0.6, 2.5, 0.6), (2.5, 0.6, 2.5, -0.6)]
        plan(room(box_), V, (0.0, 0.0), (3.1, 0.0), partial=True)


def test_standing_near_something_does_not_condemn_the_route_away():
    from humanoid_arc_bme.onboard.runtime.planner2d import route_clear

    idx = room([(-0.2, -1.0, -0.2, 1.0)])                 # 0.2 m behind the robot
    assert route_clear(idx, V, [(0.0, 0.0), (2.0, 0.0)])
    assert not route_clear(idx, V, [(1.0, 0.0), (-1.0, 0.0)])


def _floor(x0, x1, y0=-3.0, y1=3.0, z=0):
    return [(i, j, z) for i in range(int(x0 * 10), int(x1 * 10)) for j in range(int(y0 * 10), int(y1 * 10))]


@pytest.mark.parametrize("gap", ["nothing", "pit with a visible bottom", "something overhead"])
def test_no_route_over_missing_floor_and_part_routes_stay_back_from_it(gap):
    cells = _floor(-1, 5) + _floor(6, 9)
    if gap == "pit with a visible bottom":
        cells += _floor(5, 6, z=-10)
    if gap == "something overhead":
        cells += _floor(5, 6, z=22)
    idx = np.array(cells, dtype=np.int32)
    for start, origin in (((0.0, 0.0), None), ((4.6, 0.0), (0.0, 0.0))):
        try:
            route = plan(idx, V, start, (8.0, 0.0), partial=True, origin=origin)
        except ValueError:
            continue
        assert route.partial and max(x for x, _y in route[1:]) <= 4.75, route


@pytest.mark.parametrize("width,back", [(0.6, 0.2), (0.6, 0.5), (0.8, 0.2)])
def test_a_goal_sent_again_next_to_a_gap_does_not_cross_it(width, back):
    idx = np.array(_floor(-1, 2) + _floor(2 + width, 6), dtype=np.int32)          # floor under the robot is known, a gap ahead
    try:
        route = plan(idx, V, (2.0 - back, 0.0), (5.0, 0.0), partial=True)
    except ValueError:
        return
    assert max(x for x, _y in route) <= 2.05, route


def test_the_blind_disc_at_the_feet_is_still_passable():
    cells = [c for c in _floor(-2, 6) if math.hypot(c[0] * V, c[1] * V) > 1.0]    # nothing seen within 1 m of the robot
    route = plan(np.array(cells, dtype=np.int32), V, (0.0, 0.0), (4.0, 0.0), partial=True)
    assert not route.partial and route[-1] == (4.0, 0.0)


@pytest.mark.parametrize("back", [0.02, 0.05, 0.09])
def test_standing_at_the_lip_does_not_cross(back):
    idx = np.array(_floor(-1, 2) + _floor(2.8, 6), dtype=np.int32)
    try:
        route = plan(idx, V, (2.0 - back, 0.0), (5.0, 0.0), partial=True)
    except ValueError:
        return
    assert max(x for x, _y in route) <= 2.05, route


def test_a_pit_touching_the_blind_disc_is_not_crossed():
    cells = [c for c in _floor(-2, 6) if math.hypot(c[0] * V, c[1] * V) > 1.0 and not 0.6 <= c[0] * V < 1.1]
    cells += _floor(0.6, 1.1, z=-8)
    try:
        route = plan(np.array(cells, dtype=np.int32), V, (0.0, 0.0), (4.0, 0.0), partial=True)
    except ValueError:
        return
    dense = [np.array(a) + (np.array(b) - a) * t for a, b in zip(route[:-1], route[1:]) for t in np.linspace(0, 1, 100)]
    assert not any(0.65 < p[0] < 1.05 and abs(p[1]) < 2.8 for p in dense), route


def test_steer_delay_setting():
    from humanoid_arc_bme.onboard.runtime import path_follow as PF
    try:
        assert PF.set_steer_delay("") == 1.3 and PF.set_steer_delay("0") == 0.0
        assert PF.set_steer_delay("0.2") == 0.2 and PF.set_steer_delay("3") == 1.5
        assert PF.set_steer_delay("0,4") == 0.0 and PF.set_steer_delay("nan") == 0.0 and PF.set_steer_delay("-1") == 0.0
    finally:
        PF.set_steer_delay("")


def test_held_message_clearance_falls_back_through_the_usual_width(monkeypatch):
    from humanoid_arc_bme.onboard.runtime import planner2d as P
    tried = []

    class Leg(list):
        partial = False

    def fake(idx, voxel, start, goal, inflate_m=0.30, **kw):
        tried.append(inflate_m)
        if inflate_m > 0.5:
            raise ValueError("does not fit")
        return Leg([start, goal])
    monkeypatch.setattr(P, "_plan", fake)
    monkeypatch.setenv("G1_MESSAGE_HOLD", "1")
    P.plan(None, 0.1, (0, 0), (1, 0))
    assert tried == [0.55, 0.45]
    tried.clear()
    monkeypatch.delenv("G1_MESSAGE_HOLD")
    P.plan(None, 0.1, (0, 0), (1, 0))
    assert tried == [0.35]


def test_a_route_blocked_for_one_look_is_not_replanned():
    r = Robot([])
    r.nav.start_goal(r.nav.plan_goal([(3.0, 0.0)]))
    r.run(3.0)
    seen = iter([False, True, False, True])                    # route_clear: blocked, clear, blocked, clear
    r.nav.route_clear = lambda path, extra: next(seen)
    for _ in range(4):
        r.t += 0.6
        r.fix()
        assert r.nav.maintain() is None


def test_a_part_route_that_leads_away_is_recognised():
    from humanoid_arc_bme.onboard.runtime.path_follow import Route, leads_away

    goal, here = (1.5, -1.4), (0.33, -0.39)
    away, toward = Route([here, (-0.75, -0.35)]), Route([here, (1.0, -1.0)])
    away.partial = toward.partial = True
    full = Route([here, (-0.75, -0.35)])
    full.partial = False
    assert leads_away(away, here, goal) and not leads_away(toward, here, goal) and not leads_away(full, here, goal)


def test_walked_floor_counts_as_known_and_the_plan_goes_straight():
    # floor all round, but a 0.6 x 0.8 m unseen patch (the lidar's blind area) that the robot has walked over
    V = 0.1
    cells = [(i, j, 0) for i in range(-30, 40) for j in range(-30, 30) if not (0 <= i < 6 and 0 <= j < 8)]
    idx = np.array(cells, dtype=np.int32)
    walked = [(0.3, 0.0), (0.3, 0.2), (0.3, 0.4), (0.3, 0.6)]
    with_walk = plan(idx, V, (0.3, 1.2), (0.3, -1.2), partial=True, walked=walked)
    assert not with_walk.partial and max(abs(x - 0.3) for x, _y in with_walk) < 0.3, with_walk
    without = plan(idx, V, (0.3, 1.2), (0.3, -1.2), partial=True)
    assert max(abs(x - 0.3) for x, _y in without) > 0.3, without        # the patch is a detour without it
