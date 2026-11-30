import math
import time
import numpy as np
import pytest
from humanoid_arc_bme.navmap import (Scene, Planner, NavMapConfig, FLOOR, CARVED, OBSTACLE, STAIR, STEP, DROP, RAISED, UNKNOWN)


def two_rooms(door_w=0.86, door_c=2.0, x_wall=5.0, size=(10.0, 4.0)):
    s = Scene((0, 0, size[0], size[1]))
    s.wall(0, 0, size[0], 0.1).wall(0, size[1] - 0.1, size[0], size[1]).wall(0, 0, 0.1, size[1]).wall(size[0] - 0.1, 0, size[0], size[1])
    s.wall_with_door(x_wall, 0, size[1], door_c - door_w / 2, door_c + door_w / 2, 0.1)
    return s


def seg_clear_to_walls(p, grid, wall_rects):
    """min distance from the points of the segment p[i]->p[i+1] to the wall rectangles"""
    m = 1e9
    for a, b in zip(p[:-1], p[1:]):
        for t in np.linspace(0, 1, 40):
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            for (x0, y0, x1, y1) in wall_rects:
                dx = max(x0 - x, 0, x - x1); dy = max(y0 - y, 0, y - y1)
                m = min(m, math.hypot(dx, dy))
    return m


def test_door_086_passes_centred():
    g = two_rooms(0.86).rasterise()
    pl = Planner(g)
    r = pl.plan((1.0, 1.0), (8.0, 3.0, 0.0))
    assert r.ok, r.reason
    pts = [(1.0, 1.0)] + r.waypoints
    # the path crosses x = 5 within +-0.05 of the door centre y = 2.0
    ys = []
    for a, b in zip(pts[:-1], pts[1:]):
        if (a[0] - 5.0) * (b[0] - 5.0) <= 0 and a[0] != b[0]:
            t = (5.0 - a[0]) / (b[0] - a[0]); ys.append(a[1] + t * (b[1] - a[1]))
    assert ys and abs(ys[0] - 2.0) <= 0.05, ys
    walls = [(0, 0, 10, 0.1), (0, 3.9, 10, 4), (0, 0, 0.1, 4), (9.9, 0, 10, 4), (4.95, 0, 5.05, 1.57), (4.95, 2.43, 5.05, 4)]
    assert seg_clear_to_walls(pts, g, walls) >= 0.30 - 1e-6
    assert any(l.kind == "passage" and l.length_m >= 1.2 - 1e-6 for l in r.legs)
    assert r.narrow and 0.8 <= r.narrow[0]["width_m"] <= 0.95, r.narrow


def test_door_070_refused_with_reason():
    pl = Planner(two_rooms(0.70).rasterise())
    r = pl.plan((1.0, 1.0), (8.0, 3.0, 0.0))
    assert not r.ok and r.code == "narrow_passage"
    assert "narrow" in r.reason and "0.74" in r.reason


@pytest.mark.parametrize("phase", [0.0, 0.01, 0.02, 0.03, 0.04])
def test_door_width_sweep_all_phases(phase):
    # 0.86 passes and 0.70 is refused whatever the grid phase of the jambs
    for w, want in ((0.90, True), (0.86, True), (0.70, False), (0.66, False)):
        r = Planner(two_rooms(w, door_c=2.0 + phase).rasterise()).plan((1.0, 1.0), (8.0, 3.0, 0.0))
        assert r.ok == want, (w, phase, r.reason)


def test_corridor_1p2_and_door_10_random_pairs():
    rng = np.random.default_rng(3)
    pl = Planner(two_rooms(0.86).rasterise())
    n = 0
    for _ in range(20):
        a = (rng.uniform(0.8, 4.0), rng.uniform(0.8, 3.2)); b = (rng.uniform(6.0, 9.0), rng.uniform(0.8, 3.2))
        if rng.random() < 0.5:
            a, b = b, a
        r = pl.plan(a, (b[0], b[1], 0.0))
        assert r.ok, (a, b, r.reason)
        assert r.min_clearance_m >= 0.30 - 1e-6
        n += 1
    assert n == 20


def test_goal_refusals_each_with_own_reason_and_fast():
    s = two_rooms()
    s.box(7.0, 1.0, 7.8, 1.6, 0.76)                      # table (obstacle in the 0.10-1.40 band)
    s.unknown((8.5, 2.5, 9.5, 3.5))
    s.stairs((6.0, 2.8, 7.0, 3.6), "y", 4, 0.17)
    s.drop((6.0, 0.3, 6.6, 0.8), 0.5)
    g = s.rasterise()
    pl = Planner(g)
    cases = {"wall": ((0.05, 2.0, 0.0), "goal_wall"), "table": ((7.4, 1.3, 0.76), "goal_wall"), "unknown": ((9.0, 3.0, 0.0), "goal_unseen_unknown"),
             "outside": ((20.0, 20.0, 0.0), "goal_outside_map"), "stairs": ((6.5, 3.0, 0.2), None), "drop": ((6.3, 0.5, 0.0), None)}
    for name, (goal, code) in cases.items():
        t = time.perf_counter()
        r = pl.plan((1.0, 1.0), goal)
        assert not r.ok, name
        assert time.perf_counter() - t < 0.2
        if code:
            assert r.code == code, (name, r.code)
    assert pl.plan((1.0, 1.0), (6.5, 2.9, 0.2)).code in ("goal_stairs", "goal_step", "goal_raised", "goal_steep")
    assert pl.plan((1.0, 1.0), (6.3, 0.5, -0.5)).code in ("goal_drop", "goal_step", "goal_other_level", "goal_steep")
    r_top = pl.plan((1.0, 1.0), (7.4, 1.3, 0.76))
    assert r_top.reason and "furniture" in r_top.reason


def test_raised_surface_refused():
    s = two_rooms(); s.floor_patch((6, 1, 7, 2), 0.76)
    r = Planner(s.rasterise()).plan((1.0, 1.0), (6.5, 1.5, 0.76))
    assert not r.ok and r.code in ("goal_raised",)


def test_goal_z_other_level():
    r = Planner(two_rooms().rasterise()).plan((1, 1), (3.0, 1.0, 0.8))
    assert not r.ok and r.code == "goal_other_level"


def test_step_refused_and_route_around():
    s = Scene((0, 0, 10, 6))
    s.wall(0, 0, 10, 0.1).wall(0, 5.9, 10, 6).wall(0, 0, 0.1, 6).wall(9.9, 0, 10, 6)
    s.floor_patch((4.9, 0.1, 5.1, 3.0), 0.15)            # a 0.15 m kerb-like strip with a gap at y>3
    pl = Planner(s.rasterise())
    r = pl.plan((1.0, 1.0), (8.0, 1.0, 0.0))
    assert r.ok
    assert max(p[1] for p in [(1.0, 1.0)] + r.waypoints) > 3.0           # went round the step
    assert pl.plan((1.0, 1.0), (5.0, 1.0, 0.15)).code in ("goal_step", "goal_stairs", "goal_steep", "goal_raised", "goal_too_close")
    # fully blocked by the step: no path, never over it
    s2 = Scene((0, 0, 10, 6)); s2.wall(0, 0, 10, 0.1).wall(0, 5.9, 10, 6).wall(0, 0, 0.1, 6).wall(9.9, 0, 10, 6)
    s2.floor_patch((4.9, 0.1, 5.1, 5.9), 0.15)
    r2 = Planner(s2.rasterise()).plan((1.0, 1.0), (8.0, 1.0, 0.0))
    assert not r2.ok and r2.code in ("no_path", "narrow_passage")


def test_stairs_refused_with_reason():
    s = Scene((0, 0, 8, 4)); s.wall(0, 0, 8, 0.1).wall(0, 3.9, 8, 4).wall(0, 0, 0.1, 4).wall(7.9, 0, 8, 4)
    s.stairs((4, 0.1, 6, 3.9), "x", 4, 0.17)
    pl = Planner(s.rasterise())
    r = pl.plan((1.0, 2.0), (5.8, 2.0, 0.68 + 0.0))
    assert not r.ok
    r = pl.plan((1.0, 2.0), (4.6, 2.0, 0.17))
    assert not r.ok and r.code in ("goal_stairs", "goal_step")
    assert pl.plan((1.0, 2.0), (7.0, 2.0, 0.0)).ok is False   # the stair block spans the room: not reachable


def test_unseen_floor_costs_at_least_3x():
    cfg = NavMapConfig()
    # seen route is longer: direct line crosses an unseen patch
    def build(detour_extra):
        s = Scene((0, 0, 12, 8)); s.wall(0, 0, 12, 0.1).wall(0, 7.9, 12, 8).wall(0, 0, 0.1, 8).wall(11.9, 0, 12, 8)
        s.unseen((5, 3, 7, 5))                              # unseen patch in the middle
        s.wall(5, 0.1, 7, 3 - 0.0).wall(5, 5, 7, 7.9)
        if detour_extra:
            s.wall(5, 3, 7, 3.001)
        return s
    # open corridor of unseen floor 2 m wide (the only way) -> allowed, carved_fraction > 0
    r = Planner(build(False).rasterise(cfg)).plan((1.0, 4.0), (10.5, 4.0, 0.0))
    assert r.ok and r.carved_fraction > 0.1
    # policy refuse -> no path
    r2 = Planner(build(False).rasterise(cfg), NavMapConfig(floor_policy="refuse")).plan((1.0, 4.0), (10.5, 4.0, 0.0))
    assert not r2.ok
    # open 20 x 20 m room, an unseen patch on the straight line: a seen detour whose extra length is below
    # (carved_cost - 1) x patch width is preferred; above it the planner crosses the unseen floor
    def room(patch):
        s = Scene((0, 0, 20, 20)); s.wall(0, 0, 20, 0.1).wall(0, 19.9, 20, 20).wall(0, 0, 0.1, 20).wall(19.9, 0, 20, 20)
        s.unseen(patch)
        return Planner(s.rasterise())
    assert cfg.carved_cost >= 3.0
    r_avoid = room((8, 3.4, 12, 16.6)).plan((2, 10), (18, 10, 0))     # 4 m wide: extra 8 m vs detour extra ~6.3 m
    assert r_avoid.ok and r_avoid.carved_fraction < 0.05     # only a corner graze is tolerated
    r_cross = room((9, 3.4, 11, 16.6)).plan((2, 10), (18, 10, 0))     # 2 m wide: extra 4 m < detour extra ~5.6 m
    assert r_cross.ok and r_cross.carved_fraction > 0.05


def test_no_path_reason_names_walls():
    s = Scene((0, 0, 10, 4)); s.wall(0, 0, 10, 0.1).wall(0, 3.9, 10, 4).wall(0, 0, 0.1, 4).wall(9.9, 0, 10, 4).wall(5, 0, 5.1, 4)
    r = Planner(s.rasterise()).plan((1, 2), (8, 2, 0.0))
    assert not r.ok and r.code == "no_path" and "not connected" in r.reason


def test_dynamic_layer_blocks_and_replans():
    g = two_rooms(0.86).rasterise()
    pl = Planner(g)
    assert pl.plan((1, 2), (8, 2, 0)).ok
    r = pl.plan((1, 2), (8, 2, 0), dynamic_lethal_xy=[(5.0, 2.0)], dynamic_radius=0.3)
    assert not r.ok


def test_legs_and_start_snap_and_turn_clearance():
    pl = Planner(two_rooms().rasterise())
    r = pl.plan((1.0, 0.25), (3.0, 1.0, 0.0))        # start close to the wall: snapped
    assert r.ok
    skip = 2 if r.legs[0].kind == "approach" else 0     # the first-leg-away exception (start inside the inflation band)
    for l in r.legs[skip:-1]:
        assert l.length_m >= 0.5 - 1e-6
    r2 = pl.plan((1.0, 1.0), (3.0, 1.0, 0.0), min_leg_m=0.2)
    assert r2.ok
    assert len(r.vertex_turn_clearance_m) == len(r.waypoints) + 1
    ok, cl = pl.turn_ok(5.0, 2.0)
    assert ok and cl >= 0.30
    ok, cl = pl.turn_ok(1.0, 0.15)
    assert not ok


def test_property_no_segment_crosses_lethal_random_maps():
    rng = np.random.default_rng(7)
    viol = 0
    n_ok = 0
    for trial in range(60):
        s = Scene((0, 0, 8, 8)); s.wall(0, 0, 8, 0.1).wall(0, 7.9, 8, 8).wall(0, 0, 0.1, 8).wall(7.9, 0, 8, 8)
        for _ in range(rng.integers(4, 10)):
            x, y = rng.uniform(0.5, 7), rng.uniform(0.5, 7); w, h = rng.uniform(0.2, 1.8), rng.uniform(0.2, 1.8)
            s.box(x, y, x + w, y + h, 0.8)
        g = s.rasterise(); pl = Planner(g)
        a = (rng.uniform(1, 7), rng.uniform(1, 7)); b = (rng.uniform(1, 7), rng.uniform(1, 7))
        r = pl.plan(a, (b[0], b[1], 0.0))
        if not r.ok:
            continue
        n_ok += 1
        d = pl._base["passable"]
        pts = [a] + r.waypoints
        for p, q in zip(pts[:-1], pts[1:]):
            if not pl._los(p, q, d):
                # the first leg may start in the snapped band
                if p == a and r.legs[0].kind == "approach":
                    continue
                viol += 1
    assert n_ok > 15
    assert viol == 0


def test_plan_timing_house_size():
    s = Scene((0, 0, 20, 20)); s.wall(0, 0, 20, 0.1).wall(0, 19.9, 20, 20).wall(0, 0, 0.1, 20).wall(19.9, 0, 20, 20)
    for x in (5, 10, 15):
        s.wall_with_door(x, 0, 20, 3 + x * 0.3, 3.9 + x * 0.3)
    pl = Planner(s.rasterise())
    ts = []
    for k in range(10):
        t = time.perf_counter()
        r = pl.plan((1.0, 1.0 + k), (18.0, 18.0 - k, 0.0))
        ts.append(time.perf_counter() - t)
        assert r.ok, r.reason
    print("plan 20x20 m p95 s", np.percentile(ts, 95))
    assert max(ts) < 2.0


def _rect_dist(p, r):
    return math.hypot(max(r[0] - p[0], 0, p[0] - r[2]), max(r[1] - p[1], 0, p[1] - r[3]))


def test_final_approach_to_a_goal_beside_a_pillar_does_not_hug_it():
    """Round 3 (EVIDENCE.md item 3, goal next to a pillar): the existing soft clearance cost + the shortcut rule already keep the last metre of the
    path on the free side: it never gets closer to the obstacle than the goal itself is (plus a 5 cm sample tolerance), from either side."""
    s = Scene((0, 0, 9, 6))
    s.wall(0, 0, 9, 0.1).wall(0, 5.9, 9, 6).wall(0, 0, 0.1, 6).wall(8.9, 0, 9, 6)
    pillar = (6.6, 2.7, 7.0, 3.2)
    s.box(*pillar)
    pl = Planner(s.rasterise())
    goal = (6.8, 3.75)
    g_clear = _rect_dist(goal, pillar)
    assert 0.45 < g_clear < 0.6
    for start in ((5.0, 0.9), (8.2, 0.9), (4.5, 4.5)):
        r = pl.plan(start, (goal[0], goal[1], 0.0))
        assert r.ok, (start, r.reason)
        pts = [start] + list(r.waypoints)
        dense = []
        for a, b in zip(pts, pts[1:]):
            n = max(2, int(math.dist(a, b) / 0.05))
            dense += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]
        last = [p for p in dense if math.dist(p, pts[-1]) <= 1.0]
        assert min(_rect_dist(p, pillar) for p in last) >= min(g_clear, 0.35) - 0.05, (start, min(_rect_dist(p, pillar) for p in last))
