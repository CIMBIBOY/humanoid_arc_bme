"""The route planner gets what the guard sees (operator, 2026-12-14: routes led up to things only the depth camera saw)."""
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintGuard
from humanoid_arc_bme.onboard.runtime import planner2d


def tracker():
    g = FootprintGuard.__new__(FootprintGuard)
    g.now = 0.0
    g.clock = lambda: g.now
    g._stamp = 1.0
    return g


def see(g, cells, pose, dt=0.1):
    g.now += dt
    g._pose = pose
    g._track_solid(np.array(cells, float).reshape(-1, 3), pose)


def test_only_a_thing_seen_for_a_second_reaches_the_planner_in_odom():
    g, pose = tracker(), (2.0, 3.0, math.pi / 2)
    for _ in range(5):
        see(g, [(1.0, 0.0, 0.5)], pose)
    assert g.obstacle_points() == []                                   # 0.5 s: not yet
    for _ in range(8):
        see(g, [(1.0, 0.0, 0.5)], pose)
    pts = g.obstacle_points()
    assert len(pts) == 1 and math.dist(pts[0], (2.0, 4.0)) < 0.11      # 1 m ahead of a robot facing +y


def test_nothing_is_learnt_while_turning():
    g = tracker()
    for n in range(30):
        see(g, [(1.0, 0.0, 0.5)], (0.0, 0.0, 0.05 * n))                # 0.5 rad/s
    assert g.obstacle_points() == []


def test_the_planner_goes_round_what_only_the_guard_sees():
    idx = np.array([(i, j, 0) for i in range(-10, 45) for j in range(-20, 20)], dtype=np.int32)      # open floor, nothing mapped

    class Map:
        voxel = 0.1

        def arrays(self):
            return idx, np.zeros(len(idx)), None

    class Guard:
        def obstacle_points(self):
            return [(1.5, y / 10) for y in range(-4, 5)]                        # a low box across the straight line

    nav = type("N", (), {})()
    planner2d.connect(nav, Map(), type("S", (), {"distance": Guard(), "last": None})(), 0.3, lambda: 0.0)
    path = nav.planner((0.0, 0.0), (3.0, 0.0))
    assert max(abs(y) for _x, y in path) > 0.6
    assert not nav.route_clear([(0.0, 0.0), (3.0, 0.0)])


def test_an_accepted_goal_with_something_beside_it_is_approached_not_refused():
    idx = np.array([(i, j, 0) for i in range(-10, 45) for j in range(-20, 20)], dtype=np.int32)
    box = [(3.0, 0.1)]
    with pytest.raises(ValueError, match="of an obstacle"):
        planner2d.plan(idx, 0.1, (0.0, 0.0), (3.0, 0.0), extra_xy=box)                       # a new goal: refused
    path = planner2d.plan(idx, 0.1, (0.0, 0.0), (3.0, 0.0), extra_xy=box, origin=(0.0, 0.0))  # a replan: as close as there is room
    assert 0.2 < math.dist(path[-1], (3.0, 0.0)) <= 0.7 and math.dist(path[-1], box[0]) >= 0.25


def test_an_unreachable_goal_is_approached_instead_of_refused():
    idx = [(i, j, 0) for i in range(-10, 45) for j in range(-20, 20)]
    idx += [(25, j, k) for j in range(-20, 20) for k in (3, 4)]                                  # a wall across the whole map at x = 2.5
    idx = np.array(idx, dtype=np.int32)
    with pytest.raises(ValueError):
        planner2d.plan(idx, 0.1, (0.0, 0.0), (3.5, 0.0))
    path = planner2d.plan(idx, 0.1, (0.0, 0.0), (3.5, 0.0), closest_ok=True)
    assert 1.8 < path[-1][0] < 2.2 and abs(path[-1][1]) < 0.3 and not path.partial              # in front of the wall
    with pytest.raises(ValueError):                                                             # already there: refused
        planner2d.plan(idx, 0.1, (path[-1][0], 0.0), (3.5, 0.0), closest_ok=True)
