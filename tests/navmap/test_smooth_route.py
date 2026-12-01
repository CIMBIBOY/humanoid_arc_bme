"""navmap/smooth.py: corner rounding of the planner polyline (2026-11-30)."""
import math

from humanoid_arc_bme.navmap.smooth import round_corners


def test_right_angle_becomes_a_tangent_arc_of_the_radius():
    out = round_corners([(0, 0), (3, 0), (3, 3)], 1.0)
    assert out[0] == (0.0, 0.0) and out[-1] == (3.0, 3.0)
    assert min(math.dist(p, (2.0, 0.0)) for p in out) < 1e-9 and min(math.dist(p, (3.0, 1.0)) for p in out) < 1e-9   # tangent points
    assert all(abs(math.dist(p, (2.0, 1.0)) - 1.0) < 1e-9 for p in out[1:-1] if p[0] > 1.9 and p[1] < 1.1)


def test_short_legs_shrink_the_arc_and_the_end_points_stay():
    out = round_corners([(0, 0), (1, 0), (1, 1)], 2.0)
    assert out[0] == (0.0, 0.0) and out[-1] == (1.0, 1.0)
    assert all(0.0 <= p[0] <= 1.0 + 1e-9 and -1e-9 <= p[1] <= 1.0 + 1e-9 for p in out)        # inside the corner's bounding box


def test_blocked_arc_keeps_the_sharp_corner():
    out = round_corners([(0, 0), (3, 0), (3, 3)], 1.0, free=lambda a, b: True)
    assert len(out) > 3
    out2 = round_corners([(0, 0), (3, 0), (3, 3)], 1.0, free=lambda a, b: False)
    assert out2 == [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0)]


def test_straight_route_and_two_points_are_unchanged():
    assert round_corners([(0, 0), (1, 0)], 1.0) == [(0.0, 0.0), (1.0, 0.0)]
    assert round_corners([(0, 0), (1, 0), (2, 0)], 1.0) == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]


def test_point_budget_is_respected_by_coarsening_the_arcs():
    zig = [(0, 0), (2, 0), (2, 2), (4, 2), (4, 4), (6, 4), (6, 6)]
    out = round_corners(zig, 0.8, arc_step_rad=0.1, max_points=20)
    assert len(out) <= 20 and out[-1] == (6.0, 6.0)
