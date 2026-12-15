"""The safety gate judges the path the body will take, turn included (2026-12-15, user request): a wall straight ahead that the robot is
turning away from no longer caps its speed, a wall on the inside of the curve does, and the first v * lag metres are still straight."""
from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.arc_corridor import arc_distance
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage

KW = dict(half_width=0.25, max_range=3.0, cell_m=0.05, lag_s=1.3, extra_half_m=0.05, wz_min=0.05)


def wall_ahead(x):
    return np.array([[x, y] for y in np.arange(-0.6, 0.61, 0.05)])


def test_straight_command_is_the_old_corridor():
    assert arc_distance(wall_ahead(1.0), 0.5, 0.0, [0.0], **KW) == pytest.approx(0.975)
    assert arc_distance(np.zeros((0, 2)), 0.5, 0.0, [0.0], **KW) == math.inf


def test_a_wall_ahead_beyond_the_lag_distance_is_missed_when_turning_away_hard():
    # 0.5 m/s, 0.5 rad/s left: radius 1 m. A wall 2.0 m ahead is far outside a circle of radius 1 m (the path turns round before it).
    assert arc_distance(wall_ahead(2.0), 0.5, 0.0, [0.5], **KW) == math.inf
    # the straight corridor would have seen it
    assert arc_distance(wall_ahead(2.0), 0.5, 0.0, [0.0], **KW) < 2.0


def test_the_first_lag_metres_stay_straight():
    # 0.5 m/s * 1.3 s = 0.65 m: a cell 0.5 m ahead, 0.24 m to the right (off the left arc, inside the straight corridor) still counts
    assert arc_distance(np.array([[0.5, -0.24]]), 0.5, 0.0, [0.5], **KW) == pytest.approx(0.475)
    assert arc_distance(np.array([[0.8, -0.24]]), 0.5, 0.0, [0.5], **KW) == math.inf


def test_a_cell_on_the_inside_of_the_curve_is_seen():
    # left turn, radius 1 m: the path passes (0.5, 0.134). A cell there is on the path, a cell at (0.5, -0.4) is not.
    on = np.array([[0.5, 0.134]])
    assert arc_distance(on, 0.5, 0.0, [0.5], **KW) < 0.65
    off = np.array([[0.9, -0.4]])
    assert arc_distance(off, 0.5, 0.0, [0.5], **KW) == math.inf
    assert arc_distance(off, 0.5, 0.0, [0.0], **KW) == math.inf          # beside the straight corridor too


def test_the_measured_yaw_rate_is_covered_as_well():
    cell = np.array([[0.94, -0.29]])                    # on the right-hand arc (wz -0.3, radius 1.67 m), outside the left one
    assert arc_distance(cell, 0.5, 0.0, [0.3], **KW) == math.inf
    assert arc_distance(cell, 0.5, 0.0, [0.3, -0.3], **KW) < 1.2


class Src:
    heading_aware = False

    def __init__(self, straight, arc):
        self.straight, self.arc, self.calls = straight, arc, []

    def __call__(self, direction):
        return self.straight

    def arc_distance(self, vx, vy, rates, lag, extra, wz_min):
        self.calls.append((vx, vy, tuple(rates)))
        return self.arc


def stage(src, arc=True):
    return ObstacleStage(distance=src, arc_aware=arc, a_stop=0.3, d_margin=0.5)


def test_the_stage_uses_the_arc_distance_while_turning_and_only_then():
    src = Src(straight=0.8, arc=math.inf)
    r_arc = stage(src).apply((0.5, 0.0, 0.4))
    r_str = stage(src).apply((0.5, 0.0, 0.0))
    r_off = stage(src, arc=False).apply((0.5, 0.0, 0.4))
    assert r_arc.scale > r_str.scale and r_off.scale == r_str.scale     # turning away: not capped by the wall ahead
    assert src.calls and src.calls[0][2] == (0.4,)


def test_the_stage_keeps_the_straight_reading_when_the_arc_cannot_be_judged():
    assert stage(Src(0.8, None)).apply((0.5, 0.0, 0.4)).scale == stage(Src(0.8, None), arc=False).apply((0.5, 0.0, 0.4)).scale

    class NoArc:
        def __call__(self, direction):
            return 0.8
    assert stage(NoArc()).apply((0.5, 0.0, 0.4)).scale == stage(NoArc(), arc=False).apply((0.5, 0.0, 0.4)).scale


def test_a_closer_arc_reading_caps_more_than_the_straight_one():
    r = stage(Src(straight=math.inf, arc=0.7)).apply((0.5, 0.0, 0.4))
    assert r.scale < 1.0 and r.distance == pytest.approx(0.7)


def test_default_is_off():
    assert ObstacleStage(distance=Src(0.8, 0.1)).arc_aware is False
