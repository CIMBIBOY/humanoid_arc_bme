"""LidarDistance: the Livox corridor distance that feeds the runtime's ObstacleStage."""

import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.nav.lidar_distance import LidarDistance
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame


class Src:
    def __init__(self, pts=None, stamp=10.0):
        self.frame = None if pts is None else LidarFrame(stamp, np.array(pts, dtype=float).reshape(-1, 3))

    def latest(self):
        return self.frame


def dist(pts, now=10.1, **kw):
    return LidarDistance(Src(pts), clock=lambda: now, **kw)


WALL = [[1.0, y, 0.6] for y in np.linspace(-0.3, 0.3, 7)]


def test_wall_ahead_gives_its_distance_and_nothing_behind():
    d = dist(WALL)
    assert d(1) == pytest.approx(1.0) and d(-1) == math.inf


def test_wall_behind_is_seen_by_the_rear_direction():
    d = dist([[-x, y, z] for x, y, z in WALL])
    assert d(-1) == pytest.approx(1.0) and d(1) == math.inf


def test_floor_overhead_side_far_and_body_returns_are_ignored():
    pts = [[1.0, 0.0, 0.02], [1.0, 0.0, 2.0], [1.0, 1.5, 0.6], [5.0, 0.0, 0.6], [0.2, 0.0, 0.6]] * 3
    assert dist(pts)(1) == math.inf


def test_a_single_stray_point_does_not_count():
    assert dist([[1.0, 0.0, 0.6], [1.0, 0.1, 0.6]])(1) == math.inf        # min_hits = 3
    assert dist([[1.0, 0.0, 0.6]], min_hits=1)(1) == pytest.approx(1.0)


def test_no_scan_or_a_stale_scan_is_no_reading():
    assert LidarDistance(Src(None), clock=lambda: 10.0)(1) is None
    assert dist(WALL, now=10.5)(1) is None                                # 0.5 s old > 0.3 s
    assert dist(WALL, now=9.0)(1) is None                                 # clock went backwards


def test_bad_parameters_are_rejected():
    for kw in ({"max_age_s": 0}, {"half_width": 0}, {"z_max": 0.1}, {"min_range": 5.0}, {"min_hits": 0}):
        with pytest.raises(ValueError):
            LidarDistance(Src(WALL), **kw)


def test_through_the_obstacle_stage_a_wall_slows_then_stops_and_a_dead_lidar_stops_everything():
    src, now = Src(WALL), [10.1]
    stage = ObstacleStage(LidarDistance(src, clock=lambda: now[0]))
    assert stage.apply((0.2, 0.0, 0.0)).scale == 1.0                                    # wall at 1.0 m: no slowdown needed
    src.frame = LidarFrame(10.0, np.array([[0.55, y, 0.6] for y in np.linspace(-0.3, 0.3, 7)]))
    slowed = stage.apply((0.2, 0.0, 0.0))
    assert 0.0 < slowed.scale < 1.0 and slowed.cmd[0] < 0.2                             # 0.55 m: inside the braking zone
    src.frame = LidarFrame(10.0, np.array([[0.48, y, 0.6] for y in np.linspace(-0.3, 0.3, 7)]))
    assert stage.apply((0.2, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)                          # inside d_margin: blocked
    assert stage.apply((-0.1, 0.0, 0.0)).cmd == (-0.1, 0.0, 0.0)                        # reverse is clear: the lidar sees behind
    now[0] = 11.0                                                                       # lidar went silent
    for cmd in ((0.2, 0.0, 0.0), (-0.1, 0.0, 0.0), (0.0, 0.0, 0.3)):
        assert stage.apply(cmd).cmd == (0.0, 0.0, 0.0), cmd
