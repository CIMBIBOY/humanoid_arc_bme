"""LidarDistance.peek / view3d: the read-only views the operator UI draws (what the guard sees, and why it stops)."""
import math

import numpy as np

from humanoid_arc_bme.onboard.nav.lidar_distance import LidarDistance


class Frame:
    def __init__(self, points, stamp=100.0):
        self.points, self.stamp = np.asarray(points, float), stamp


class Src:
    def __init__(self, frame):
        self.f = frame

    def latest(self):
        return self.f


def guard(points, now=100.1, **kw):
    return LidarDistance(Src(Frame(points)), clock=lambda: now, **kw)


def test_peek_matches_the_number_the_guard_uses():
    pts = [[0.60, 0.0, 0.5], [0.62, 0.1, 0.6], [0.65, -0.1, 0.7], [0.9, 0.0, 0.5], [2.0, 0.0, 0.5]]
    g = guard(pts)
    v = g.peek()
    assert v["scan"] and not v["stale"]
    assert math.isclose(v["fwd"]["distance"], g(1), abs_tol=1e-9) and math.isclose(v["fwd"]["distance"], 0.65)
    assert len(v["fwd"]["used"]) == 3 and v["fwd"]["used"][-1][0] == 65            # whole cm, the 3rd nearest is the reading
    assert v["rear"]["distance"] is None and g(-1) == math.inf


def test_returns_inside_min_range_are_reported_as_ignored_not_as_hits():
    pts = [[0.30, 0.1, 0.6], [0.35, -0.1, 0.5], [0.38, 0.0, 0.7]]                    # the robot's own arms: inside min_range 0.4
    g = guard(pts)
    v = g.peek()
    assert v["fwd"]["distance"] is None and v["fwd"]["hits"] == []
    assert v["ignored_near_count"] == 3 and len(v["ignored_near"]) == 3
    assert g(1) == math.inf


def test_stale_and_missing_scan():
    assert LidarDistance(Src(None)).peek() == {"scan": False, "zone": LidarDistance(Src(None)).peek()["zone"]}
    g = guard([[1.0, 0.0, 0.5]], now=101.0)                                           # 0.9 s old > max_age 0.3 s
    v = g.peek()
    assert v["stale"] and g(1) is None


def test_view3d_thins_evenly_and_caps_and_does_not_mutate():
    rng = np.random.default_rng(0)
    pts = rng.uniform([-3, -3, 0], [3, 3, 2], size=(30000, 3))
    g = guard(pts)
    v = g.view3d(max_points=5000)
    assert len(v["points"]) % 3 == 0 and len(v["points"]) // 3 <= 5000
    assert v["points_cm"] is True
    dense = np.array([[1.0, 0.0, 0.5]] * 500)                                         # 500 copies of one point -> one cell
    assert len(guard(dense).view3d()["points"]) == 3
    before = g._d.copy()
    g.view3d()
    assert g._d == before


def test_nan_points_are_dropped():
    v = guard([[1.0, 0.0, 0.5], [float("nan"), 0, 0], [2.0, float("inf"), 0.5]]).view3d()
    assert len(v["points"]) == 3


def test_stale_scan_shows_no_reading_like_the_guard():
    g = guard([[0.6, 0.0, 0.5]] * 5, now=101.0)                                        # 0.9 s old
    v = g.peek()
    assert v["stale"] and v["fwd"]["distance"] is None and g(1) is None


def test_view3d_speed_budget():
    import time
    rng = np.random.default_rng(1)
    g = guard(rng.uniform([-4, -4, 0], [4, 4, 2], size=(20000, 3)))
    g.view3d()
    t = time.perf_counter()
    for _ in range(5):
        g.view3d(max_points=12000)
    assert (time.perf_counter() - t) / 5 < 0.02
