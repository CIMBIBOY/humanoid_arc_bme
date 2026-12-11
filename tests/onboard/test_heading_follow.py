"""Heading follow (G1_HEADING_FOLLOW=1): walk where the body points, not where it was commanded."""
import math

import pytest

from humanoid_arc_bme.onboard.runtime import groot_controller as G


def _walk(body_deg, monkeypatch, on=True):
    monkeypatch.setenv("G1_HEADING_FOLLOW", "1" if on else "0")
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, walk_mode=1, min_walk_speed=0.3)
    c._cmd, c._body_yaw = (0.4, 0.0, 0.0), math.radians(body_deg)
    c._planner_msg()
    x, y, _ = c.last_planner["movement"]
    return math.degrees(math.atan2(y, x))


@pytest.mark.parametrize("body,expected", [(20, 20), (-15, -15), (80, 30), (-170, -30), (0, 0)])
def test_walks_where_the_body_points_within_30_degrees(body, expected, monkeypatch):
    assert _walk(body, monkeypatch) == pytest.approx(expected, abs=0.2)


def test_off_by_default_keeps_the_commanded_direction(monkeypatch):
    assert _walk(20, monkeypatch, on=False) == 0.0
