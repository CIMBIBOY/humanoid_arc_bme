"""A new goal whose only part route leads away from it is refused."""
import pytest

from humanoid_arc_bme.onboard.runtime import path_follow as pf


def _adapter(end):
    class Leg(list):
        partial = True

    a = pf.NavSessionAdapter.__new__(pf.NavSessionAdapter)
    a.gen, a.virtual, a.replans, a.clock = 0, [], 0, lambda: 0.0
    a._fresh_fix = lambda: (0.0, 0.0, 0.0, 0.0)
    a.planner = lambda start, goal, extra, **kw: Leg([start, end])
    return a


def test_part_route_leading_away_is_refused():
    with pytest.raises(ValueError, match="leads away"):
        _adapter((-0.8, 0.0)).plan_goal([(1.5, 0.0)])


def test_part_route_toward_the_goal_is_kept():
    assert _adapter((0.8, 0.0)).plan_goal([(1.5, 0.0)]).partial
