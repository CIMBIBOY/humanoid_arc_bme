"""Turning in place next to something on one side (operator, 2026-12-14)."""
import math

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage


class Source:
    def __init__(self, front, left, right):
        self.front, self.sides = front, (left, right)

    def __call__(self, direction):
        return self.front if direction >= 0 else math.inf

    def turn_sides(self):
        return self.sides


def turn(source, wz, away=0.25):
    st = ObstacleStage(source, turn_clearance_m=0.32, turn_clearance_away_m=away)
    return st.apply((0.0, 0.0, wz)).cmd[2] != 0.0


def test_something_on_the_right_allows_the_turn_to_the_left_only():
    s = Source(front=0.05, left=math.inf, right=0.28)
    assert turn(s, +0.4) and not turn(s, -0.4)


def test_beside_but_not_close_allows_both_turns():
    s = Source(front=0.05, left=math.inf, right=0.40)
    assert turn(s, +0.4) and turn(s, -0.4)


def test_very_close_or_both_sides_blocks_both_turns():
    for s in (Source(0.05, math.inf, 0.20), Source(0.05, 0.28, 0.28)):
        assert not turn(s, +0.4) and not turn(s, -0.4)


def test_without_the_setting_nothing_changes():
    assert not turn(Source(front=0.05, left=math.inf, right=0.40), +0.4, away=None)
