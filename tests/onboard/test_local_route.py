import math

import numpy as np

from humanoid_arc_bme.onboard.nav.local_route import route, steer


def wall(x, ys):
    return [(x, y) for y in ys]


def clearance(path, cells):
    return min(math.dist(p, c) for p in path for c in cells)


def test_straight_when_nothing_is_there():
    at = steer([(0.0, 1.5)], (2.0, 0.0))
    assert at[0] > 0.4 and abs(at[1]) < 0.11


def test_goes_round_a_box():
    box = [(1.0, y) for y in np.arange(-0.2, 0.21, 0.05)]
    path = route(box, (2.2, 0.0))
    assert path and clearance(path, box) >= 0.25 and max(abs(y) for _x, y in path) > 0.4


def test_finds_the_middle_of_a_door_from_off_centre():
    door = wall(1.0, np.r_[np.arange(0.425, 2.0, 0.05), -np.arange(0.425, 2.0, 0.05)])          # 0.8 m opening
    door = [(x, y + 0.2) for x, y in door]                                                       # the robot is 0.2 m off its centre
    path = route(door, (2.2, 0.2))
    through = [y for x, y in path if 0.9 <= x <= 1.1]
    assert path and through and all(abs(y - 0.2) <= 0.15 for y in through)


def test_no_way_is_said():
    assert route(wall(0.6, np.arange(-2.0, 2.0, 0.05)), (2.0, 0.0)) == []
