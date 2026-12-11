"""The guard's memory releases a cell when the sensors see through where it was, and keeps it when they cannot."""
import numpy as np

from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard, ray_index, seen_through

O = np.array([0.0, 0.0, 1.24])


def wall(x=3.0):
    y, z = np.meshgrid(np.arange(-0.8, 0.8, 0.01), np.arange(0.0, 1.3, 0.01))
    fx, fy = np.meshgrid(np.arange(0.3, x, 0.01), np.arange(-0.8, 0.8, 0.01))
    return np.vstack([np.c_[np.full(y.size, x), y.ravel(), z.ravel()], np.c_[fx.ravel(), fy.ravel(), np.zeros(fx.size)]])


def test_seen_through_only_when_every_return_that_way_is_farther():
    cell = np.array([[1.0, 0.0, 1.0]])
    far = O + (cell[0] - O) * 2.0
    near = O + (cell[0] - O) * 0.5
    assert seen_through(cell, O, ray_index(O, np.array([far]), 1.5), 1.5, 0.15)[0]
    assert not seen_through(cell, O, ray_index(O, np.array([far, near]), 1.5), 1.5, 0.15)[0]          # something in the way
    assert not seen_through(cell, O, ray_index(O, np.array([cell[0]]), 1.5), 1.5, 0.15)[0]            # the object itself
    assert not seen_through(cell, O, ray_index(O, np.array([[0.0, 2.0, 0.5]]), 1.5), 1.5, 0.15)[0]    # nothing seen that way


def remember(mem_height, views, n=10):
    g = FootprintGuard.__new__(FootprintGuard)
    g.cfg = FootprintConfig()
    g._mem = np.array([[1.0, 0.0, mem_height, 0.0]])
    for _ in range(n):
        g._remember(np.zeros((0, 3)), np.zeros((0, 3)), (0.0, 0.0, 0.0), views)
    return len(g._mem)


def test_a_person_who_left_is_forgotten_when_the_wall_behind_shows():
    assert remember(1.2, [(O, wall())]) == 0


def test_kept_when_the_spot_cannot_be_seen():
    assert remember(1.2, []) == 1
    assert remember(1.2, [(O, wall(0.5))]) == 1                      # blocked in front
    assert remember(0.2, [(O, np.array([[0.0, 2.0, 0.5]]))]) == 1    # low object out of view
