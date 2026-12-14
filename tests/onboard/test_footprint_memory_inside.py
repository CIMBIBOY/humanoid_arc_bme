"""A remembered cell that ends up inside the robot's own body is forgotten; one just ahead of the feet is kept."""
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintConfig, FootprintGuard
from humanoid_arc_bme.onboard.sensors.own_body import BODY_JOINTS


def _guard():
    return FootprintGuard(SimpleNamespace(latest=lambda: None), depth=None, joints_fn=lambda: None, attitude_fn=lambda: None,
                          pose_fn=lambda: None, cfg=FootprintConfig(require_depth=False))


def test_memory_inside_the_body_is_forgotten_but_not_in_front_of_it():
    g = _guard()
    none = np.zeros((0, 3))
    g._remember(np.array([[0.6, 0.0, 1.2]]), none, (0.0, 0.0, 0.0))       # something seen 0.6 m ahead
    at_feet = g._remember(none, none, (0.4, 0.0, 0.0))                     # walked up to it: 0.2 m ahead, out of view
    assert len(at_feet) == 1 and abs(at_feet[0][0] - 0.2) < 0.03
    assert len(g._remember(none, none, (0.55, 0.0, 0.0))) == 0             # it would now be inside the body


def test_a_cell_no_sensor_hits_again_cannot_stay():
    g, now = _guard(), [0.0]
    g.clock = lambda: now[0]
    none = np.zeros((0, 3))
    g._remember(np.array([[0.6, 0.0, 1.2], [0.6, 0.3, 0.2]]), none, (0.0, 0.0, 0.0))     # something tall and something low
    for now[0], left in ((9.0, 2), (11.0, 1), (59.0, 1), (61.0, 0)):
        assert len(g._remember(none, none, (0.0, 0.0, 0.0))) == left, now[0]


def test_a_live_return_inside_the_body_is_never_an_obstacle():
    now = [100.0]
    floor = np.array([(x, y, 0.0) for x in np.arange(-2, 2, 0.05) for y in np.arange(-1, 1, 0.05)])
    head = np.tile([0.02, 0.1, 1.2], (20, 1))                     # a leak of the own-body mask (or the rope) at the head
    ahead = np.tile([0.8, 0.0, 0.5], (20, 1))
    frame = SimpleNamespace(stamp=100.0, points=np.vstack([floor, head, ahead]))
    joints = {n: 0.0 for n in BODY_JOINTS}
    g = FootprintGuard(SimpleNamespace(latest=lambda: frame), joints_fn=lambda: joints, attitude_fn=lambda: (0.0, 0.0),
                       cfg=FootprintConfig(require_depth=False, memory=False), clock=lambda: now[0])
    assert 0.6 < g(1) < 0.85                                       # the box ahead, not 0.0 from the head


def test_one_noisy_reading_is_not_remembered_but_a_real_thing_is():
    g, now = _guard(), [0.0]
    g.cfg, g.clock = FootprintConfig(require_depth=False, memory_confirm=3), lambda: now[0]
    none, cell, here = np.zeros((0, 3)), np.array([[0.6, 0.0, 0.13]]), (0.0, 0.0, 0.0)
    assert len(g._remember(cell, none, here)) == 1                  # seen now: counts at once
    now[0] = 0.1
    assert len(g._remember(none, none, here)) == 0                  # one reading leaves nothing behind
    for now[0] in (2.0, 2.1, 2.2):
        g._remember(cell, none, here)
    now[0] = 2.3
    assert len(g._remember(none, none, here)) == 1                  # seen three times: remembered
