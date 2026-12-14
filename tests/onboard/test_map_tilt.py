"""The map levels each scan with the measured waist and pelvis tilt."""
import numpy as np

from humanoid_arc_bme.onboard.pipeline.perception.ground import gravity_unalign
from humanoid_arc_bme.onboard.runtime.mapview import MapService, MapView


def floor():
    g = np.linspace(-3, 3, 40)
    return np.array([(x, y, 0.0) for x in g for y in g])


def test_a_leaning_robot_still_sees_a_level_floor():
    leaning = gravity_unalign(floor(), 0.05, 0.10)              # what the robot sees when pitched 0.1 rad
    assert np.abs(leaning[:, 2]).max() > 0.3
    svc = MapService(MapView(), tilt_fn=lambda: ([0.0, 0.0, 0.0], 0.05, 0.10, 0.78))
    assert np.abs(svc._level(leaning)[:, 2]).max() < 1e-6


def test_without_a_robot_state_the_scan_is_unchanged():
    svc = MapService(MapView(), tilt_fn=lambda: None)
    assert svc._level(floor()) is not None and np.array_equal(svc._level(floor()), floor())
