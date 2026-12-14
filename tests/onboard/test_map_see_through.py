"""The map drops what the lidar sees through, keeps what it cannot see behind, and ignores a single stray return."""
import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime.mapview import MapView

POSE = Pose((0.0, 0.0, 0.0))


def _floor():
    x, y = np.meshgrid(np.arange(-5, 5, 0.05), np.arange(-5, 5, 0.05))
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def _wall(x, z0=0.0, z1=1.6):
    y, z = np.meshgrid(np.arange(-0.6, 0.6, 0.02), np.arange(z0, z1, 0.02))
    return np.column_stack([np.full(y.size, x), y.ravel(), z.ravel()])


def _above(v, x):
    idx = v.arrays()[0]
    return int(((np.abs((idx[:, 0] + 0.5) * v.voxel - x) < 0.11) & (idx[:, 2] >= 2) & (idx[:, 2] < 12)).sum()) if len(idx) else 0


def test_something_that_left_is_erased_after_two_scans():
    v = MapView(level_floor=True, see_through=True)
    v.add_scan(POSE, np.vstack([_floor(), _wall(2.0, 0.2, 0.8)]), 1.0)
    before = _above(v, 2.0)
    v.add_scan(POSE, np.vstack([_floor(), _wall(3.5)]), 2.0)            # gone: the rays now reach the wall behind
    assert _above(v, 2.0) == before                                     # once is not enough
    v.add_scan(POSE, np.vstack([_floor(), _wall(3.5)]), 3.0)
    assert before > 20 and _above(v, 2.0) < 0.1 * before and _above(v, 3.5) > 20


def test_what_is_hidden_or_not_looked_at_stays():
    near = _floor()[np.hypot(*_floor()[:, :2].T) < 1.4]                  # no return from anywhere behind x = 1.5
    v = MapView(level_floor=True, see_through=True)
    v.add_scan(POSE, np.vstack([_floor(), _wall(3.0)]), 1.0)
    before = _above(v, 3.0)
    for i in (2.0, 3.0, 4.0):
        v.add_scan(POSE, np.vstack([near, _wall(1.5, 0.0, 2.6)]), i)     # something tall in front hides it
        v.add_scan(POSE, near, i + 0.5)                                  # nothing returned from that direction
    assert _above(v, 3.0) == before


def test_one_stray_return_does_not_count_until_seen_again():
    v = MapView(level_floor=True, confirm_scans=2)
    stray = np.array([[2.0, 0.0, 0.5]])
    v.add_scan(POSE, np.vstack([_floor(), stray]), 1.0)
    assert _above(v, 2.0) == 0 and len(v.arrays()[0]) > 1000           # floor counts at once
    v.add_scan(POSE, np.vstack([_floor(), stray]), 2.0)
    assert _above(v, 2.0) == 1
