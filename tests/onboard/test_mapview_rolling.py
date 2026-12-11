"""The robot's map is a rolling picture: each scan is levelled to its own floor (localiser tilt must not paint the floor as obstacle) and old voxels expire."""
import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime.costmap2d import costmap
from humanoid_arc_bme.onboard.runtime.mapview import MapView, level_to_floor


def tilted_floor(deg=4.0, n=20000):
    r = np.random.default_rng(0)
    xy = r.uniform(-5, 5, (n, 2))
    return np.c_[xy, np.tan(np.radians(deg)) * xy[:, 0] + r.normal(0, 0.005, n)]


def test_levelling_removes_the_tilt_and_keeps_a_box():
    box = np.c_[np.full(200, 2.0), np.linspace(-0.2, 0.2, 200), np.linspace(0.2, 0.5, 200) + np.tan(np.radians(4)) * 2.0]
    out = level_to_floor(np.vstack([tilted_floor(), box]))
    assert np.percentile(np.abs(out[:20000, 2]), 99) < 0.03
    assert abs(out[20000:, 2].min() - 0.2) < 0.03 and abs(out[20000:, 2].max() - 0.5) < 0.03


def test_a_tilted_scan_gives_an_empty_costmap_only_when_levelled():
    cells = {}
    for level in (False, True):
        mv = MapView(level_floor=level)
        mv.add_scan(Pose((0, 0, 0)), tilted_floor(), 1.0)
        idx, stamps, _ = mv.arrays()
        cells[level] = len(costmap(idx, stamps, mv.voxel, (0.0, 0.0), 1.0)["occupied"]) // 2
    assert cells[False] > 200 and cells[True] < 10


def test_voxels_expire():
    mv = MapView(keep_s=15.0)
    mv.add_scan(Pose((0, 0, 0)), np.array([[2.0, 0.0, 0.5]]), 100.0)
    mv.add_scan(Pose((0, 0, 0)), np.array([[0.0, 2.0, 0.5]]), 110.0)
    assert len(mv.arrays()[0]) == 2
    mv.add_scan(Pose((0, 0, 0)), np.array([[0.0, 3.0, 0.5]]), 117.0)
    assert len(mv.arrays()[0]) == 2


def test_a_wandering_localiser_height_does_not_stack_floors():
    mv = MapView(level_floor=True)
    for i, z in enumerate((-0.2, 0.0, 0.13, 0.3)):
        mv.add_scan(Pose((0, 0, z)), tilted_floor(0.0), float(i))
    idx, stamps, _ = mv.arrays()
    assert len(costmap(idx, stamps, mv.voxel, (0.0, 0.0), 3.0)["occupied"]) == 0
