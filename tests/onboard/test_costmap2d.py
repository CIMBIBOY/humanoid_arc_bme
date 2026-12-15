"""runtime/costmap2d: occupied and margin cells from voxels, floor found from the data, old cells apart."""
import numpy as np

from humanoid_arc_bme.onboard.runtime.costmap2d import costmap
from humanoid_arc_bme.onboard.runtime.mapview import MapView


def voxels(points, v=0.1):
    return np.unique(np.floor(np.asarray(points) / v).astype(np.int32), axis=0)


def pairs(flat):
    return set(zip(flat[::2], flat[1::2]))


def test_wall_floor_margin_and_age():
    g = np.linspace(-2, 2, 81)
    floor = [(x, y, -0.65) for x in g for y in g]                        # the odom floor is NOT at zero
    wall = [(1.55, y, z) for y in np.linspace(-0.5, 0.5, 21) for z in (-0.35, -0.05, 0.25)]
    high = [(-1.05, 0.05, 1.5)]                                          # above the robot: not an obstacle
    idx = voxels(floor + wall + high)
    t = np.full(len(idx), 100.0)
    c = costmap(idx, t, 0.1, (0.0, 0.0), 110.0)
    occ, margin = pairs(c["occupied"]), pairs(c["margin"])
    assert (15, 0) in occ and -0.75 < c["floor_z"] < -0.55
    assert all(x == 15 for x, _ in occ) and (-11, 0) not in occ
    assert (12, 0) in margin and (11, 0) not in margin and not (occ & margin)
    old = costmap(idx, t, 0.1, (0.0, 0.0), 200.0)
    assert not old["occupied"] and pairs(old["old"]) == occ


def test_window_follows_the_robot_and_empty_map():
    idx = voxels([(20.05, 5.05, 0.55), (20.05, 5.05, 0.65)] + [(x, 5.0, 0.0) for x in np.linspace(19, 21, 60)])
    t = np.zeros(len(idx))
    assert (200, 50) in pairs(costmap(idx, t, 0.1, (20.0, 5.0), 1.0, body_m=0.0)["occupied"])
    assert not costmap(idx, t, 0.1, (0.0, 0.0), 1.0)["occupied"]
    assert not costmap(np.zeros((0, 3), np.int32), np.zeros(0), 0.1, (0, 0), 0.0)["occupied"]
    i, s, p = MapView().arrays()
    assert i.shape == (0, 3) and len(s) == 0 and p is None


def test_lone_voxel_is_no_obstacle_but_a_touching_pair_is():
    floor = [(x, 5.0, 0.0) for x in np.linspace(19, 21, 60)]
    lone = voxels([(20.05, 5.55, 0.5)] + floor)
    pair = voxels([(20.05, 5.55, 0.5), (20.15, 5.55, 0.5)] + floor)
    assert not costmap(lone, np.zeros(len(lone)), 0.1, (20.0, 5.0), 1.0)["occupied"]
    assert (200, 55) in pairs(costmap(pair, np.zeros(len(pair)), 0.1, (20.0, 5.0), 1.0)["occupied"])
