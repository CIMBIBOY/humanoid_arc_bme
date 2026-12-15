"""The costmap shows no obstacle inside the robot's own body (a red box around the robot, 2026-12-15)."""
import numpy as np

from humanoid_arc_bme.onboard.runtime.costmap2d import costmap


def world(extra):
    floor = [(i, j, 0) for i in range(-30, 30) for j in range(-30, 30)]
    return np.array(floor + extra, dtype=np.int32)


def test_own_body_cells_are_not_obstacles_but_a_wall_is():
    body = [(1, 0, 3), (0, 1, 3), (-2, 0, 4)]                       # 0.1-0.2 m from the robot, 0.3-0.5 m above the floor
    wall = [(10, j, 3) for j in range(-3, 4)]                        # 1 m ahead
    idx = world(body + wall)
    now = 100.0
    out = costmap(idx, np.full(len(idx), now), 0.1, (0.05, 0.05), now)
    occ = set(zip(out["occupied"][0::2], out["occupied"][1::2]))
    assert (10, 0) in occ and (1, 0) not in occ and (0, 1) not in occ and (-2, 0) not in occ
    off = costmap(idx, np.full(len(idx), now), 0.1, (0.05, 0.05), now, body_m=0.0)
    assert (1, 0) in set(zip(off["occupied"][0::2], off["occupied"][1::2]))
