"""The map in its own process answers like the in-process one, and failures reach the caller as ValueError."""
import time

import numpy as np
import pytest

from humanoid_arc_bme.onboard.runtime.map_process import RemoteMapView
from humanoid_arc_bme.onboard.runtime.mapview import MapView
from humanoid_arc_bme.onboard.runtime.planner2d import plan
from humanoid_arc_bme.onboard.pipeline import interfaces as T


def _floor_scan():
    x, y = np.meshgrid(np.arange(-4, 4, 0.05), np.arange(-4, 4, 0.05))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -1.2)])


def test_same_map_same_route_and_errors_come_back():
    pose = T.Pose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    local, remote = MapView(keep_s=60.0), RemoteMapView(keep_s=60.0)
    try:
        for v in (local, remote):
            v.update_pose(pose, time.monotonic())
            v.add_scan(pose, _floor_scan(), time.monotonic())
        a, b = local.arrays()[0], remote.arrays()[0]
        assert sorted(map(tuple, a.tolist())) == sorted(map(tuple, b.tolist()))
        assert "occupied" in remote.costmap() and remote.snapshot()["voxel"] == remote.voxel
        idx, stamps, _ = local.arrays()
        want = plan(idx, local.voxel, (0.0, 0.0), (2.0, 0.0), stamps=stamps, now=time.monotonic(), partial=True)
        got = remote.plan((0.0, 0.0), (2.0, 0.0), partial=True)
        assert list(got) == list(want) and got.partial == want.partial
        assert remote.route_clear([(0.0, 0.0), (2.0, 0.0)]) is True
        with pytest.raises(ValueError, match="closer than"):
            remote.plan((0.0, 0.0), (0.1, 0.0))
        remote.clear()
        assert len(remote.arrays()[0]) == 0
    finally:
        remote.close()
    with pytest.raises(ValueError, match="gone"):
        remote.arrays()
