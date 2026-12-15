"""The footprint guard in its own process: same answers as in-process, and every failure means None (stop)."""
import math
import time

import numpy as np
import pytest

from humanoid_arc_bme.onboard.runtime.footprint_wiring import build_footprint_worker
from test_footprint_wiring import Lidar, cfg, floor, rt_with_state


def wait(fn, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v is not None:
            return v
        time.sleep(0.05)
    return None


def start(points, rt=None, **fp):
    from types import SimpleNamespace

    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(points), localizer=None))
    return build_footprint_worker(rt or rt_with_state(), src, cfg(**fp), separate_process=True)


def no_camera(_cfg):
    raise RuntimeError("No device connected")


def test_reads_clears_views_and_stops_when_the_child_dies():
    box = np.c_[np.full(200, 1.5), np.linspace(-0.1, 0.1, 200), np.full(200, 0.5)]
    worker, closers = start(np.vstack([floor(), box]))
    try:
        d = wait(lambda: worker(1))
        assert d is not None and 1.2 < d < 1.6, (d, worker.why(1))
        view = wait(lambda: (lambda v: v if v.get("points") else None)(worker.view3d(2000)))
        assert view and view["fwd"]["used"]
        worker.clear_memory()
        assert worker(1) is None                                   # void at once
        assert wait(lambda: worker(1)) is not None
        worker._proc.kill()
        worker._proc.join(5)
        assert worker(1) is None and "died" in worker.why(1)
    finally:
        for c in reversed(closers):
            c()


def test_clear_floor_is_infinite_and_stale_joints_stop():
    rt = rt_with_state()
    worker, closers = start(floor(), rt=rt)
    try:
        assert math.isinf(wait(lambda: worker(1)))
        rt.state_age = 5.0
        time.sleep(0.8)
        assert worker(1) is None and worker.why(1).startswith("no joint state")
    finally:
        for c in reversed(closers):
            c()
    assert not worker._proc.is_alive()


def test_a_camera_that_cannot_open_refuses_to_start():
    from types import SimpleNamespace

    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=None))
    with pytest.raises(RuntimeError, match="No device connected"):
        build_footprint_worker(rt_with_state(), src, cfg(require_depth=True), separate_process=True, camera_factory=no_camera)


def test_closing_the_depth_reader_waits_for_a_read_in_progress():
    import threading

    from humanoid_arc_bme.onboard.nav.footprint_guard import DepthPoints

    reading, done = threading.Event(), threading.Event()

    class Slow:
        def latest(self):
            reading.set()
            time.sleep(0.5)
            done.set()
            return None

    d = DepthPoints(Slow())
    assert reading.wait(2)
    d.close()
    assert done.is_set() and not d._thread.is_alive()


def test_body_cells_and_the_arc_distance_work_with_xyz_cells():
    """Regression 2026-12-15: body_cells reshaped the (N, 3) cells to (-1, 2): an odd count stopped the guard ("cannot reshape array of size 5223")."""
    from humanoid_arc_bme.onboard.nav.footprint_guard import FootprintGuard

    g = FootprintGuard.__new__(FootprintGuard)
    for n in (0, 1, 5, 7, 1741, 2000):
        g._cells = np.c_[np.linspace(0.4, 2.0, n), np.zeros(n), np.full(n, 0.5)] if n else np.zeros((0, 3))
        cells = g.body_cells()
        assert len(cells) == min(n, 1500) and (n == 0 or len(cells[0]) == 2)
    box = np.c_[np.full(201, 1.5), np.linspace(-0.1, 0.1, 201), np.full(201, 0.5)]
    worker, closers = start(np.vstack([floor(), box]))
    try:
        assert wait(lambda: worker(1)) is not None, worker.why(1)
        a = wait(lambda: worker.arc_distance(0.4, 0.0, [0.0]))
        assert a is not None and 1.2 < a < 1.6 and worker.error is None
    finally:
        for c in closers:
            c()
