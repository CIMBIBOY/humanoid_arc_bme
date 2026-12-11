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
