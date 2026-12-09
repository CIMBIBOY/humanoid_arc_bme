"""runtime/footprint_wiring + the CLEAR MEMORY control: the guard reads the runtime's state, DLIO pose and a depth source; failures are explicit."""
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import MOTOR_JOINTS
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.runtime.footprint_wiring import STATE_MAX_AGE_S, build_footprint_worker, footprint_config


class Frame:
    def __init__(self, points, stamp):
        self.points, self.stamp = np.asarray(points, float).reshape(-1, 3), stamp


class Lidar:
    def __init__(self, pts):
        self.pts = pts

    def latest(self):
        return Frame(self.pts, time.monotonic())


class Localizer:
    def __init__(self, healthy=True):
        self.healthy = healthy

    def estimate(self, now):
        return SimpleNamespace(pose=Pose((1.0, 2.0, 0.8), (1.0, 0.0, 0.0, 0.0)), healthy=self.healthy, stamp=now, variance=(0.0,))


def floor(n=20000):
    r = np.random.default_rng(1)
    return np.c_[r.uniform(0.3, 3, n), r.uniform(-1.5, 1.5, n), r.normal(0, 0.005, n)]


def rt_with_state(age=0.01):
    st = SimpleNamespace(joint_names=MOTOR_JOINTS, joint_pos=tuple(0.0 for _ in MOTOR_JOINTS),
                         imu=SimpleNamespace(quat=(1.0, 0.0, 0.0, 0.0)), stamp=time.monotonic())
    return SimpleNamespace(state=st, state_age=age)


def cfg(**fp):
    return {"obstacle": {"source": "footprint", "footprint": {"require_depth": False, "memory": False, **fp}}}


def test_lidar_only_guard_reads_the_runtime_state_and_clears_memory_hook():
    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=None))
    worker, closers = build_footprint_worker(rt_with_state(), src, cfg())
    try:
        worker.step()
        assert worker(1) is not None and math.isinf(worker(1))          # a clear floor: nothing in range
        worker.clear_memory()
    finally:
        for c in reversed(closers):
            c()


def test_stale_state_gives_no_reading_fail_closed():
    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=None))
    worker, closers = build_footprint_worker(rt_with_state(age=STATE_MAX_AGE_S + 0.1), src, cfg())
    try:
        worker.step()
        assert worker(1) is None                                         # joints / attitude unusable: the stage stops the robot
    finally:
        for c in reversed(closers):
            c()


def test_memory_without_localizer_is_refused_and_unknown_keys_are_refused():
    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=None))
    with pytest.raises(RuntimeError, match="localizer"):
        build_footprint_worker(rt_with_state(), src, cfg(memory=True))
    with pytest.raises(ValueError, match="unknown"):
        footprint_config({"half_widht": 0.3})
    with pytest.raises(RuntimeError, match="lidar"):
        build_footprint_worker(rt_with_state(), SimpleNamespace(hub=SimpleNamespace(lidar=None, localizer=None)), cfg())


def test_depth_camera_busy_stops_the_start_with_the_reason(monkeypatch):
    import humanoid_arc_bme.onboard.sensors.realsense as rs

    def busy(*a, **k):
        raise RuntimeError("Device or resource busy")
    monkeypatch.setattr(rs, "RealSenseSource", busy)
    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=None))
    c = {"pelvis_height_m": 0.78, "camera": {"mount_torso_xyz": [0.05, 0.0, 0.47], "pitch_down_deg": 47.6},
         "obstacle": {"footprint": {"require_depth": True, "memory": False}}}
    with pytest.raises(RuntimeError, match="does not stop other programs"):
        build_footprint_worker(rt_with_state(), src, c)


def test_pose_fn_uses_dlio_only_when_healthy():
    src = SimpleNamespace(hub=SimpleNamespace(lidar=Lidar(floor()), localizer=Localizer(True)))
    worker, closers = build_footprint_worker(rt_with_state(), src, cfg(memory=True))
    try:
        worker.step()
        assert worker.guard.pose_fn() == (1.0, 2.0, pytest.approx(0.0))
        src.hub.localizer.healthy = False
        assert worker.guard.pose_fn() is None
    finally:
        for c in reversed(closers):
            c()


def test_clear_obstacle_memory_needs_the_phrase_and_a_standing_robot():
    from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime
    calls = []
    obstacle = SimpleNamespace(clear_memory=lambda: calls.append(1) or {})
    sup = SimpleNamespace(armed=True, target=(0.0, 0.0, 0.0), ramp=SimpleNamespace(value=(0.0, 0.0, 0.0)), held=False, _need_neutral=False)
    rt = SimpleNamespace(sup=sup, obstacle=obstacle, last_cmd=(0.0, 0.0, 0.0), _locked=lambda: _Ctx(), _safe_log=lambda *a, **k: None)
    f = OperatorRuntime.clear_obstacle_memory
    with pytest.raises(ValueError):
        f(rt, "clear memory")
    assert f(rt, "CLEAR MEMORY")["cleared"] and calls == [1] and sup._need_neutral
    sup.held = True
    with pytest.raises(PermissionError):
        f(rt, "CLEAR MEMORY")
    assert calls == [1]


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
