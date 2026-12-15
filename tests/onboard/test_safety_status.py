"""RobotStack.safety_status: the page's and the video's answer to "is the obstacle guard armed, on which sensors". The guard is armed while
walking, off only while grabbing (executor.grabbing()), and a guard that stops is still armed."""
from __future__ import annotations

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame
from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
from humanoid_arc_bme.onboard.stack import RobotStack, SensorFrame
from tests.onboard._depth_render import render
from tests.onboard.test_door_relaxations import DK, DM, DOWN


def _frame(t, lidar=False, depth=True):
    fd = DepthFrame(t, render(DOWN), DK, DM) if depth else None
    return SensorFrame(t, fd, lidar=LidarFrame(t, np.zeros((0, 3))) if lidar else None)


def _stack():
    return RobotStack(semantics=NullSemantics())


def test_not_started_before_the_first_tick():
    st = _stack().safety_status()
    assert st["armed"] is False and st["label"] == "NOT STARTED"


def test_camera_only_and_lidar_plus_camera_are_named():
    s = _stack()
    s.step(_frame(1.0), 0.05)
    st = s.safety_status(1.0)
    assert st["armed"] and st["label"] == "ARMED (camera only, no lidar)" and st["sources"] == ["camera"] and st["mode"] == "walk"
    s.step(_frame(1.1, lidar=True), 0.05)
    assert s.safety_status(1.1)["label"] == "ARMED (lidar+camera)"


def test_a_silent_sensor_is_not_counted_and_no_sensor_is_still_armed():
    s = _stack()
    s.step(_frame(1.0, lidar=True), 0.05)
    assert s.safety_status(1.0)["label"] == "ARMED (lidar+camera)"
    assert s.safety_status(3.0)["label"] == "NO SENSOR (stops)"         # 2 s without a frame of either: armed, and the guard fails closed
    assert s.safety_status(3.0)["armed"] is True


def test_grab_switches_off_and_walk_switches_on(monkeypatch):
    s = _stack()
    s.step(_frame(1.0), 0.05)
    monkeypatch.setattr(s.executor, "grabbing", lambda: True)
    monkeypatch.setattr(s.executor, "busy", lambda: True)
    monkeypatch.setattr(s.executor, "_phase", "grasp_obj", raising=False)
    s.step(_frame(1.1), 0.05)                                         # the early grasp_obj branch: no guard runs
    st = s.safety_status(1.1)
    assert st["armed"] is False and st["label"] == "OFF (grab)" and st["mode"] == "grab"
    monkeypatch.undo()
    s.step(_frame(1.2), 0.05)
    assert s.safety_status(1.2)["armed"] is True and s.safety_status(1.2)["mode"] == "walk"
