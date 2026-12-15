"""A sensor rig without lidar (Isaac Sim 5.x has no RTX lidar) is a camera-only robot: the session builds the stack with the camera as the obstacle
sensor and no lidar source, instead of refusing to build ("nothing would sense an obstacle"). Fakes for the simulator, the robot and the rig."""
from __future__ import annotations

import importlib.util

from humanoid_arc_bme.isaac import sensors as SE
from humanoid_arc_bme.isaac.session import DeployTransport, RobotSession
from humanoid_arc_bme.onboard.pipeline.stubs import GroundTruthSemantics
from humanoid_arc_bme.onboard.sensors import mounts as MT


class _Sim:
    t, state = 0.0, None

    def every(self, *_):
        pass


class _Rig:
    lidar = None


class _Robot:
    def truth(self):
        return {"pos": (0.0, 0.0, 0.78), "yaw": 0.0}


def test_session_without_lidar_uses_the_camera_as_obstacle_sensor(tmp_path):
    s = RobotSession(_Sim(), _Robot(), _Rig(), DeployTransport(None, lambda: 0.0), str(tmp_path), MT.load_mounts(),
                     GroundTruthSemantics(lambda *_: (None, {})))
    assert s.cfg["lidar"]["enabled"] is False and s.cfg["runner"]["camera_obstacles"] is True
    assert s.stack.runner.cfg.camera_obstacles is True


def test_supervised_session_reports_grab_and_walk_to_the_supervisor(tmp_path):
    """The behaviour endpoint becomes the autonomy config's `behaviour` key, the same path as on the robot (autonomy_main.build_stack)."""
    from humanoid_arc_bme.behaviour.client import SubModeReporter
    s = RobotSession(_Sim(), _Robot(), _Rig(), DeployTransport(None, lambda: 0.0), str(tmp_path), MT.load_mounts(),
                     GroundTruthSemantics(lambda *_: (None, {})), behaviour_endpoint="tcp://127.0.0.1:5999")
    assert s.cfg["behaviour"] == {"endpoint": "tcp://127.0.0.1:5999"} and isinstance(s.stack.behaviour, SubModeReporter)
    plain = RobotSession(_Sim(), _Robot(), _Rig(), DeployTransport(None, lambda: 0.0), str(tmp_path), MT.load_mounts(),
                         GroundTruthSemantics(lambda *_: (None, {})))
    assert plain.stack.behaviour is None


def test_rtx_lidar_detection_follows_the_installed_extension(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert SE.rtx_lidar_available() is True
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert SE.rtx_lidar_available() is False

    def missing(name):
        raise ModuleNotFoundError(name)
    monkeypatch.setattr(importlib.util, "find_spec", missing)
    assert SE.rtx_lidar_available() is False
