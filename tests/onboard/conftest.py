"""Most onboard pipeline tests exercise the camera+lidar fusion. RunnerConfig.camera_obstacles now defaults to False (lidar + cost map only,
operator decision 2026-11-28), so these tests construct the config with camera_obstacles=True unless a test passes it explicitly.
tests/onboard/test_camera_obstacles_default.py covers the new default."""
import pytest

import humanoid_arc_bme.onboard.pipeline.runner_config as RC


@pytest.fixture(autouse=True)
def _camera_fusion_on_by_default(monkeypatch):
    orig = RC.RunnerConfig.__init__

    def init(self, *a, **kw):
        if len(a) == 0:
            kw.setdefault("camera_obstacles", True)
        orig(self, *a, **kw)
    monkeypatch.setattr(RC.RunnerConfig, "__init__", init)
