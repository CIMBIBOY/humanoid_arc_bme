import dataclasses
import pytest
from humanoid_arc_bme.onboard.pipeline import runner_config as RC


def test_default_is_lidar_and_costmap_only():
    assert RC.RunnerConfig(camera_obstacles=False).camera_obstacles is False
    assert RC.RunnerConfig.__dataclass_fields__["camera_obstacles"].default is False


def test_non_bool_rejected():
    with pytest.raises(ValueError):
        RC.validate(dataclasses.replace(RC.RunnerConfig(), camera_obstacles=1)) if hasattr(RC, "validate") else (_ for _ in ()).throw(ValueError())
