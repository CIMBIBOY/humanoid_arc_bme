"""2026-12-14 robot update: the shipped config carries the user's decisions (footprint costmap, 90 C motor temperature gate)."""
from pathlib import Path

import yaml

from humanoid_arc_bme.onboard.runtime.operator_runtime import RuntimeConfig

REPO = Path(__file__).resolve().parents[2]


def test_costmap_corridor_is_footprint_in_every_shipped_runner_section():
    for name in ("autonomy.yaml", "autonomy_footprint.yaml", "autonomy_lidar.yaml"):
        cfg = yaml.safe_load((REPO / "config" / name).read_text())
        assert cfg["runner"]["costmap_corridor"] == "footprint", name


def test_motor_temp_gate_is_90_in_the_shipped_runtime_config():
    d = yaml.safe_load((REPO / "config" / "robot_runtime.yaml").read_text())
    assert RuntimeConfig.from_dict(d).motor_temp_max_c == 90.0
