"""Asset paths (robots/assets.py). No Isaac Sim needed."""

import os
import subprocess
import sys

from humanoid_arc_bme.robots import assets


def test_ik_urdf_ships_with_package():
    assert assets.G1_IK_URDF.is_file()
    assert "right_wrist_yaw_link" in assets.G1_IK_URDF.read_text()


def test_asset_root_override():
    code = "from humanoid_arc_bme.robots import assets; print(assets.G1_29DOF_USD)"
    env = {**os.environ, "HUMANOID_ARC_ASSETS": "/opt/somewhere"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "/opt/somewhere/G1_29dof/g1.usd"
