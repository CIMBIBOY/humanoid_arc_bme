"""The shipped autonomy config builds the stack, and the builder wires fakes into a working loop (no hardware)."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics, LocalizerEstimate, Pose, yaw_pose
from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
from humanoid_arc_bme.onboard.runtime.autonomy_main import build_autonomy, build_stack, lidar_pose, load_config
from tests.onboard.test_operator_runtime import make

CONFIG = Path(__file__).resolve().parents[2] / "config" / "autonomy.yaml"
K = Intrinsics(100.0, 100.0, 9.5, 7.5, 20, 16)


class Cam:
    def latest(self):
        return np.zeros((16, 20, 3), np.uint8), DepthFrame(1.0, np.full((16, 20), 1.0, np.float32), K, Pose((0, 0, 1.2)))


class Loc:
    def estimate(self, stamp):
        return LocalizerEstimate(stamp, yaw_pose(0.0, 0.0, 0.0, 0.0), (1e-4,) * 6)


def test_shipped_config_parses_and_has_the_sections_the_builder_reads():
    cfg = load_config(CONFIG)
    for key in ("pelvis_height_m", "camera", "runner", "executor", "gateway", "groot", "detector"):
        assert key in cfg
    assert cfg["runner"]["guard_camera"] == "down" and cfg["gateway"]["host"] == "127.0.0.1"


def test_stack_is_built_with_the_down_camera_profile_and_the_configured_reach():
    st = build_stack(load_config(CONFIG), semantics=NullSemantics(), arm=None)
    assert st.runner.cfg.guard_camera == "down" and st.executor.cfg.reach_x_m == 0.25


def test_lidar_pose_rotates_about_y_by_the_down_pitch():
    p = lidar_pose((0.1, 0.0, 0.5), 60.0)
    assert p.position == (0.1, 0.0, 0.5)
    fwd = p.rotation_matrix() @ np.array([1.0, 0.0, 0.0])
    assert math.isclose(fwd[2], -math.sin(math.radians(60)), abs_tol=1e-9) and fwd[0] > 0      # +x pitched DOWN


def test_builder_wires_fakes_into_a_loop_that_reports_missing_hand_feedback(tmp_path):
    rt, clock, fake = make(tmp_path)
    cfg = load_config(CONFIG)
    cfg.setdefault("runner", {})["camera_obstacles"] = True                   # no lidar fake here: the camera must sense obstacles (see the refusal test below)
    cfg.pop("hands", None)                                                    # no hand feed configured (the robot yaml asks for the DDS one)
    loop = build_autonomy(rt, cfg, camera=Cam(), localizer=Loc(), hands=None, semantics=NullSemantics(), arm=SimpleNamespace())
    rt.tick()
    loop.clock = clock
    assert loop.hub.frame(1.0, rt.state) is not None
    assert loop.hub.frame(1.0, rt.state).joints is None                 # no hand feed: arm tasks will be refused with a reason
    loop.close()


def test_builder_refuses_a_stack_that_nothing_could_stop(tmp_path):
    """audit 2026-11-29: no lidar source AND camera_obstacles false = no obstacle sensor at all -> refuse to build (the shipped yaml has both off until the lidar is mounted)."""
    import pytest
    rt, clock, fake = make(tmp_path)
    cfg = load_config(CONFIG)
    cfg.setdefault("runner", {})["camera_obstacles"] = False
    with pytest.raises(ValueError, match="nothing would sense an obstacle"):
        build_autonomy(rt, cfg, camera=Cam(), localizer=Loc(), hands=None, semantics=NullSemantics(), arm=SimpleNamespace())


def test_detector_disabled_builds_without_weights():
    cfg = load_config(CONFIG)
    assert cfg["detector"]["enabled"] is False                    # the shipped config must start on a robot with no weights
    st = build_stack(cfg, arm=None)
    assert type(st.semantics).__name__ == "NullSemantics"
    cfg["detector"]["enabled"] = True
    cfg["detector"]["model"] = "/nonexistent/yolo.onnx"      # independent of whether ~/g1_models has the real weights
    import pytest

    with pytest.raises(Exception):                                # enabled with a missing model file fails loudly, not silently
        build_stack(cfg, arm=None)


def test_lidar_extrinsic_turns_the_upside_down_lidar_into_a_level_body_frame():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import lidar_section_pose

    cfg = load_config(CONFIG)
    p = lidar_section_pose(cfg["lidar"], cfg["pelvis_height_m"])      # mount: sensor_mounts (the robot entry: roll 180, pitch 2.3)
    w, x, y, z = p.quat
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    mul = lambda v: [sum(R[i][j] * v[j] for j in range(3)) for i in range(3)]
    fwd = mul([1, 0, 0])                            # the lidar's forward axis is +x (2026-12-02 correction: -y was 90 deg off)
    assert fwd[0] > 0.99 and abs(fwd[1]) < 1e-6
    assert abs(p.position[2] + mul([0, 0, 1.23])[2]) < 0.05    # the floor, 1.23 m along +z_lidar, lands at body z ~ 0


def test_build_sensors_is_lidar_and_localizer_only():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_sensors

    lid, loc = object(), object()
    s = build_sensors(load_config(CONFIG), lidar=lid, localizer=loc)
    assert s.hub.lidar is lid and s.hub.localizer is loc and not hasattr(s.hub, "camera")
    s.close()
