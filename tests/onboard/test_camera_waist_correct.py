"""2026-11-28 sim diagnosis: the depth camera is rigid with the torso, roll/pitch come from the pelvis IMU, cam_to_body is for the waist at
zero -> a leaning torso tilts the fitted floor (up to 18.8 deg, ground_not_ok flapping). RobotStack._camera_in_body applies the measured waist
to the camera pose (same maths as self_model.waist_correct). Missing / stale / bad joints fail closed; the flags work."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import WAIST_JOINTS
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.perception.ground import fit_ground, gravity_align
from humanoid_arc_bme.onboard.pipeline.perception.sensing import depth_to_points
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from humanoid_arc_bme.onboard.pipeline.runner_config import RunnerConfig
from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
from humanoid_arc_bme.onboard.sensors.self_model import waist_correct
from humanoid_arc_bme.onboard.stack import SensorFrame, RobotStack, default_runner_config
from tests.onboard._depth_render import render
from tests.onboard.test_door_relaxations import DK, DM, DOWN
from tests.onboard.test_pipeline_runner import tick_in

LEAN = math.radians(15.0)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _stack(**kw):
    return RobotStack(semantics=NullSemantics(), runner=PipelineRunner(dataclasses.replace(default_runner_config(), **kw)))


def _frame(lean=LEAN, joints="lean", stamp=1.0, jstamp=None, level_imu=True):
    """A flat floor seen by a camera on a torso leaning forward by `lean` (pelvis level: roll = pitch = 0 from the IMU)."""
    d = render(DOWN, body_rot=_ry(lean))
    fd = DepthFrame(stamp, d, DK, DM)
    j = {n: 0.0 for n in WAIST_JOINTS}
    j["waist_pitch_joint"] = lean
    if joints != "lean":
        j = joints
    return SensorFrame(stamp, fd, joints=j, joints_stamp=jstamp)


def _tilt(fd):
    pts = gravity_align(depth_to_points(fd, max_range=6.0, stride=2), 0.0, 0.0)
    g = fit_ground(pts, max_tilt_deg=60.0, max_plane_offset=10.0)
    assert g is not None
    return g.tilt_deg


def test_torso_lean_15deg_corrected_floor_is_level_uncorrected_is_not():
    f = _frame()
    raw = _tilt(f.down_depth)
    fixed = _tilt(_stack()._camera_in_body(f))
    assert raw > 12.0, raw                       # the bug: the floor reads tilted by about the lean
    assert fixed < 1.0, fixed                    # corrected: level


def test_camera_pose_matches_waist_correct_on_points():
    f = _frame(lean=0.2)
    fd = _stack()._camera_in_body(f)
    ref = waist_correct(depth_to_points(f.down_depth, stride=4), [f.joints[n] for n in WAIST_JOINTS], 0.78)
    assert np.allclose(depth_to_points(fd, stride=4), ref, atol=1e-4)


def test_waist_flags_off_and_zero_waist_leave_the_frame_alone():
    f = _frame()
    assert _stack(camera_waist_correct=False)._camera_in_body(f) is f.down_depth
    assert _stack(camera_waist_correct=False)._camera_in_body(dataclasses.replace(f, joints=None)) is f.down_depth   # off: joints not needed
    f0 = _frame(lean=0.0)
    assert _stack()._camera_in_body(f0) is f0.down_depth                      # zero waist: unchanged
    assert RunnerConfig().camera_waist_correct is True and RunnerConfig().lidar_waist_correct is True
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(camera_waist_correct=1))


def test_lidar_waist_flag_works():
    from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame

    pts = np.array([[1.0, 0.0, 0.5], [2.0, 0.3, 0.2]])
    base = _frame()
    f = dataclasses.replace(base, lidar=LidarFrame(1.0, pts, 0))
    on, _ = _stack(lidar_waist_correct=True)._lidar_in_body(f)
    off, _ = _stack(lidar_waist_correct=False)._lidar_in_body(f)
    assert np.allclose(off.points, pts) and not np.allclose(on.points, pts)


@pytest.mark.parametrize("bad", ["none", "no_waist", "nan", "stale", "future"])
def test_missing_or_bad_joint_state_fails_closed(bad):
    j = {n: 0.0 for n in WAIST_JOINTS}
    kw = {"none": dict(joints=None), "no_waist": dict(joints={"left_elbow_joint": 0.0}),
          "nan": dict(joints={**j, "waist_pitch_joint": float("nan")}), "stale": dict(jstamp=0.5), "future": dict(jstamp=1.5)}[bad]
    f = _frame(**kw)
    st = _stack()
    assert st._camera_in_body(f) is None                                      # no correction invented, no raw frame passed on
    out = st.runner.tick(tick_in(1.0, None, down=st._camera_in_body(f), cmd=(0.2, 0.0, 0.0)))
    assert out.command_out == (0.0, 0.0, 0.0) and "no_down_depth" in out.safety.reasons
    assert out.safety.level == "stop"


def test_fresh_joint_stamp_is_accepted():
    f = _frame(jstamp=0.9)
    assert _stack()._camera_in_body(f) is not None


def test_step_never_raises_and_stops_without_joints():
    st = _stack()
    out = st.step(_frame(joints=None), 0.1)
    assert out.base == (0.0, 0.0, 0.0) and out.safety == "stop"


def test_runner_ground_ok_with_lean_only_when_corrected():
    """End to end through the runner's floor gate: 15 deg torso lean, level pelvis."""
    def run(depth_fn):
        r = PipelineRunner(dataclasses.replace(default_runner_config(), max_depth_age_s=1.0))
        st = RobotStack(semantics=NullSemantics(), runner=r)
        o = None
        for i in range(8):
            f = dataclasses.replace(_frame(stamp=i * 0.1), stamp=i * 0.1)
            f = dataclasses.replace(f, down_depth=dataclasses.replace(f.down_depth, stamp=i * 0.1))
            o = r.tick(tick_in(i * 0.1, None, down=depth_fn(st, f), cmd=(0.2, 0.0, 0.0)))
        return o

    assert "ground_not_ok" in run(lambda st, f: f.down_depth).safety.reasons
    assert "ground_not_ok" not in run(lambda st, f: st._camera_in_body(f)).safety.reasons
