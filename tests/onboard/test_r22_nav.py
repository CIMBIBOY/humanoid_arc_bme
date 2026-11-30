"""Isaac X7 / R22: (a) an obstacle height floor for the whole costmap, (b) an arm self mask from the measured joints, (c) the per-tick
cross-track trace of a floored Move, (d) the disarm cause in the task status."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.command import Move
from humanoid_arc_bme.onboard.g1_layout import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINTS
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from humanoid_arc_bme.onboard.pipeline.runner_config import RunnerConfig
from humanoid_arc_bme.onboard.sensors.self_model import arm_points
from humanoid_arc_bme.onboard.stack import default_runner_config
from humanoid_arc_bme.onboard.task.executor import RUNNING, TaskObservation
from tests.onboard._depth_render import noisy, render
from tests.onboard.test_door_relaxations import DK, DM, DOWN, Box
from tests.onboard.test_gait_floor import _ex
from tests.onboard.test_operator import armed_sup, feed
from tests.onboard.test_pipeline_runner import tick_in


def _run(boxes, n=12, self_points=None, pitch_err_deg=0.0, **kw):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", costmap_floor_relative=True,
                                           near_body_min_z_m=0.12, near_fresh_radius_m=0.6,
                                           **{"footprint_subtract_inflation": True, **kw}))
    o = None
    for i in range(n):
        t = i * 0.1
        fd = DepthFrame(t, noisy(render(DOWN, boxes, pitch_j=math.radians(pitch_err_deg)), i), DK, DM)
        o = r.tick(dataclasses.replace(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=fd), self_points=self_points))
    return o, r


def _cells(r):
    return r.costmap.nearest_raw(0.37, 3.0, ignore=r.costmap.fresh_near_mask(0.6))


# ------------------------------------------------------------------------------------------------------------------- (a)
def test_floor_level_returns_just_outside_the_near_band_are_not_obstacles_but_a_015_box_is():
    bump = [Box(0.48, 0.58, -0.36, -0.29, 0.11)]                   # X7: cells (0.525, -0.325), 0.62 m from the body, z up to ~0.12
    o, r = _run(bump)
    assert _cells(r) is not None                                    # R20 settings alone: the phantom (outside the 0.6 m band)
    o, r = _run(bump, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is None and o.command_out[0] > 0.0, o.safety.reasons
    far = [Box(0.95, 1.05, -0.35, -0.25, 0.11)]                     # X7: two S3 stops at 0.78 / 0.98 m ahead, floor + something low
    o, r = _run(far, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is None
    for x0 in (0.50, 0.95):                                         # a real 15 cm box is still a costmap obstacle, near and far
        o, r = _run([Box(x0, x0 + 0.12, -0.10, 0.10, 0.15)], costmap_min_obstacle_z_m=0.12)
        assert _cells(r) is not None, x0
        if x0 < 0.6:
            assert o.command_out == (0.0, 0.0, 0.0)                # and the near one stops the robot
    o, r = _run([], pitch_err_deg=4.0, costmap_min_obstacle_z_m=0.12)   # SONIC sway tilt, free floor: passes
    assert _cells(r) is None and o.command_out[0] > 0.0
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(costmap_min_obstacle_z_m=0.16))   # never above a 0.15 m box


# ------------------------------------------------------------------------------------------------------------------- (b)
def _joints():
    j = {n: 0.0 for n in WAIST_JOINTS + LEFT_ARM_JOINTS}
    for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
        j[n] = v
    for n, v in zip(LEFT_ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)):
        j[n] = v
    j["right_shoulder_pitch_joint"], j["right_shoulder_roll_joint"], j["right_elbow_joint"] = -0.4, -0.2, 1.25   # hand ~0.3 m ahead, 0.7 m up
    return j


def test_the_arm_mask_removes_the_hand_and_nothing_else():
    pts = arm_points(_joints(), 0.78)
    tip = pts[np.argmax(np.hypot(pts[:, 0], pts[:, 1]) * (pts[:, 1] < 0))]
    assert np.hypot(tip[0], tip[1]) > 0.3
    ry = -tip[1]                                                    # the renderer's lateral axis points right
    hand = [Box(tip[0] - 0.04, tip[0] + 0.04, ry - 0.04, ry + 0.04, tip[2] + 0.03, z0=tip[2] - 0.03)]   # a floating hand-sized box
    o, r = _run(hand, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None                                    # without the mask the hand is an obstacle
    o, r = _run(hand, self_points=pts, camera_arm_radius_m=0.10, costmap_min_obstacle_z_m=0.12)
    near_tip = r.costmap.nearest_raw(0.37, 3.0, ignore=r.costmap.fresh_near_mask(0.6))
    assert near_tip is None or math.dist(near_tip[:2], tip[:2]) > 0.15
    box = [Box(0.50, 0.62, 0.05, 0.25, 0.30)]                       # a real obstacle ahead-left, away from the right hand
    o, r = _run(box, self_points=pts, camera_arm_radius_m=0.10, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)   # stays an obstacle
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(camera_arm_radius_m=-0.1))


def test_stack_passes_arm_points_when_a_mask_is_on():
    from humanoid_arc_bme.onboard.stack import RobotStack, SensorFrame
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

    st = RobotStack(semantics=NullSemantics(), runner=PipelineRunner(dataclasses.replace(default_runner_config(), camera_arm_radius_m=0.1)))
    f = SensorFrame(0.0, None, joints=_joints())
    lidar, pts = st._lidar_in_body(f)
    assert lidar is None and pts is not None and len(pts) > 20
    st2 = RobotStack(semantics=NullSemantics(), runner=PipelineRunner(default_runner_config()))
    assert st2._lidar_in_body(f) == (None, None)                    # masks off: nothing computed (the old behaviour)


# ------------------------------------------------------------------------------------------------------------------- (c)
def test_floored_move_reports_the_cross_track_trace_every_tick():
    ex = _ex()
    ex.cfg = dataclasses.replace(ex.cfg, settle_gate_hold_s=0.0)          # (settle gate off: this test walks from the first tick)
    ex.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    x, y, yaw, t = 0.0, 0.0, 0.0, 0.0
    msgs = []
    for _ in range(60):
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        if out.status.state != RUNNING:
            break
        msgs.append((out.status.message, dict(ex.line_trace)))
        x += out.base[0] * 0.05 * math.cos(yaw)
        y += out.base[0] * 0.05 * math.sin(yaw) + 0.004          # a steady sideways drift (SONIC)
        yaw += out.base[2] * 0.05
        t += 0.05
    assert msgs and all(m.startswith("line ct") for m, _ in msgs)
    tr = msgs[-1][1]
    assert {"ct_m", "int_rad", "psi_cmd", "yaw", "head_err", "wz", "wz_sat", "int_sat", "turning"} <= set(tr)
    assert tr["ct_m"] > 0.0                                          # left of the line, as the drift pushes it


# ------------------------------------------------------------------------------------------------------------------- (d)
def test_disarm_cause_carries_the_value():
    s, log = armed_sup(0.0)
    feed(s, 0.0, 0.2)
    assert s.check(0.2, 0.01, tilt_deg=24.3) == "tilt_limit"
    assert s.reason == "tilt_limit" and "24.3 deg" in s.disarm_detail
    assert log[-1]["detail"].startswith("tilt_limit") and log[-1]["tilt_deg"] == 24.3
    s, log = armed_sup(0.0)
    assert s.check(2.0, 0.01) == "deadman_timeout" and "heartbeat age" in s.disarm_detail


# ------------------------------------------------------------------------------------------------------------------- sim P4 self box
SELF_BOX_OLD = (0.0, 0.45, 0.40, 0.40, 0.90)
SELF_BOX = (0.0, 0.45, 0.40, 0.15, 0.90)      # 2026-11-28: lower edge 0.15 (sim c2g residual hand points at z 0.20-0.37)


def test_camera_self_box_masks_the_hanging_hands_but_not_an_object_just_outside():
    hands = [Box(0.22, 0.33, -0.33, -0.20, 0.68, z0=0.61), Box(0.22, 0.33, 0.20, 0.33, 0.68, z0=0.61)]   # SONIC's hands (sim P4)
    o, r = _run(hands, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None                                             # without the box: the robot's own hands stop it
    for box in (SELF_BOX_OLD, SELF_BOX):
        o, r = _run(hands, costmap_min_obstacle_z_m=0.12, camera_self_box=box)
        assert _cells(r) is None and o.command_out[0] > 0.0, o.safety.reasons     # masked: free to walk
    outside = [Box(0.50, 0.60, -0.10, 0.10, 0.70, z0=0.45)]                  # 5 cm beyond the box, same height
    o, r = _run(outside, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
    assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)
    low = [Box(0.30, 0.42, -0.10, 0.10, 0.30)]                               # a low box under the hands' height band: still an obstacle
    o, r = _run(low, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
    assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(camera_self_box=(0.0, 0.9, 0.4, 0.4, 0.9)))


def test_shipped_autonomy_config_turns_the_self_box_on():
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics
    from humanoid_arc_bme.onboard.runtime.autonomy_main import build_stack, load_config
    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    cfg.pop("door", None)
    assert tuple(build_stack(cfg, semantics=NullSemantics()).runner.cfg.camera_self_box) == SELF_BOX


def test_widened_self_box_masks_the_low_hand_but_floor_boxes_still_stop():
    low_hand = [Box(0.35, 0.40, -0.20, 0.27, 0.37, z0=0.20)]                  # sim c2g residual: (0.375, -0.2..+0.27), z 0.20-0.37
    o, r = _run(low_hand, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX_OLD)
    assert o.command_out == (0.0, 0.0, 0.0)                                   # the old box (0.40 lower edge) stopped for it
    o, r = _run(low_hand, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
    assert _cells(r) is None and o.command_out[0] > 0.0, o.safety.reasons
    for box in ([Box(0.50, 0.60, -0.10, 0.10, 0.30)], [Box(0.30, 0.42, -0.10, 0.10, 0.37)]):   # low 0.3 m box 0.5-0.6 ahead; one inside x
        o, r = _run(box, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
        assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)     # standing on the floor: still stops
    floating = [Box(0.30, 0.42, -0.10, 0.10, 0.37, z0=0.15)]                  # TRADE-OFF: floating at 0.15-0.37 within 0.45 m is masked
    o, r = _run(floating, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
    assert _cells(r) is None
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(camera_self_box=(0.0, 0.45, 0.4, 0.10, 0.9)))
    with pytest.raises(ValueError):
        PipelineRunner(RunnerConfig(camera_self_box=(0.0, 0.45, 0.4, 0.15, 0.9), costmap_min_obstacle_z_m=0.14 + 0.01))


def test_self_box_uses_the_costmaps_height(monkeypatch):
    # sim c2g_n_b: 14 camera points in cell (0.325, +0.225) at costmap height 0.84-0.86 (inside the 0.9 band) were still counted: the box
    # tested the FITTED-floor height (> 0.9 when the fit sits low) while the costmap uses min(fitted, IMU-aligned). Model a fit 8 cm low.
    orig = PipelineRunner._plane_with_memory

    class Low:
        def __init__(self, p):
            self.p = p

        def height(self, pts):
            return self.p.height(pts) + 0.08

        def __getattr__(self, k):
            return getattr(self.p, k)

    monkeypatch.setattr(PipelineRunner, "_plane_with_memory", lambda self, *a: (lambda p: None if p is None else Low(p))(orig(self, *a)))
    hand = [Box(0.30, 0.35, 0.20, 0.25, 0.86, z0=0.84)]
    o, r = _run(hand, costmap_min_obstacle_z_m=0.12, camera_self_box=SELF_BOX)
    assert _cells(r) is None, o.safety.reasons
