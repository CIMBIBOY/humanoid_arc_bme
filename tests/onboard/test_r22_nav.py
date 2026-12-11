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
from humanoid_arc_bme.onboard.sensors.own_body import OwnBody
from humanoid_arc_bme.onboard.stack import default_runner_config
from humanoid_arc_bme.onboard.task.executor import RUNNING, TaskObservation
from tests.onboard._depth_render import noisy, render
from tests.onboard.test_door_relaxations import DK, DM, DOWN, Box
from tests.onboard.test_gait_floor import _ex
from tests.onboard.test_operator import armed_sup, feed
from tests.onboard.test_pipeline_runner import tick_in


def _run(boxes, n=12, self_body=None, pitch_err_deg=0.0, **kw):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", costmap_floor_relative=True,
                                           near_body_min_z_m=0.12, near_fresh_radius_m=0.6,
                                           **{"footprint_subtract_inflation": True, **kw}))
    o = None
    for i in range(n):
        t = i * 0.1
        fd = DepthFrame(t, noisy(render(DOWN, boxes, pitch_j=math.radians(pitch_err_deg)), i), DK, DM)
        o = r.tick(dataclasses.replace(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=fd), self_body=self_body))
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


def _own_body():
    """The own-body shapes of the robot standing in _joints() (and the right tool point)."""
    body = OwnBody()
    t = body.tracker()
    t.update(_joints(), 0.78, 0.0)
    return t.update(_joints(), 0.78, 0.1), body.capsules(_joints(), 0.78)[4]["right"]


def test_the_own_body_mask_removes_the_hand_and_nothing_else():
    shapes, tip = _own_body()
    assert np.hypot(tip[0], tip[1]) > 0.3
    ry = -tip[1]                                                    # the renderer's lateral axis points right
    hand = [Box(tip[0] - 0.04, tip[0] + 0.04, ry - 0.04, ry + 0.04, tip[2] + 0.03, z0=tip[2] - 0.03)]   # a floating hand-sized box
    o, r = _run(hand, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None                                    # without the mask the hand is an obstacle
    o, r = _run(hand, self_body=shapes, costmap_min_obstacle_z_m=0.12)
    near_tip = r.costmap.nearest_raw(0.37, 3.0, ignore=r.costmap.fresh_near_mask(0.6))
    assert near_tip is None or math.dist(near_tip[:2], tip[:2]) > 0.15
    box = [Box(0.50, 0.62, 0.05, 0.25, 0.30)]                       # a real obstacle ahead-left, away from the right hand
    o, r = _run(box, self_body=shapes, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)   # stays an obstacle


def test_stack_passes_the_own_body_when_it_has_joints():
    from humanoid_arc_bme.onboard.stack import RobotStack, SensorFrame
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

    st = RobotStack(semantics=NullSemantics(), runner=PipelineRunner(default_runner_config()))
    f = SensorFrame(0.0, None, joints=_joints())
    lidar, body = st._lidar_in_body(f)
    assert lidar is None and body is not None and len(body.r) > 40
    assert st._lidar_in_body(SensorFrame(0.0, None)) == (None, None)    # no joints: nothing computed, nothing masked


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


# ------------------------------------------------------------------------------------------------------------------- sim P4 hanging hands
def _sonic_hanging():
    """SONIC's default arms: they hang forward, the hands 0.3-0.4 m from the body axis (sim P4 / c2g: 7 of 10 trials stopped on them)."""
    j = {n: 0.0 for n in WAIST_JOINTS}
    for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
        j[n] = v
    for n, v in zip(LEFT_ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)):
        j[n] = v
    return j


def test_sonics_hanging_hands_are_masked_by_the_model_but_a_box_just_beside_them_still_stops():
    body, joints = OwnBody(), _sonic_hanging()
    t = body.tracker()
    t.update(joints, 0.78, 0.0)
    shapes = t.update(joints, 0.78, 0.1)
    tools = body.capsules(joints, 0.78)[4]
    hands = [Box(p[0] - 0.05, p[0] + 0.05, -p[1] - 0.05, -p[1] + 0.05, p[2] + 0.05, z0=p[2] - 0.05) for p in tools.values()]   # renderer: y to the right
    o, r = _run(hands, costmap_min_obstacle_z_m=0.12)
    assert _cells(r) is not None                                             # without the model: the robot's own hands stop it
    o, r = _run(hands, costmap_min_obstacle_z_m=0.12, self_body=shapes)
    assert _cells(r) is None and o.command_out[0] > 0.0, o.safety.reasons    # masked: free to walk
    for box in ([Box(0.50, 0.60, -0.10, 0.10, 0.70, z0=0.45)], [Box(0.50, 0.60, -0.10, 0.10, 0.30)], [Box(0.30, 0.42, -0.10, 0.10, 0.37)]):
        o, r = _run(box, costmap_min_obstacle_z_m=0.12, self_body=shapes)    # a floating box 0.5 m ahead, a low box, a box between the hands
        assert _cells(r) is not None and o.command_out == (0.0, 0.0, 0.0)
