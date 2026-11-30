"""Isaac R27 (SONIC click-to-go: Route 'turn' sat at [0, 0, 0] for 20 s) and R28 (arm preflight 'upright' right after a teleport)."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from humanoid_arc_bme.onboard.command import Route
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from humanoid_arc_bme.onboard.stack import default_runner_config
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, ExecutorConfig, TaskExecutor, TaskObservation
from tests.onboard._depth_render import noisy, render
from tests.onboard.test_door_relaxations import DK, DM, DOWN
from tests.onboard.test_gait_floor import DOOR, GLOBAL
from tests.onboard.test_operator_runtime import make, run
from tests.onboard.test_pipeline_runner import tick_in
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner


def _ex(**kw):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, **kw), door=DoorRunner(None, GLOBAL, profile_limits=DOOR))


def test_route_turn_commands_a_real_yaw_rate_under_the_gait_floor():
    ex = _ex(min_turn_wz=0.25)
    st = ex.submit(Route(((0.0, 2.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert st.state == RUNNING and ex.status.phase == "turn"
    yaw, t, wzs = 0.0, 0.0, []
    for _ in range(200):
        out = ex.tick(TaskObservation(t, (0.0, 0.0, yaw)), 0.05)
        if ex.status.phase != "turn":
            break
        wzs.append(out.base[2])
        yaw += out.base[2] * 0.05
        t += 0.05
    assert wzs and min(abs(w) for w in wzs) >= 0.25 - 1e-9 and max(abs(w) for w in wzs) <= 0.3 + 1e-9
    assert ex.status.phase == "go" and abs(yaw - math.pi / 2) < 0.1
    old = _ex()                                                         # min_turn_wz 0: the old law (k_yaw err, 0.05 floor) unchanged
    old.submit(Route(((0.0, 2.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, math.pi / 2 - 0.1)))
    assert abs(old.tick(TaskObservation(0.0, (0.0, 0.0, math.pi / 2 - 0.1)), 0.05).base[2]) < 0.2


def test_no_motion_watchdog_fails_with_the_reason_from_the_localizer_pose():
    ex = _ex(min_turn_wz=0.25)
    ex.submit(Route(((0.0, 2.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    ex.last_guard_out = (0.0, 0.0, 0.0)                                 # what the guard sent (R27: zero)
    rng = np.random.default_rng(0)
    t, out = 0.0, None
    while t < 10.0:
        n = rng.normal(0.0, 0.005, 3)                                   # 5 mm / 0.3 deg localizer noise: not motion
        out = ex.tick(TaskObservation(t, (n[0], n[1], n[2] * 0.6)), 0.05)
        if out.status.state != RUNNING:
            break
        t += 0.05
    assert out.status.state == FAILED and out.status.message.startswith("no motion"), out.status.message
    assert 6.0 <= t <= 6.5 and "guard sent (+0.00, +0.00, +0.00)" in out.status.message
    ex = _ex(min_turn_wz=0.25)                                          # turning for real: no watchdog
    ex.submit(Route(((0.0, 2.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    yaw, t = 0.0, 0.0
    for _ in range(200):
        out = ex.tick(TaskObservation(t, (0.0, 0.0, yaw)), 0.05)
        yaw += out.base[2] * 0.05
        t += 0.05
    assert out.status.state != FAILED or not out.status.message.startswith("no motion")


def test_a_zero_speed_cap_no_longer_zeroes_a_pure_turn_in_free_space():
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint"))
    for i in range(5):
        t = i * 0.1
        r.tick(tick_in(t, None, cmd=(0.0, 0.0, 0.3), down=DepthFrame(t, noisy(render(DOWN, []), i), DK, DM)))
    turned = r._limit((0.0, 0.0, 0.3), 0.0)
    assert turned[0] == 0.0 and turned[1] == 0.0 and 0.0 < turned[2] <= r.cfg.turn_wz + 1e-9
    assert r._limit((0.3, 0.0, 0.3), 0.0) == (0.0, 0.0, 0.0)            # translating into a zero cap: still all zero
    assert r._limit((0.0, 0.0, 0.3), float("nan")) == (0.0, 0.0, 0.0)  # invalid cap: fail closed


def test_preflight_upright_waits_for_the_robot_to_settle(tmp_path):
    rt, clock, fake = make(tmp_path)
    tilt = {"v": 30.0}
    rt._tilt = lambda: tilt["v"]
    run(rt, clock, 0.3)
    up = [c for c in rt.preflight() if c.name == "upright"][0]
    assert up.status == "fail" and "pelvis tilt 30.0" in up.detail
    tilt["v"] = 2.0
    run(rt, clock, 0.2)
    up = [c for c in rt.preflight() if c.name == "upright"][0]
    assert up.status == "fail" and up.detail.startswith("settling")      # upright now, not yet for 0.5 s: wait, and say so
    run(rt, clock, 0.5)
    assert [c for c in rt.preflight() if c.name == "upright"][0].status == "ok"


# ------------------------------------------------------------------------------------------------------------------- c2g_sonic_m3
def test_stop_carries_the_limiting_source_and_the_cell():
    from tests.onboard.test_door_relaxations import Box

    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", costmap_min_obstacle_z_m=0.12,
                                           footprint_subtract_inflation=True))   # pins the pre-fix reading (see test_nav_fixes.py)
    out = None
    for i in range(10):
        t = i * 0.1
        out = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, [Box(0.40, 0.52, -0.10, 0.10, 0.30)]), i), DK, DM)))
    assert "obstacle_stop" in out.safety.reasons and out.stop_detail is not None
    sd = out.stop_detail
    assert sd["limiting"] in ("camera_obstacle", "costmap", "memory") and set(sd["distances"]) >= {"camera_obstacle", "camera_drop", "costmap", "lidar"}
    cell = sd["cell"]
    assert cell is not None and 0.35 <= cell["cell"][0] <= 0.6 and cell["points"] > 0 and cell["n_camera"] == cell["points"] and cell["n_lidar"] == 0
    assert cell["z_max"] > 0.12 and "turn_allowed" in sd
    nc = sd["nearest_cell"]                                           # the navmap contract shape
    assert set(nc) == {"xy", "z", "n_points", "frame", "source"} and nc["frame"] in ("odom", "body") and nc["source"] == sd["limiting"]
    assert len(nc["xy"]) == 2 and isinstance(nc["n_points"], int)
    if sd["limiting"] == "costmap":
        assert nc["z"][1] == cell["z_max"] and nc["n_points"] == cell["points"]
    free = r.tick(tick_in(1.0, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(1.0, noisy(render(DOWN, []), 11), DK, DM)))
    assert free.stop_detail is None or "obstacle_stop" in free.safety.reasons


def test_a_turn_only_stop_does_not_block_the_turn_phase_but_blocks_go():
    from humanoid_arc_bme.onboard.stack import RobotStack, SensorFrame
    from humanoid_arc_bme.onboard.pipeline.stubs import NullSemantics

    st = RobotStack(semantics=NullSemantics(), runner=PipelineRunner(default_runner_config()))
    st._safety, st._reasons = "stop", ("obstacle_stop", "turn_only")
    st.executor._phase = "turn"
    f = SensorFrame(0.0, None)
    assert st._obs(f).safety_stop is False
    st.executor._phase = "go"
    assert st._obs(f).safety_stop is True
    st.executor._phase = "turn"
    st._reasons = ("obstacle_stop",)                                   # turning not allowed: still a stop
    assert st._obs(f).safety_stop is True


def test_gateway_status_carries_the_guard_detail():
    from humanoid_arc_bme.onboard.runtime.command_gateway import StackCommandService
    import inspect

    src = inspect.getsource(StackCommandService.status)
    assert '"guard": getattr(self._stack, "stop_detail", None)' in src and '"nearest_cell"' in src


def test_nearest_cell_contract_converts_to_odom():
    from humanoid_arc_bme.onboard.pipeline.interfaces import LocalizerEstimate, yaw_pose

    est = LocalizerEstimate(0.0, yaw_pose(2.0, 3.0, 0.0, math.pi / 2), (1e-4,) * 6, True)
    cell = {"cell": [0.5, 0.1], "z_min": 0.1, "z_max": 0.3, "points": 7}
    nc = PipelineRunner._nearest_cell_contract("costmap", cell, None, {"costmap": 0.2}, est)
    assert nc == {"xy": [1.9, 3.5], "z": [0.1, 0.3], "n_points": 7, "frame": "odom", "source": "costmap"}
    nb = PipelineRunner._nearest_cell_contract("lidar", None, [0.8, -0.2], {"lidar": 0.8}, None)
    assert nb["frame"] == "body" and nb["xy"] == [0.8, -0.2] and nb["z"] is None and nb["n_points"] == 0
