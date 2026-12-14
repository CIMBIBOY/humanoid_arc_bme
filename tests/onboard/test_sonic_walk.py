"""Isaac R13/R14: walk commands ramp up from rest and walk straight; the runner's envelope follows an active skill permit (forward only,
expiring, under the hard ceilings) so the gait floor is not clamped back to 0.2 m/s; the Pick docking walk is floored too."""

from __future__ import annotations

import dataclasses
import math

import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.api.skill_permit import SkillPermit
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from tests.onboard.test_door_skill import PULL, cached_search, scenario  # noqa: F401
from tests.onboard.test_door_relaxations import DK, DM, DOWN
from tests.onboard.test_pipeline_runner import tick_in
from tests.onboard._depth_render import noisy, render
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.stack import default_runner_config

GLOBAL = load_limits(DEFAULT_LIMITS)
DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")


def test_walk_ramps_up_from_rest_and_walks_straight():
    task, geo, world, skill = scenario(PULL)
    st = skill.start(world.t, world.observe(), world.handle_estimate())
    prev, steps = (0.0, 0.0, 0.0), []
    while st.status == "running" and skill.phase in ("plan", "walk") and world.t < 60:
        st = skill.step(world.t, world.observe())
        sp, psp = math.hypot(*st.base[:2]), math.hypot(*prev[:2])
        assert sp <= psp + 0.5 * 0.05 + 1e-9                             # <= 0.5 m/s^2 up
        assert abs(st.base[2]) <= abs(prev[2]) + 1.0 * 0.05 + 1e-9        # <= 1 rad/s^2 up
        assert sp <= 0.35 + 1e-9
        if sp > 0:
            assert abs(st.base[1]) < 1e-9                                  # straight ahead, no sideways step
        steps.append(st)
        prev = st.base
        world.step(0.05, st.base, st.arm)
    assert skill.phase not in ("plan", "walk"), (st.reason, skill.log[-3:])
    assert max(math.hypot(*s.base[:2]) for s in steps) >= 0.3


def _permit(granted=0.0, ttl=60.0, vx=0.3):
    return SkillPermit("n1", "nav", "test", DOOR, 0.0, vx, 0.0, 0.3, granted, ttl)


def _tick(r, t, cmd):
    return r.tick(tick_in(t, None, cmd=cmd, down=DepthFrame(t, noisy(render(DOWN, []), int(t * 10)), DK, DM)))


def test_runner_envelope_follows_the_permit_forward_only_and_expires():
    r = PipelineRunner(default_runner_config())
    out = [_tick(r, i * 0.1, (0.3, 0.0, 0.0)) for i in range(10)]
    assert out[-1].command_out[0] == pytest.approx(0.2)                   # no permit: the runner's own 0.2 m/s
    r.set_speed_permit(_permit(granted=0.0, ttl=2.0))
    out = [_tick(r, 1.0 + i * 0.1, (0.3, 0.0, 0.0)) for i in range(5)]
    assert out[-1].command_out[0] == pytest.approx(0.3)                   # the permit's forward ceiling
    out = [_tick(r, 1.5 + i * 0.1, (0.3, 0.1, 0.0)) for i in range(3)]
    assert abs(out[-1].command_out[1]) <= 0.1 + 1e-9                      # vy stays at the runner's own limit (permit vy_max 0)
    out = [_tick(r, 2.5 + i * 0.1, (0.3, 0.0, 0.0)) for i in range(3)]
    assert out[-1].command_out[0] == pytest.approx(0.2)                   # expired
    r.set_speed_permit(dataclasses.replace(_permit(granted=3.0), limits=dataclasses.replace(DOOR, base_vel_max=(0.9, 0.3, 0.5)), vx_max=0.9))
    out = [_tick(r, 3.0 + i * 0.1, (0.6, 0.0, 0.0)) for i in range(3)]
    assert out[-1].command_out[0] == pytest.approx(0.2)                   # a permit above the hard ceiling is ignored
    r.set_speed_permit(None)
    out = [_tick(r, 3.5 + i * 0.1, (0.3, 0.0, 0.0)) for i in range(3)]
    assert out[-1].command_out[0] == pytest.approx(0.2)


def test_pick_docking_walk_is_floored_and_needs_the_relaxation():
    from types import SimpleNamespace

    from humanoid_arc_bme.onboard.command import Pick
    from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
    from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, ExecutorConfig, TaskExecutor, TaskObservation
    from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS

    joints = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
    cup = SimpleNamespace(label="cup", color="red", position_body=(1.4, -0.2, 0.80), range_m=1.4, confidence=0.9)
    arm = SimpleNamespace(holding=False, _runner=None)
    ex = TaskExecutor(arm, ExecutorConfig(min_walk_mps=0.3), door=DoorRunner(None, GLOBAL, profile_limits=DOOR))
    obs = TaskObservation(0.0, (0.0, 0.0, 0.0), (cup,), joints)
    st = ex.submit(Pick("cup", "red"), obs)
    assert st.state == FAILED and "accept the relaxations" in st.message
    assert ex.submit(Pick("cup", "red", relax=True), obs).state == RUNNING
    assert ex.permit is not None and ex.permit.skill == "nav" and ex.permit.problems() == []
    x, y, yaw, t, speeds = 0.0, 0.0, 0.0, 0.0, []
    while t < 40 and ex._phase == "approach" and ex.busy():
        tgt = (1.4 - x, -0.2 - y)
        c, s = math.cos(yaw), math.sin(yaw)
        seen = SimpleNamespace(label="cup", color="red", position_body=(c * tgt[0] + s * tgt[1], -s * tgt[0] + c * tgt[1], 0.80),
                               range_m=1.0, confidence=0.9)
        out = ex.tick(TaskObservation(t, (x, y, yaw), (seen,), joints), 0.05)
        sp = math.hypot(out.base[0], out.base[1])
        speeds.append(sp)
        assert sp == 0.0 or sp >= 0.3 - 1e-9
        x += (c * out.base[0] - s * out.base[1]) * 0.05
        y += (s * out.base[0] + c * out.base[1]) * 0.05
        yaw += out.base[2] * 0.05
        t += 0.05
    assert max(speeds) >= 0.3 and ex._phase != "approach", (ex.status, x, y)


def test_threaded_plan_keeps_control_ticks_short():
    """The stance search runs in a worker thread: every control tick stays far below the 50 ms period (it was 35-63 ms in the ticks)."""
    import time

    from humanoid_arc_bme.onboard.skills import door as D
    from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld
    from humanoid_arc_bme.onboard.skills.door_task import DoorGeometry, DoorTask

    lim = dataclasses.replace(load_limits(DEFAULT_LIMITS), base_vel_max=(0.5, 0.5, 0.5))
    task = DoorTask(**PULL["task"])
    geo = DoorGeometry.from_handle(task, PULL["bar"], (0, 0, 1), PULL["normal"], 0.04)
    world = KinematicDoorWorld(geo, PULL["pose"])
    skill = D.DoorSkill(task, D.DoorSkillConfig(allow_reverse=True), lim)           # defaults: plan_in_thread
    skill.start(0.0, world.observe(), world.handle_estimate())
    worst, t = 0.0, 0.0
    while skill.phase == "plan" and skill.status == "running" and t < 19.0:
        t += 0.05
        a = time.perf_counter()
        skill.step(t, world.observe())
        worst = max(worst, time.perf_counter() - a)
        time.sleep(0.05)                                                            # real time: the robot's loop
    assert skill.phase == "walk" and worst < 0.005, (skill.phase, skill.reason, worst)


def test_hold_release_ramps_down_faster_than_up(tmp_path):
    """Isaac S4: releasing HOLD at 0.2 m/s must not add 0.4 s of command ramp to SONIC's own stop (stop_factor 3 in g1_limits.yaml)."""
    from humanoid_arc_bme.onboard.runtime.operator import RateLimiter
    from tests.onboard.test_operator_runtime import arm, make, release_once, run

    r = RateLimiter((0.5, 0.5, 1.0), 3.0)
    for _ in range(50):
        r.step((0.2, 0.0, 0.0), 0.02)
    n = 0
    while r.value[0] > 0.0:
        r.step((0.0, 0.0, 0.0), 0.02)
        n += 1
    assert n * 0.02 <= 0.14                                                     # 0.2 / (0.5 * 3) = 0.13 s
    up = RateLimiter((0.5, 0.5, 1.0), 3.0)
    up.step((0.2, 0.0, 0.0), 0.02)
    assert up.value[0] == pytest.approx(0.01)                                   # speeding up unchanged
    with pytest.raises(ValueError):
        RateLimiter((0.5, 0.5, 1.0), 0.5)
    rt, clock, fake = make(tmp_path)
    assert rt.lim.stop_factor == 3.0                                            # the shipped config
    rt.close()


def test_stop_streams_idle_for_a_second():
    """Isaac S4 (STOP took 2.2 s): STOP / disarm send IDLE at once AND keep sending it for 1 s (a single message could be lost; the
    deploy only falls back to IDLE by itself after 1 s of silence). Nothing else is sent after the burst."""
    from humanoid_arc_bme.onboard.runtime import groot_controller as G

    for mode, lo, hi in (("burst", 19, 22), ("stream", 39, 41)):        # burst: 1 s then silence (old); stream: until re-arm (default)
        tx = G.FakeTransport()
        c = G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0, stand_on_disarm=mode)
        c.on_arm(0.0, None)
        for k in range(10):
            c.step(0.05 * k, 0.05, None, (0.3, 0.0, 0.0))
        n0 = len(tx.sent)
        c.stop(0.5)
        assert G.decode_message(tx.sent[n0])[1]["mode"] == G.MODE_IDLE      # at once
        for k in range(1, 40):
            c.pump(0.5 + 0.05 * k)
        after = [G.decode_message(m) for m in tx.sent[n0:]]
        assert all(t == "planner" and f["mode"] == G.MODE_IDLE and "upper_body_position" not in f for t, f in after)
        assert lo <= len(after) <= hi, (mode, len(after))


def test_measured_hand_correction_absorbs_a_steady_sonic_arm_offset():
    """Isaac R15: SONIC holds the arm 5-15 cm off its target. The onboard correction (the Isaac door script's clipped integrator) must bring the
    hand to the bar anyway, and the 8 cm arm-error abort must judge the error AFTER the correction. Without the correction it fails."""
    from humanoid_arc_bme.onboard.skills.door_sim import StandInParams, run

    off = (0.05, 0.03, -0.05)                                                     # 7.7 cm (a 9 cm offset up+left at this stance exceeds its reach headroom)
    task, geo, world, skill = scenario(PULL, params=StandInParams(arm_offset_m=off))
    last = run(skill, world, world.handle_estimate())
    assert last.status == "succeeded", (last.reason, skill.log[-4:])
    from humanoid_arc_bme.onboard.skills import door as D
    cfg = D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0, corr_gain=1e-6)
    task, geo, world, skill = scenario(PULL, params=StandInParams(arm_offset_m=off), cfg=cfg)
    last = run(skill, world, world.handle_estimate())
    assert last.status == "failed"                                                # no correction: never reaches the bar
