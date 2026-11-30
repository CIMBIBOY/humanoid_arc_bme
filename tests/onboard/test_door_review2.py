"""Second safety review of the door package: one test per finding, each written to fail when its check is removed."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills import door as D
from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld
from humanoid_arc_bme.onboard.skills.door_task import DoorGeometry, DoorTask
from tests.onboard.test_door_skill import PULL, cached_search, scenario  # noqa: F401 - fixture

HAND = Dex3Hand("right")
LIM = dataclasses.replace(load_limits(DEFAULT_LIMITS), base_vel_max=(0.5, 0.5, 0.5))


def closure(arm):
    return HAND.joints_to_closure(arm.right)


def to_open(world, skill, extra_s=1.0):
    """Run until the skill has been in `open` for extra_s seconds. Returns the last step."""
    st = skill.start(world.t, world.observe(), world.handle_estimate())
    t_open = None
    while st.status == "running" and world.t < 120:
        st = skill.step(world.t, world.observe())
        world.step(0.05, st.base, st.arm)
        if skill.phase == "open":
            t_open = t_open if t_open is not None else world.t
            if world.t - t_open >= extra_s:
                break
    assert skill.phase == "open", (st.reason, skill.log[-3:])
    return st


# (1) HOLD released mid-pull: the door checks still run -------------------------------------------------------------------------
def test_paused_pull_still_checks_the_grip():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    world.engaged = False                                              # the bar slips while HOLD is released
    for n, v in zip(D.RIGHT_HAND_JOINTS, HAND.closure_to_joints(1.0)):
        world.joints[n] = float(v)
    st = skill.step(world.t + 0.05, world.observe(), paused=True)
    assert st.status == "failed" and "grip lost" in st.reason and "HOLD was released" in st.reason
    assert closure(st.arm) < 0.01 and st.base == (0.0, 0.0, 0.0)


def test_paused_pull_still_checks_clearance():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    object.__setattr__(skill.cfg, "body_half_depth_m", 0.6)
    st = skill.step(world.t + 0.05, world.observe(), paused=True)
    assert st.status == "failed" and "clearance" in st.reason


def test_paused_pull_ends_after_the_cap_with_the_hand_open():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    t = world.t
    st = None
    for k in range(60):
        st = skill.step(t + 0.05 * (k + 1), world.observe(), paused=True)
        if st.status != "running":
            break
    assert st.status == "failed" and "HOLD released for more than" in st.reason
    assert 1.9 <= 0.05 * (k + 1) <= 2.3 and closure(st.arm) < 0.01


# (2) the fallback keeps the grip until the base has stopped ----------------------------------------------------------------------
def test_fallback_keeps_the_grip_until_the_base_is_still():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    t = world.t
    skill.abort(t, "test abort")
    held = []
    for k in range(10):                                                # the base still moving at 0.4 m/s
        st = skill.step(t + 0.05 * (k + 1), dataclasses.replace(world.observe(), base_speed=0.4))
        held.append(closure(st.arm))
    assert min(held) > 0.9                                             # grip kept while moving
    st = skill.step(t + 0.6, dataclasses.replace(world.observe(), base_speed=0.0))
    st = skill.step(t + 0.65, dataclasses.replace(world.observe(), base_speed=0.0))
    assert closure(st.arm) < 0.01                                      # opens once still


def test_fallback_opens_after_the_cap_even_if_the_speed_never_settles():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    t = world.t
    skill.abort(t, "test abort")
    out = []
    for k in range(40):
        st = skill.step(t + 0.05 * (k + 1), dataclasses.replace(world.observe(), base_speed=0.4))
        out.append(closure(st.arm))
    first_open = next(i for i, c in enumerate(out) if c < 0.01)
    assert 1.4 <= 0.05 * (first_open + 1) <= 1.7


# (3) jump gates ---------------------------------------------------------------------------------------------------------------------
def test_pose_jump_is_a_fault():
    """A drift of 0.15 m per tick (each step under the hard limit) is more than walking can do: fault within the window. A 35 cm
    single-tick step: fault at once."""
    task, geo, world, skill = scenario(PULL)
    st = skill.start(world.t, world.observe(), world.handle_estimate())
    while skill.phase != "walk" or world.t < 1.0:                      # walking: no grip check can fire first
        st = skill.step(world.t, world.observe())
        world.step(0.05, st.base, st.arm)
    t = world.t
    for k in range(10):
        o = world.observe()
        st = skill.step(t + 0.05 * (k + 1), dataclasses.replace(o, pose=(o.pose[0] + 0.15 * (k + 1), o.pose[1], o.pose[2])))
        if st.status != "running":
            break
    assert st.status == "failed" and "pose jump" in st.reason and 0.05 * (k + 1) <= 0.3 and st.base == (0.0, 0.0, 0.0)

    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    o = world.observe()
    st = skill.step(world.t + 0.05, dataclasses.replace(o, pose=(o.pose[0] + 0.35, o.pose[1], o.pose[2])))
    assert "pose jump" in skill.reason and "one tick" in skill.reason


def test_door_angle_jump_is_a_fault():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    real = skill.estimate_angle
    skill.estimate_angle = lambda obs: (real(obs)[0] + math.radians(10.0), real(obs)[1])   # 10 deg in one 50 ms tick = 200 deg/s
    st = skill.step(world.t + 0.05, world.observe())
    assert "door angle jumped" in skill.reason and st.base == (0.0, 0.0, 0.0)


# (7) an exception in step keeps the grip on that tick (then the release rule of (2) applies) ---------------------------------------
def test_exception_keeps_the_grip_then_releases_when_still():
    task, geo, world, skill = scenario(PULL)
    to_open(world, skill)
    skill._p_open = lambda now, o: (_ for _ in ()).throw(FloatingPointError("boom"))
    st = skill.step(world.t + 0.05, dataclasses.replace(world.observe(), base_speed=0.3))
    assert st.arm is not None and closure(st.arm) > 0.9 and "internal error" in skill.reason
    st = skill.step(world.t + 0.10, dataclasses.replace(world.observe(), base_speed=0.0))
    st = skill.step(world.t + 0.15, dataclasses.replace(world.observe(), base_speed=0.0))
    assert closure(st.arm) < 0.01


# (4) a mode change while armed ends the task --------------------------------------------------------------------------------------
class _Rt:
    def __init__(self, mode):
        self.sup = SimpleNamespace(armed=True, held=True)
        self.mode, self.state, self.fault = mode, None, None
        self.permits, self.ext = [], []

    def set_skill_permit(self, p, now=None):
        self.permits.append(p)
        return p is not None

    def set_external_cmd(self, *c):
        self.ext.append(c)


class _Exec:
    def __init__(self):
        self.running, self.permit, self._arm_targets = True, object(), None

    def busy(self):
        return self.running


class _Stack:
    def __init__(self, boom=False):
        self.executor, self.stops, self.boom = _Exec(), [], boom

    def step(self, frame, dt):
        if self.boom:
            raise RuntimeError("boom")
        return SimpleNamespace(base=(0.3, 0.0, 0.0), arm=None)

    def stop(self, why="stop"):
        self.stops.append(why)
        self.executor.running = False

    def reset_perception(self):
        pass


class _Hub:
    def frame(self, now, state, safe=True):
        return SimpleNamespace(stamp=now)


def test_mode_change_stops_the_task_and_revokes_the_permit():
    from humanoid_arc_bme.onboard.runtime.autonomy import AutonomyLoop

    rt, st = _Rt("teleop"), _Stack()
    loop = AutonomyLoop(rt, st, _Hub(), controller=SimpleNamespace(set_upper_body=lambda *a: None, release_upper_body=lambda: None))
    loop._armed_before = True
    loop.tick()
    assert st.stops and "input mode changed" in st.stops[0] and rt.permits[0] is None


def test_autonomy_fault_revokes_the_permit():
    from humanoid_arc_bme.onboard.runtime.autonomy import AutonomyLoop

    rt, st = _Rt("ros"), _Stack(boom=True)
    loop = AutonomyLoop(rt, st, _Hub(), controller=SimpleNamespace(set_upper_body=lambda *a: None, release_upper_body=lambda: None))
    loop._armed_before = True
    loop.tick()
    assert "autonomy fault" in st.stops and rt.permits and rt.permits[-1] is None
    assert rt.ext[-1] == (0.0, 0.0, 0.0)


# (5) the guard exemption is only the leaf and the jamb edges ---------------------------------------------------------------------
def test_exemption_keeps_a_person_beside_the_latch_jamb():
    from humanoid_arc_bme.onboard.pipeline.perception.skill_exemption import exempt_mask
    from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner

    task, geo, world, skill = scenario(PULL)
    to_open(world, skill, extra_s=0.1)
    runner = DoorRunner(None, LIM)
    ex = runner.make_exemption(skill, SimpleNamespace(task_id="t", rear_budget_m=0.0, rear_speed_max=0.0))
    latch = geo.hinge + geo.u * task.door_width_m
    beside = latch + geo.u * 0.12 + geo.n * 0.0                       # 12 cm along the wall past the jamb edge (a spotter's shoulder)
    on_edge = latch + geo.u * 0.02
    leaf = geo.hinge + geo.rot(skill._theta) @ (geo.u * 0.5)
    pts_map = np.array([[*beside, 1.2], [*on_edge, 1.2], [*leaf, 1.0], [*(leaf + geo.n * 0.12), 1.0]])
    keep = exempt_mask(pts_map, (0.0, 0.0, 0.0), ex)                   # body == map at the origin pose
    assert keep.tolist() == [True, False, False, True]


# (6) gateway text from the profile; the rear budget also with a wired sensor -------------------------------------------------------
def test_gateway_relaxation_text_comes_from_the_profile(monkeypatch):
    pytest.importorskip("fastapi")
    from humanoid_arc_bme.onboard.api import safety
    from humanoid_arc_bme.onboard.runtime import command_gateway as gw

    assert any("vx 0.5" in t and "vy 0.3" in t for t in gw.door_relaxations())
    real = safety.load_limits
    monkeypatch.setattr(safety, "load_limits", lambda p: dataclasses.replace(real(p), base_vel_max=(0.4, 0.2, 0.45)))
    assert any("vx 0.4" in t and "wz 0.45" in t for t in gw.door_relaxations())


def test_rear_budget_holds_with_a_wired_rear_sensor(tmp_path):
    from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
    from tests.onboard.test_door_relaxations import _armed, _ros, _steps, permit

    rt, clock, fake = _armed(tmp_path)
    rt.obstacle = ObstacleStage(lambda d: math.inf)                   # a rear sensor that reports "clear"
    p = permit("w1", granted_at=clock.t, rear=0.3)
    n0 = len(_steps(fake))
    _ros(rt, clock, (-0.5, 0.0, 0.0), 3.0, permit_=p)
    s = _steps(fake, n0)
    assert min(c[0] for c in s) >= -0.3 - 1e-9
    assert sum(-c[0] * 0.02 for c in s if c[0] < 0) <= 0.3 + 0.02 and s[-1][0] == 0.0
    rt.close()


# (7) the dry-run look phase sends nothing -----------------------------------------------------------------------------------------
def test_dry_run_look_phase_sends_nothing_and_live_look_moves_only_the_waist_pitch():
    from humanoid_arc_bme.onboard.command import OpenDoor
    from humanoid_arc_bme.onboard.g1_layout import UPPER_BODY_JOINTS
    from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
    from humanoid_arc_bme.onboard.task.executor import RUNNING, TaskExecutor
    from tests.onboard.test_door_integration import BAR, NORMAL, POSE, TASK, obs_of

    for dry in (True, False):
        geo = DoorGeometry.from_handle(TASK, BAR, (0, 0, 1), NORMAL, 0.04)
        world = KinematicDoorWorld(geo, POSE)
        runner = DoorRunner(None, LIM, cfg=D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0), dry_run=dry)
        runner.task_override = TASK
        runner.handle = lambda *a, **k: None                           # not in view: the look step
        ex = TaskExecutor(None, door=runner)
        assert ex.submit(OpenDoor(), obs_of(world)).state == RUNNING and ex._phase == "door_look"
        o0 = obs_of(world)
        for _ in range(10):
            out = ex.tick(obs_of(world), 0.05)
            assert out.base == (0.0, 0.0, 0.0)
            if dry:
                assert out.arm is None
            else:
                b = dict(zip(UPPER_BODY_JOINTS, out.arm.body))
                assert b["waist_pitch_joint"] == pytest.approx(-0.17)
                assert all(b[n] == pytest.approx(o0.joints[n]) for n in UPPER_BODY_JOINTS if n != "waist_pitch_joint")
            world.step(0.05, out.base, out.arm)


# (8) the onboard controller cannot emit the clamp-bypassing fields ---------------------------------------------------------------
@pytest.mark.parametrize("field,n", [("vr_position", 9), ("vr_orientation", 12), ("vr_compliance", 3), ("upper_body_trajectory", 34)])
def test_onboard_builder_refuses_the_extra_fields(field, n):
    from humanoid_arc_bme.onboard.runtime import groot_controller as G

    assert field not in G.OPTIONAL_PLANNER_FIELDS
    with pytest.raises(ValueError, match="unknown planner field"):
        G.build_planner_message(0, (0, 0, 0), (1, 0, 0), **{field: [0.0] * n})
    tx = G.FakeTransport()

    class Sneaky(G.GrootPlannerController):
        def _optional(self):
            return {field: [0.0] * n}
    c = Sneaky(tx, enabled=True, threaded=False, clock=lambda: 0.0)
    c.on_arm(0.0, None)
    with pytest.raises(ValueError):
        c.step(0.0, 0.05, None, (0.0, 0.0, 0.0))
    assert all(field not in fields for _, fields in tx.decoded())
    from humanoid_arc_bme.isaac.planner_extras import build_planner_message_extras   # the simulation builder still has them
    assert field in G.decode_message(build_planner_message_extras(0, (0, 0, 0), (1, 0, 0), **{field: [0.0] * n}))[1]
