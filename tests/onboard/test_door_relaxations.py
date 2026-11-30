"""The door skill's relaxations are scoped, confirmed, bounded and revocable (api/skill_permit.py, runtime, executor, pipeline runner):

* outside a permit every limit is what it was (S1 0.2 m/s, reverse blocked, the guard stops for the door);
* a permit raises the base envelope to the door profile only in mode "ros" while armed and unexpired; STOP / disarm / mode change / expiry
  revoke it for good; HOLD (deadman) still gates motion;
* reverse only inside the operator's rear budget at the rear speed;
* the runner ignores the door leaf and jambs (the task's geometry) and nothing else; reverse needs a clear lidar-costmap rear corridor.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.api.skill_permit import SkillPermit
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS

GLOBAL = load_limits(DEFAULT_LIMITS)
DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")


def permit(task_id="t1", granted_at=0.0, ttl=60.0, rear=0.0, limits=DOOR, **kw):
    rs = 0.3 if rear > 0 else 0.0
    d = dict(task_id=task_id, skill="door", reason="test", limits=limits, vx_min=-rs, vx_max=limits.base_vel_max[0],
             vy_max=limits.base_vel_max[1], wz_max=limits.base_vel_max[2], granted_at=granted_at, ttl_s=ttl, rear_budget_m=rear,
             rear_speed_max=rs)
    d.update(kw)
    return SkillPermit(**d)


def test_door_profile_differs_from_global_only_in_base_speed():
    assert GLOBAL.base_vel_max == (0.2, 0.1, 0.3)                       # the global envelope is unchanged
    assert DOOR.base_vel_max == (0.5, 0.3, 0.5)
    for f in dataclasses.fields(GLOBAL):
        if f.name != "base_vel_max":
            assert getattr(GLOBAL, f.name) == getattr(DOOR, f.name), f.name


def test_permit_ceilings():
    assert permit().problems() == []
    fast = dataclasses.replace(DOOR, base_vel_max=(0.8, 0.3, 0.5))
    assert permit(limits=fast).problems()
    assert permit(rear=5.0).problems()
    assert permit(rear=1.0, rear_speed_max=0.6).problems()
    assert permit(vx_min=-0.3).problems()                               # reverse envelope without a budget
    assert permit(ttl=3600).problems()
    assert permit(skill="dance").problems()


# ---------------------------------------------------------------------------------------------------------------- runtime
from tests.onboard.test_operator_runtime import arm, make, release_once, run  # noqa: E402


def _armed(tmp_path):
    rt, clock, fake = make(tmp_path)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    return rt, clock, fake


def _ros(rt, clock, cmd, seconds, permit_=None, held=True):
    out = []
    for _ in range(int(seconds / 0.02)):
        if permit_ is not None:
            rt.set_skill_permit(permit_, clock.t)
        rt.set_external_cmd(*cmd)
        rt.heartbeat({"mode": "ros", "held": held})
        rt.tick()
        clock.t += 0.02
    return out


def _steps(fake, n0=0):
    return [c[2] for c in fake.calls if c[0] == "step"][n0:]


def test_runtime_without_permit_keeps_global_limits(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    n0 = len(_steps(fake))
    _ros(rt, clock, (0.5, 0.3, 0.5), 2.0)
    s = _steps(fake, n0)
    assert max(c[0] for c in s) <= 0.2 + 1e-9 and max(abs(c[1]) for c in s) <= 0.1 + 1e-9 and max(abs(c[2]) for c in s) <= 0.3 + 1e-9
    n0 = len(_steps(fake))
    _ros(rt, clock, (-0.3, 0.0, 0.0), 1.5)
    assert all(c[0] >= -1e-12 for c in _steps(fake, n0))              # reverse still blocked (no rear sensor)
    rt.close()


def test_runtime_permit_raises_speed_only_while_active(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    p = permit(granted_at=clock.t)
    n0 = len(_steps(fake))
    _ros(rt, clock, (0.4, 0.0, 0.0), 2.0, permit_=p)
    assert max(c[0] for c in _steps(fake, n0)) == pytest.approx(0.4, abs=1e-6)      # the door profile (ramped by the same accel limit)
    assert any(e["event"] == "skill_permit_granted" for e in rt._events)
    rt.set_skill_permit(None, clock.t)                                  # the task ended
    n0 = len(_steps(fake))
    _ros(rt, clock, (0.4, 0.0, 0.0), 2.0)
    assert max(c[0] for c in _steps(fake, n0)[25:]) <= 0.2 + 1e-9       # back to the global envelope
    assert any(e["event"] == "skill_permit_revoked" for e in rt._events)
    rt.set_skill_permit(p, clock.t)                                     # the same task id is never granted again
    assert rt._permit is None
    rt.close()


def test_runtime_permit_still_needs_hold(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    p = permit(granted_at=clock.t)
    n0 = len(_steps(fake))
    _ros(rt, clock, (0.4, 0.0, 0.0), 1.0, permit_=p, held=False)
    assert all(c == (0.0, 0.0, 0.0) for c in _steps(fake, n0))
    rt.close()


def test_runtime_stop_revokes_for_good_and_teleop_ignores_it(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    p = permit(granted_at=clock.t)
    _ros(rt, clock, (0.4, 0.0, 0.0), 0.5, permit_=p)
    assert rt._permit is not None
    rt.stop("test")
    rt.tick()
    assert rt._permit is None and "t1" in rt._permit_revoked
    rt.close()

    rt, clock, fake = _armed(tmp_path / "b")
    p = permit("t2", granted_at=clock.t)
    _ros(rt, clock, (0.4, 0.0, 0.0), 0.3, permit_=p)
    n0 = len(_steps(fake))
    run(rt, clock, 2.0, hb=(0.2, 0, 0), held=True)                      # the operator takes over in teleop
    assert rt._permit is None and max(c[0] for c in _steps(fake, n0)) <= 0.2 + 1e-9
    rt.close()


def test_runtime_permit_expires(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    p = permit("t3", granted_at=clock.t, ttl=1.0)
    _ros(rt, clock, (0.4, 0.0, 0.0), 1.5, permit_=p)
    assert rt._permit is None and any(e.get("why") == "expired" for e in rt._events if e["event"] == "skill_permit_revoked")
    n0 = len(_steps(fake))
    _ros(rt, clock, (0.4, 0.0, 0.0), 1.0)
    assert max(c[0] for c in _steps(fake, n0)[25:]) <= 0.2 + 1e-9
    rt.close()


def test_runtime_refuses_a_permit_above_the_ceiling(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    bad = permit("t4", granted_at=clock.t, limits=dataclasses.replace(DOOR, base_vel_max=(0.9, 0.3, 0.5)), vx_max=0.9)
    assert rt.set_skill_permit(bad, clock.t) is False
    assert any(e["event"] == "skill_permit_refused" for e in rt._events)
    rt.close()


def test_runtime_rear_budget_caps_reverse_distance_and_speed(tmp_path):
    rt, clock, fake = _armed(tmp_path)
    p = permit("t5", granted_at=clock.t, rear=0.3)
    n0 = len(_steps(fake))
    _ros(rt, clock, (-0.5, 0.0, 0.0), 3.0, permit_=p)
    s = _steps(fake, n0)
    assert min(c[0] for c in s) >= -0.3 - 1e-9                          # rear speed cap
    travelled = sum(-c[0] * 0.02 for c in s if c[0] < 0)
    assert 0.25 <= travelled <= 0.3 + 0.02                              # the budget, then blocked
    assert s[-1][0] == 0.0
    rt.close()


# ---------------------------------------------------------------------------------------------------------------- pipeline runner
from humanoid_arc_bme.onboard.pipeline.perception.lidar import LidarFrame  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.perception.skill_exemption import SkillExemption, exempt_mask  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner  # noqa: E402
from tests.onboard.test_pipeline_runner import DT, Box, tick_in  # noqa: E402
from tests.onboard._depth_render import CFG, noisy, render  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame, Intrinsics  # noqa: E402
from humanoid_arc_bme.onboard.pipeline.perception.sensing import camera_pose_from_mount  # noqa: E402
from humanoid_arc_bme.onboard.stack import default_runner_config  # noqa: E402

# the robot's guard camera: the head D435 looking down (~48 deg, ~1.26 m), as config/sensor_mounts.yaml; the runner profile of the stack
DOWN = dataclasses.replace(CFG, cam_pitch=math.radians(48.0), cam_height=1.26, cam_forward=0.05)
DK = Intrinsics(DOWN.fx, DOWN.fy, DOWN.cx, DOWN.cy, DOWN.width, DOWN.height)
DM = camera_pose_from_mount((DOWN.cam_forward, 0.0, DOWN.cam_height), DOWN.cam_pitch)
PANEL = Box(0.55, 0.61, -0.45, 0.45, 2.0)                            # a closed door leaf 0.55 m ahead, 0.9 m wide
CHAIR = Box(0.35, 0.47, -0.15, 0.15, 0.6)                            # something else in front of it


def _door_ex(rear=False):
    return SkillExemption("door1", (((0.58, -0.45), (0.58, 0.45), 0.03), ((0.58, -0.6), (0.58, -0.45), 0.05), ((0.58, 0.45), (0.58, 0.6), 0.05)),
                          rear_allowed=rear, rear_speed_max=0.3)


def _drive(boxes, ex=None, n=25, cmd=(0.2, 0.0, 0.0), lidar=None):
    r = PipelineRunner(default_runner_config())
    outs = []
    for i in range(n):
        t = i * DT
        r.set_skill_exemption(ex)
        kw = {} if lidar is None else {"lidar": LidarFrame(t, lidar)}
        outs.append(r.tick(tick_in(t, None, cmd=cmd, down=DepthFrame(t, noisy(render(DOWN, boxes), i), DK, DM), **kw)))
    return outs


def test_guard_stops_for_the_door_without_exemption():
    outs = _drive([PANEL])
    assert outs[-1].command_out == (0.0, 0.0, 0.0) and "obstacle_stop" in outs[-1].safety.reasons


def test_exemption_removes_only_the_door():  # noqa: D103
    outs = _drive([PANEL], _door_ex())
    assert outs[-1].command_out[0] > 0.0, outs[-1].safety.reasons
    outs = _drive([PANEL, CHAIR], _door_ex())                          # an unknown object in front still stops the robot
    assert outs[-1].command_out == (0.0, 0.0, 0.0) and "obstacle_stop" in outs[-1].safety.reasons
    outs = _drive([CHAIR], _door_ex())
    assert outs[-1].command_out == (0.0, 0.0, 0.0)


def test_exempt_mask_without_pose_keeps_everything():
    pts = np.array([[0.58, 0.0, 1.0], [0.9, 0.0, 0.5]])
    assert exempt_mask(pts, None, _door_ex()).all()
    assert exempt_mask(pts, (0.0, 0.0, 0.0), _door_ex()).tolist() == [False, True]
    assert exempt_mask(pts, (0.0, 0.0, 0.0), None).all()


def _ring(person_at=None):
    """A lidar scan: floor returns around the robot (0.5..3 m) and optionally a person-sized column behind."""
    rng = np.random.default_rng(0)
    a = rng.uniform(-math.pi, math.pi, 4000)
    rr = rng.uniform(0.5, 3.0, 4000)
    pts = [np.stack([rr * np.cos(a), rr * np.sin(a), np.zeros_like(a)], 1)]
    if person_at is not None:
        x, y = person_at
        zz = rng.uniform(1.15, 1.6, 300)                              # only the upper body: what the head lidar sees behind (protocol doc)
        pts.append(np.stack([x + rng.uniform(-0.15, 0.15, 300), y + rng.uniform(-0.15, 0.15, 300), zz], 1))
    return np.vstack(pts)


def test_reverse_without_exemption_is_still_unsensed():
    outs = _drive([], None, cmd=(-0.3, 0.0, 0.0), lidar=_ring())
    assert outs[-1].command_out == (0.0, 0.0, 0.0) and "reverse_unsensed" in outs[-1].safety.reasons


def test_rear_gate_clear_rear_allows_slow_reverse():
    outs = _drive([], _door_ex(rear=True), cmd=(-0.4, 0.0, 0.0), lidar=_ring())
    assert outs[-1].command_out[0] == pytest.approx(-0.3), outs[-1].safety.reasons


def test_rear_gate_tall_obstacle_behind_stops():
    outs = _drive([], _door_ex(rear=True), cmd=(-0.3, 0.0, 0.0), lidar=_ring(person_at=(-0.8, 0.0)))
    assert outs[-1].command_out == (0.0, 0.0, 0.0) and "rear_blocked" in outs[-1].safety.reasons


def test_rear_gate_needs_a_lidar():
    outs = _drive([], _door_ex(rear=True), cmd=(-0.3, 0.0, 0.0), lidar=None)
    assert outs[-1].command_out == (0.0, 0.0, 0.0) and "rear_blocked" in outs[-1].safety.reasons


# ---------------------------------------------------------------------------------------------------------------- executor
from tests.onboard.test_door_integration import BAR, NORMAL, POSE, TASK, cached_search, drive, obs_of  # noqa: E402,F401
from humanoid_arc_bme.onboard.command import OpenDoor  # noqa: E402
from humanoid_arc_bme.onboard.skills.door import DoorSkillConfig  # noqa: E402
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner  # noqa: E402
from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld  # noqa: E402
from humanoid_arc_bme.onboard.skills.door_task import DoorGeometry  # noqa: E402
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, SUCCEEDED, TaskExecutor  # noqa: E402


def _exec(dry=False):
    geo = DoorGeometry.from_handle(TASK, BAR, (0, 0, 1), NORMAL, 0.04)
    world = KinematicDoorWorld(geo, POSE)
    runner = DoorRunner(None, GLOBAL, cfg=DoorSkillConfig(plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0), profile_limits=DOOR, dry_run=dry)
    runner.task_override = TASK
    runner.handle = lambda *a, **k: world.handle_estimate()
    return world, runner, TaskExecutor(None, door=runner)


def test_executor_without_relaxations_refuses_with_the_reason():
    world, runner, ex = _exec()
    ex.submit(OpenDoor(None), obs_of(world))
    outs = drive(world, ex, t_max=30)
    assert outs[-1].status.state == FAILED and "relaxations at Confirm" in outs[-1].status.message and ex.permit is None


def test_executor_pull_needs_the_rear_acknowledgement():
    world, runner, ex = _exec()
    st = ex.submit(OpenDoor(None, None, relax=True), obs_of(world))
    assert st.state == FAILED and "rear clear" in st.message


def test_executor_confirmed_pull_gets_a_bounded_permit_and_exemption():
    world, runner, ex = _exec()
    assert ex.submit(OpenDoor("pull", 5.0, relax=True), obs_of(world)).state == RUNNING
    permits, exemptions = set(), []
    outs = []
    while world.t < 200:
        out = ex.tick(obs_of(world), 0.05)
        outs.append(out)
        if ex.permit is not None:
            permits.add(ex.permit.task_id)
            p = ex.permit
            exemptions.append(ex.skill_exemption())
        if out.status.state != RUNNING:
            break
        world.step(0.05, out.base, out.arm)
    assert outs[-1].status.state == SUCCEEDED, outs[-1].status
    assert len(permits) == 1 and p.problems() == []
    assert 0.5 < p.rear_budget_m < 5.0                                  # capped at the arc length + margin, not the operator's 5 m
    assert p.rear_speed_max == pytest.approx(0.3) and p.vx_min == pytest.approx(-0.3)
    assert all(e is not None and len(e.zones) == 3 and e.rear_allowed for e in exemptions)
    assert ex.permit is None and ex.skill_exemption() is None           # withdrawn when the task ends


def test_executor_dry_run_never_issues_a_permit():
    world, runner, ex = _exec(dry=True)
    ex.submit(OpenDoor("pull", 2.0, relax=True), obs_of(world))
    for _ in range(80):
        out = ex.tick(obs_of(world), 0.05)
        assert ex.permit is None and ex.skill_exemption() is None
        world.step(0.05, out.base, out.arm)


def test_gateway_confirm_sets_relax_only_when_accepted():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from humanoid_arc_bme.onboard.command import LocalGrammarParser
    from humanoid_arc_bme.onboard.runtime.command_gateway import create_app
    from humanoid_arc_bme.onboard.task.executor import TaskStatus

    class Svc:
        def __init__(self):
            self.p, self.sub = LocalGrammarParser(), []

        def parse(self, t):
            return self.p.parse(t)

        def submit(self, c):
            self.sub.append(c)
            return TaskStatus(RUNNING, "door:plan", "", "OpenDoor")

        def stop(self, w):
            pass

        def status(self):
            return {}

        def scene(self):
            return []

        def ready(self):
            return True, ""

    svc = Svc()
    c = TestClient(create_app(svc, "tok"))
    h = {"Authorization": "Bearer tok"}
    r = c.post("/api/command", json={"text": "pull the door open, rear clear 2 meters"}, headers=h).json()
    assert r["relaxations"] and any("LOW obstacles" in x for x in r["relaxations"])
    c.post("/api/confirm", json={"id": r["id"]}, headers=h)
    assert svc.sub[-1] == OpenDoor("pull", 2.0, relax=False)           # plain confirm: no relaxation
    r = c.post("/api/command", json={"text": "pull the door open, rear clear 2 meters"}, headers=h).json()
    c.post("/api/confirm", json={"id": r["id"], "accept_relaxations": True}, headers=h)
    assert svc.sub[-1] == OpenDoor("pull", 2.0, relax=True)
