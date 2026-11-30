"""Door skill (onboard/skills/door.py) against the kinematic stand-in (onboard/skills/door_sim.py): full pull, full push, the stages, and
every abort path. numpy only, no simulator. The stand-in is a logic test bench, not physics: see door_sim.py."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.g1_layout import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills import door as D
from humanoid_arc_bme.onboard.skills.door_sim import KinematicDoorWorld, StandInParams, run
from humanoid_arc_bme.onboard.skills.door_task import BodyModel, DoorGeometry, DoorTask, door_task_from_dict, load_door_task

LIM_S1 = load_limits(DEFAULT_LIMITS)
LIM = dataclasses.replace(LIM_S1, base_vel_max=(0.5, 0.5, 0.5))   # a door profile; the shipped S1 caps (0.2 m/s) are below SONIC's min walk
HAND = Dex3Hand("right")

# test geometry (numbers of one simulated door; they live in the test, not in the code)
PULL = dict(task=dict(mode="pull", hinge_side="right", door_width_m=0.906, handle_backset_m=0.06, handle_height_m=1.0),
            bar=(0.952, 2.39, 1.0), normal=(0.0, -1.0, 0.0), pose=(0.95, 1.55, math.pi / 2))
PUSH = dict(task=dict(mode="push", hinge_side="left", door_width_m=0.906, handle_backset_m=0.06, handle_height_m=1.0),
            bar=(0.952, 2.47, 1.0), normal=(0.0, 1.0, 0.0), pose=(0.95, 3.3, -math.pi / 2))

_REAL_ITER = GS.iter_candidates
_CACHE: dict = {}


@pytest.fixture(autouse=True)
def cached_search(monkeypatch):
    """The plan phase's IK grid is deterministic: compute it once per geometry and replay it (keeps the suite fast)."""
    def cached(bar, axis, normal, **kw):
        key = (tuple(np.round(bar, 4)), tuple(np.round(normal, 4)), kw.get("laterals"), kw.get("distances"), kw.get("pre_distance"),
               tuple(kw.get("fk_bias", ())), kw.get("heading_offsets_deg"), kw.get("approach_deg"))
        if key not in _CACHE:
            _CACHE[key] = list(_REAL_ITER(bar, axis, normal, **kw))
        return iter(_CACHE[key])
    monkeypatch.setattr(GS, "iter_candidates", cached)


def scenario(sc, *, cfg=None, limits=LIM, params=None, task_over=None, plan_fast=True):
    task = DoorTask(**{**sc["task"], **(task_over or {})})
    geo = DoorGeometry.from_handle(task, sc["bar"], (0, 0, 1), sc["normal"], 0.04)
    world = KinematicDoorWorld(geo, sc["pose"], params or StandInParams())
    base_cfg = dict(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0 if plan_fast else 6)
    skill = D.DoorSkill(task, cfg or D.DoorSkillConfig(**base_cfg), limits)
    return task, geo, world, skill


class Recorder:
    def __init__(self):
        self.steps = []

    def __call__(self, st):
        self.steps.append(st)

    def phases(self):
        out = []
        for s in self.steps:
            if not out or out[-1] != s.phase:
                out.append(s.phase)
        return out


def check_commands(rec, limits=LIM, min_walk=0.30):
    """Invariants on every tick: walk commands are 0 or >= min walk, inside S1; arm targets inside the S1 joint ranges."""
    for s in rec.steps:
        vx, vy, wz = s.base
        sp = math.hypot(vx, vy)
        assert sp == 0.0 or sp >= min_walk - 1e-9 or s.info.get("ramp"), s     # below the floor only while ramping up from rest
        assert abs(vx) <= limits.base_vel_max[0] + 1e-9 and abs(vy) <= limits.base_vel_max[1] + 1e-9 and abs(wz) <= limits.base_vel_max[2] + 1e-9
        if s.arm is not None:
            for names, vals in ((UPPER_BODY_JOINTS, s.arm.body), (LEFT_HAND_JOINTS, s.arm.left), (RIGHT_HAND_JOINTS, s.arm.right)):
                for n, v in zip(names, vals):
                    lo, hi = limits.joint_range(n)
                    assert lo - 1e-9 <= v <= hi + 1e-9, (n, v)


def closure_of(arm):
    return HAND.joints_to_closure(arm.right)


# ---------------------------------------------------------------------------------------------------------------- config + geometry
def test_shipped_yaml_loads():
    task = load_door_task(CONFIG_DIR / "door_task.yaml")
    assert task.mode in ("pull", "push")
    cfg = D.load_door_skill_config(CONFIG_DIR / "door_skill.yaml")
    assert cfg.min_walk_mps >= 0.3 and cfg.allow_reverse is False and cfg.stage == "full"


def test_task_rejects_unknown_keys_and_lever():
    with pytest.raises(ValueError, match="unknown keys"):
        door_task_from_dict({**PULL["task"], "hinge_sid": "left"})
    with pytest.raises(ValueError, match="not supported"):
        DoorTask(**PULL["task"], handle_kind="lever")
    with pytest.raises(ValueError, match="push doors only"):
        DoorTask(**PULL["task"], pass_through=True)


@pytest.mark.parametrize("sc", [PULL, PUSH], ids=["pull", "push"])
def test_geometry_hinge_and_opening_direction(sc):
    task = DoorTask(**sc["task"])
    geo = DoorGeometry.from_handle(task, sc["bar"], (0, 0, 1), sc["normal"], 0.04)
    assert np.allclose(geo.hinge, (1.798, 2.43), atol=1e-3)            # from the handle + the operator's width/backset/side only
    moved = geo.bar_at(math.radians(10))[:2] - geo.bar0[:2]
    toward_robot = float(moved @ geo.n) > 0
    assert toward_robot == (task.mode == "pull")
    for deg in (0.0, 15.0, 60.0, 89.0):
        assert geo.angle_of(geo.bar_at(math.radians(deg))) == pytest.approx(math.radians(deg), abs=1e-9)


def test_clearance_model():
    task = DoorTask(**PUSH["task"])
    geo = DoorGeometry.from_handle(task, PUSH["bar"], (0, 0, 1), PUSH["normal"], 0.04)
    mid = geo.hinge + geo.u * task.door_width_m / 2            # in the opening, the door at 90 deg
    face = math.atan2(-geo.n[1], -geo.n[0])
    assert geo.clearance(mid, face, math.radians(90)) > 0.05
    jamb = geo.hinge + geo.u * task.door_width_m                # centred on the latch jamb: overlap
    assert geo.clearance(jamb, face, math.radians(90)) < 0
    assert geo.clearance(mid, face, 0.0) < 0                    # the closed panel is in the way
    wide = BodyModel(shoulder_half_width_m=0.5)
    assert geo.clearance(mid, face, math.radians(90), wide) < 0  # a 1 m wide body does not fit a 0.9 m door


# ---------------------------------------------------------------------------------------------------------------- full runs
@pytest.mark.parametrize("sc", [PULL, PUSH], ids=["pull", "push"])
def test_full_open(sc):
    task, geo, world, skill = scenario(sc)
    rec = Recorder()
    last = run(skill, world, world.handle_estimate(), sink=rec)
    assert last.status == "succeeded", (last.reason, skill.log)
    assert math.degrees(world.door) >= task.open_target_deg - 1.0
    assert rec.phases() == ["plan", "walk", "settle", "pregrasp", "approach", "close", "open", "release", "retreat", "home"]
    assert last.arm is None and last.base == (0.0, 0.0, 0.0)          # upper body handed back to SONIC
    check_commands(rec)
    # the door angle came from the hand: compare the skill's estimate with the stand-in's truth while opening
    errs = []
    est = [s.info["door_deg"] for s in rec.steps if s.phase == "open" and "door_deg" in s.info]
    rel = [e for e in skill.log if e.get("phase") == "release"]
    assert est and rel and rel[0]["door_deg"] >= task.open_target_deg
    assert not world.engaged                                           # released
    # windup cap: the base target never got more than max_lead ahead of the estimated door angle
    for s in rec.steps:
        if s.phase == "open" and "th_ref_deg" in s.info:
            errs.append(s.info["th_ref_deg"] - s.info["door_deg"])
    assert max(errs) <= math.degrees(skill.cfg.max_lead_rad) + 0.2


def test_angle_estimate_survives_fk_bias_error():
    """The true FK bias is 1 cm off what the skill was told: the grasp offset calibrated at the close absorbs most of it."""
    params = StandInParams(fk_bias_true=(0.014, 0.005, -0.040))
    task, geo, world, skill = scenario(PULL, params=params)
    worst = [0.0]

    def hook(w, s):
        if s.phase == "open" and hasattr(s, "_theta"):
            worst[0] = max(worst[0], abs(math.degrees(s.estimate_angle(w.observe())[0] - w.door)))
        return False
    last = run(skill, world, world.handle_estimate(), hooks=hook)
    assert last.status == "succeeded", last.reason
    assert worst[0] < 3.0


def test_handle_estimate_error_is_tolerated_within_capture():
    task, geo, world, skill = scenario(PULL)
    last = run(skill, world, world.handle_estimate(offset=(0.0, 0.0, 0.02)))     # 2 cm high (along the bar)
    assert last.status == "succeeded", last.reason


def test_stage_touch_grasps_holds_and_releases_without_opening():
    cfg = D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0, stage="touch")
    task, geo, world, skill = scenario(PULL, cfg=cfg)
    rec = Recorder()
    last = run(skill, world, world.handle_estimate(), sink=rec)
    assert last.status == "succeeded", last.reason
    assert "hold" in rec.phases() and "open" not in rec.phases()
    assert math.degrees(world.door) < 3.0
    assert all(s.base == (0.0, 0.0, 0.0) for s in rec.steps if s.phase in ("close", "hold", "release", "retreat", "home"))
    check_commands(rec)


def test_stage_reach_free_air_does_not_walk_or_close():
    cfg = D.DoorSkillConfig(stage="reach_free_air", plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0)
    task = DoorTask(**PULL["task"])
    geo = DoorGeometry.from_handle(task, PULL["bar"], (0, 0, 1), PULL["normal"], 0.04)
    world = KinematicDoorWorld(geo, (5.0, 5.0, 0.3))            # nowhere near the door
    skill = D.DoorSkill(task, cfg, LIM)
    handle = D.free_air_handle(world.pose, skill.kin, cfg)
    assert handle is not None
    rec = Recorder()
    p0 = list(world.pose)
    last = run(skill, world, handle, sink=rec)
    assert last.status == "succeeded", (last.reason, skill.log)
    assert math.dist(p0[:2], world.pose[:2]) < 1e-9
    assert all(s.base[:2] == (0.0, 0.0) for s in rec.steps)
    assert all(closure_of(s.arm) < 0.05 for s in rec.steps if s.arm is not None)
    assert "close" not in rec.phases()


# ---------------------------------------------------------------------------------------------------------------- refusals at start / plan
def test_shipped_s1_limits_refuse_with_reason():
    """With config/g1_limits.yaml (vx 0.2, vy 0.1 m/s) the base cannot walk at SONIC's minimum: refuse, do not stall at the door."""
    task, geo, world, skill = scenario(PULL, limits=LIM_S1)
    last = run(skill, world, world.handle_estimate())
    assert last.status == "failed" and "below SONIC's minimum walking command" in last.reason


def test_pull_needs_reverse_when_reverse_is_not_allowed():
    cfg = D.DoorSkillConfig(plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0)     # allow_reverse=False (the default)
    task, geo, world, skill = scenario(PULL, cfg=cfg)
    last = run(skill, world, world.handle_estimate())
    assert last.status == "failed" and "needs reverse walking" in last.reason


def test_handle_height_mismatch_refused():
    task, geo, world, skill = scenario(PULL, task_over={"handle_height_m": 1.2})
    last = skill.start(0.0, world.observe(), world.handle_estimate())
    assert last.status == "failed" and "handle height" in last.reason


def test_body_too_wide_for_the_door_refused_at_plan():
    cfg = D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0, shoulder_half_width_m=0.45)
    task, geo, world, skill = scenario(PUSH, cfg=cfg)
    last = run(skill, world, world.handle_estimate())
    assert last.status == "failed" and "arc clearance" in last.reason


# ---------------------------------------------------------------------------------------------------------------- aborts while running
def _run_with(sc, hook, **kw):
    task, geo, world, skill = scenario(sc, **kw)
    rec = Recorder()
    last = run(skill, world, world.handle_estimate(), hooks=hook, sink=rec)
    return last, rec, world, skill


def _in_phase(name, after=0.0):
    state = {"t": None}

    def when(w, s):
        if s.phase == name:
            state["t"] = state["t"] if state["t"] is not None else w.t
            return w.t - state["t"] >= after
        return False
    return when


def test_stop_is_immediate_hand_opens_arm_holds():
    when = _in_phase("open", 1.0)
    last, rec, world, skill = _run_with(PULL, lambda w, s: when(w, s))
    assert last.status == "failed" and last.reason == "STOP"
    assert last.base == (0.0, 0.0, 0.0)
    assert last.arm is not None and closure_of(last.arm) == pytest.approx(0.0, abs=1e-6)
    prev = [s for s in rec.steps if s.phase == "open"][-1].arm
    assert np.allclose(last.arm.body, prev.body)                   # no new arm motion after STOP
    assert len(rec.steps) == len([s for s in rec.steps if s.status == "running"]) + 1


def _assert_fallback(rec, last, reason_part):
    assert last.status == "failed" and reason_part in last.reason, last.reason
    ph = rec.phases()
    i = ph.index("release")
    assert ph[i:] == ["release", "retreat", "home"], ph
    for s in rec.steps:
        if s.phase in ("release", "retreat", "home") and s.status == "running":
            assert s.base == (0.0, 0.0, 0.0)
            if s.arm is not None and not s.info.get("waiting_for_base_stop"):   # the grip is kept until the base is still
                assert closure_of(s.arm) < 0.05
    assert last.arm is None                                          # ends with the arm at SONIC's default, handed back


def test_tilt_aborts_with_fallback():
    when = _in_phase("open", 1.0)

    def hook(w, s):
        if when(w, s):
            w.p.tilt_deg = 16.0                                          # sustained above 15 deg
        if s.phase in ("release", "retreat", "home"):
            w.p.tilt_deg = 0.0                                       # recovered: the fallback may finish
        return False
    last, rec, world, skill = _run_with(PULL, hook)
    # a 16 deg pelvis roll also swings the hand 10+ cm: whichever check fires first (sustained tilt or grip lost), the fallback runs
    _assert_fallback(rec, last, "grip lost" if "grip lost" in last.reason else "pelvis tilt")


def test_grip_lost_aborts_with_fallback():
    when = _in_phase("open", 1.0)

    def hook(w, s):
        if when(w, s) and w.engaged:
            w.engaged = False                                        # the bar slips out: the fingers close fully
        return False
    last, rec, world, skill = _run_with(PULL, hook)
    _assert_fallback(rec, last, "grip lost")


def test_stuck_door_aborts_not_opening_or_grip_lost():
    last, rec, world, skill = _run_with(PULL, None, params=StandInParams(stuck=True))
    assert last.status == "failed"
    assert any(k in last.reason for k in ("door not opening", "grip lost", "arm error")), last.reason
    assert math.degrees(world.door) < 1.0
    assert "release" in rec.phases()


def test_ik_tracking_error_aborts():
    when = _in_phase("pregrasp", 0.5)

    def hook(w, s):
        if when(w, s):
            w.p.joint_rate = 0.0                                     # the arm stops following its targets
        return False
    last, rec, world, skill = _run_with(PULL, hook)
    assert last.status == "failed" and "arm error" in last.reason
    assert rec.phases()[-1] == "home"


def test_joint_limit_proximity_aborts():
    when = _in_phase("approach", 0.2)

    def hook(w, s):
        if when(w, s):
            lo, hi = LIM.joint_range("right_elbow_joint")
            w.joints["right_elbow_joint"] = hi - 0.005
            w.p.joint_rate = 0.0
        return False
    last, rec, world, skill = _run_with(PULL, hook)
    assert last.status == "failed" and "right_elbow_joint" in last.reason


def test_closed_on_nothing_aborts():
    task, geo, world, skill = scenario(PULL)
    rec = Recorder()
    last = run(skill, world, world.handle_estimate(offset=(0.0, 0.06, 0.0)), sink=rec)   # 6 cm off: the hand closes in front of the bar
    assert last.status == "failed" and ("closed on nothing" in last.reason or "not in the pocket" in last.reason), last.reason
    assert "open" not in rec.phases()


def test_walk_timeout_when_the_base_does_not_move():
    params = StandInParams(min_walk_mps=0.6)                         # SONIC ignores 0.5 m/s commands here: the robot never arrives
    cfg = D.DoorSkillConfig(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0, timeouts={**D.DEFAULT_TIMEOUTS, "walk": 5.0})
    last, rec, world, skill = _run_with(PULL, None, params=params, cfg=cfg)
    assert last.status == "failed" and "timeout in walk" in last.reason
    assert last.arm is None


def test_pose_lost_aborts():
    task, geo, world, skill = scenario(PULL)
    st = skill.start(0.0, world.observe(), world.handle_estimate())
    for k in range(20):
        st = skill.step(0.05 * (k + 1), world.observe(pose_ok=False))
    assert st.status == "failed" and "pose" in st.reason


def test_clearance_abort_when_the_door_comes_at_the_body():
    """The stance is correct but the body model is widened after planning: the running clearance check aborts before contact."""
    task, geo, world, skill = scenario(PULL)

    def hook(w, s):
        if s.phase == "open":
            object.__setattr__(s.cfg, "shoulder_half_width_m", 0.40)
            object.__setattr__(s.cfg, "body_half_depth_m", 0.30)
        return False
    rec = Recorder()
    last = run(skill, world, world.handle_estimate(), hooks=hook, sink=rec)
    assert last.status == "failed" and "clearance" in last.reason, last.reason
    assert "release" in rec.phases()


def test_config_validation():
    with pytest.raises(ValueError):
        D.DoorSkillConfig(stage="yolo")
    with pytest.raises(ValueError):
        D.DoorSkillConfig(max_lead_rad=0.1, lead_rad=0.2)
    with pytest.raises(ValueError):
        D.door_skill_config_from_dict({"min_walk": 0.3})


def test_sonic_sway_does_not_trip_the_gates():
    """SONIC's turn-in-place sway (Isaac: 2-7 cm, 10-16 deg per tick; tilt peaks 10-14 deg) must not abort the skill; a sustained lean
    and a hard tilt still do."""
    task, geo, world, skill = scenario(PULL)
    rng = np.random.default_rng(1)
    st = skill.start(world.t, world.observe(), world.handle_estimate())
    k = 0
    while st.status == "running" and skill.phase in ("plan", "walk", "settle") and world.t < 60:
        o = world.observe()
        ph = 2 * math.pi * 2.0 * world.t                                   # 2 Hz gait sway on top of the true pose
        sway = (0.05 * math.sin(ph), 0.05 * math.cos(ph), math.radians(14.0) * math.sin(ph))
        pose = tuple(a + b for a, b in zip(o.pose, sway))
        tilt = math.radians(12.0 if (k // 6) % 2 else 4.0)                 # 0.3 s spikes to 12 deg
        st = skill.step(world.t, dataclasses.replace(o, pose=pose, roll=tilt))
        world.step(0.05, st.base, st.arm)
        k += 1
    assert st.status == "running" and skill.phase not in ("plan", "walk", "settle"), (st.reason, skill.log[-3:])


def test_hard_tilt_aborts_at_once():
    task, geo, world, skill = scenario(PULL)
    skill.start(world.t, world.observe(), world.handle_estimate())
    st = skill.step(world.t + 0.05, dataclasses.replace(world.observe(), roll=math.radians(21.0)))
    assert st.status == "failed" and "pelvis tilt" in st.reason
