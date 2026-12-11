"""Grasp verification, slip / drop while holding, hand-effort cap on STOP, touch-down detection and release ramp of the pick / carry / place
skill (skills/pick_safety.py + skills/pick_object.py), the executor reaction and the guard's carry margin. numpy-only stand-in world."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from humanoid_arc_bme.onboard.g1_layout import RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, WAIST_JOINTS
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.pipeline.interfaces import DepthFrame
from humanoid_arc_bme.onboard.pipeline.runner import PipelineRunner
from humanoid_arc_bme.onboard.skills import pick_safety as PS
from humanoid_arc_bme.onboard.skills.pick_object import PickConfig, PickObjectSkill
from humanoid_arc_bme.onboard.stack import default_runner_config
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, SUCCEEDED
from tests.onboard._depth_render import noisy, render
from tests.onboard.test_door_relaxations import DK, DM, DOWN, Box
from tests.onboard.test_pick_object import BOX, CUP, LIM, World
from tests.onboard.test_pick_wiring import _drive, _executor, _obs
from tests.onboard.test_pipeline_runner import tick_in

HR = Dex3Hand("right")


# ------------------------------------------------------------------ pure helpers
def test_classify_grasp():
    kw = dict(empty_closure=0.95, min_closure=0.10, stable_rate=0.15)
    assert PS.classify_grasp(0.6, 0.0, **kw) == PS.G_HOLDING
    assert PS.classify_grasp(0.6, None, **kw) == PS.G_HOLDING
    assert PS.classify_grasp(0.99, 0.0, **kw) == PS.G_EMPTY            # closed on nothing
    assert PS.classify_grasp(0.05, 0.0, **kw) == PS.G_NOT_CLOSED       # the fingers hardly moved
    assert PS.classify_grasp(0.6, 0.5, **kw) == PS.G_MOVING            # still closing: no verdict
    assert PS.classify_grasp(math.nan, 0.0, **kw) == PS.G_NOT_CLOSED


def _mon():
    return PS.SlipMonitor(warn=0.03, drop=0.05, rate_drop=0.5, rate_s=0.2, baseline_s=0.5)


def test_slip_monitor_levels():
    m = _mon()
    t = 0.0
    for _ in range(12):                                                 # baseline 0.60
        assert m.update(t, 0.60) == PS.S_OK
        t += 0.05
    assert abs(m.baseline - 0.60) < 1e-9
    assert m.update(t, 0.62) == PS.S_OK and m.update(t + 0.05, 0.64) == PS.S_WARN
    assert m.update(t + 0.1, 0.66) == PS.S_DROP
    assert m.update(t + 0.15, 0.60) == PS.S_OK                          # recovered (the skill aborts on the first drop anyway)


def test_slip_monitor_rate_and_nan_and_noise():
    m = _mon()
    for i in range(12):
        m.update(i * 0.05, 0.60 + 0.005 * (-1) ** i)                    # +-5 mm of closure noise never warns
        assert m.level == PS.S_OK
    t = 0.6
    lv = [m.update(t + 0.05 * k, 0.60 + 0.03 * k * 0.05 / 0.05 * 0.5) for k in range(1, 8)]   # 0.6 /s ramp: drop by rate / drift
    assert PS.S_DROP in lv
    assert _mon().update(0.0, math.nan) == PS.S_DROP                    # unreadable grip = not holding
    try:
        PS.SlipMonitor(0.06, 0.05, 0.5, 0.2, 0.5)
        raise AssertionError("warn > drop accepted")
    except ValueError:
        pass


def test_contact_detector():
    d = PS.ContactDetector(0.015, 0.3)
    assert not d.update(0.0, 0.02) and not d.update(0.2, 0.02) and d.update(0.31, 0.02)
    d.reset()
    assert not d.update(0.0, 0.02) and not d.update(0.1, 0.0) and not d.update(0.35, 0.02)   # interrupted: restarts
    assert not d.update(1.0, math.nan)


def test_cap_hand_closure_never_raises_the_command():
    assert PS.cap_hand_closure(1.0, 0.6, 0.25) == 0.85
    assert PS.cap_hand_closure(0.7, 0.6, 0.25) == 0.7                    # already lower: unchanged
    assert PS.cap_hand_closure(0.0, 0.6, 0.25) == 0.0                    # open stays open
    assert PS.cap_hand_closure(1.0, math.nan, 0.25) == 1.0
    assert PS.cap_hand_closure(math.nan, 0.5, 0.25) == 0.0
    assert PS.cap_hand_closure(2.0, 5.0, 0.0) == 1.0


def test_place_target_check():
    kw = dict(min_reach_z_m=-0.25, max_above_pelvis_m=0.25)
    assert PS.check_place_target(0.80, 0.0, 0.788, **kw).ok
    assert not PS.check_place_target(0.2, 0.0, 0.788, **kw).ok           # the floor
    assert "overhead" not in PS.check_place_target(1.2, 0.0, 0.788, **kw).why and not PS.check_place_target(1.2, 0.0, 0.788, **kw).ok
    assert not PS.check_place_target(math.nan, 0.0, 0.788, **kw).ok


# ------------------------------------------------------------------ skill: grasp verification
def test_one_hand_held_needs_a_real_closure():
    sk = PickObjectSkill(CUP, PickConfig(), LIM)
    w = World(CUP)
    for c, want in ((0.0, False), (0.05, False), (0.6, True), (0.97, False)):
        for n, v in zip(RIGHT_HAND_JOINTS, HR.closure_to_joints(c)):
            w.j[n] = float(v)
        assert sk._one_hand_held(w.obs())[0] is want, c


def _to_carry(obj=CUP, **kw):
    w = World(obj)
    sk = PickObjectSkill(obj, PickConfig(carry=True, **kw), LIM)
    st = sk.start(w.t, w.obs())
    while sk.phase != "carry" and st.status == "running" and w.t < 90:
        st = sk.step(w.t, w.obs())
        w.step(0.05, st.arm)
    assert sk.phase == "carry", (sk.phase, st.reason)
    for _ in range(30):                                                  # settle the slip baseline
        st = sk.step(w.t, w.obs())
        w.step(0.05, st.arm)
    assert st.status == "running" and not st.info.get("request_walk_stop")
    return w, sk, st


def _set_closure(w, c):
    for n, v in zip(RIGHT_HAND_JOINTS, HR.closure_to_joints(c)):
        w.j[n] = float(v)


def test_slip_warn_requests_a_walk_stop_and_keeps_holding():
    w, sk, st = _to_carry()
    base = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    w.engaged = False                                                    # world no longer clamps the fingers
    _set_closure(w, base + 0.04)                                         # between warn (0.03) and drop (0.05)
    st = sk.step(w.t, w.obs())
    assert st.status == "running" and st.info["request_walk_stop"] and st.info["event"] == "slip_warn" and st.base == (0.0, 0.0, 0.0)
    assert st.arm is not None and sk.phase == "carry"


def test_slip_drop_holds_the_pose_reports_and_stands():
    w, sk, st = _to_carry()
    last = sk._last_targets
    base = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    w.engaged = False
    _set_closure(w, base + 0.08)                                         # past drop, below "empty": only the slip logic can catch it
    st = sk.step(w.t, w.obs())
    assert st.status == "failed" and "slip" in st.reason and "holding" in st.reason
    assert st.info["stand_hold"] and st.info["request_walk_stop"] and st.base == (0.0, 0.0, 0.0)
    assert st.arm is not None and st.arm.body == last.body              # no new arm motion
    cl = HR.joints_to_closure(st.arm.right)
    assert cl <= base + 0.08 + 0.25 + 1e-6                               # never squeezes more than measured + cap
    st2 = sk.step(w.t + 0.05, w.obs())
    assert st2.status == "failed" and st2.arm == st.arm                  # stays latched, same targets


def test_object_lost_fully_is_still_reported():
    w, sk, st = _to_carry()
    w.engaged = False
    _set_closure(w, 1.0)
    st = sk.step(w.t, w.obs())
    assert st.status == "failed" and st.info["stand_hold"]


def test_stop_while_carrying_caps_the_squeeze_and_moves_nothing():
    w, sk, st = _to_carry()
    held = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    assert HR.joints_to_closure(sk._last_targets.right) > held + 0.3     # normal carry commands 1.0 against a stall at 0.6
    st = sk.step(w.t, w.obs(stop=True))
    assert st.status == "failed" and st.reason == "STOP" and st.info["stand_hold"] and st.base == (0.0, 0.0, 0.0)
    assert HR.joints_to_closure(st.arm.right) <= held + 0.25 + 1e-6
    assert HR.joints_to_closure(st.arm.right) > held                     # still gripping, not open
    assert st.arm.body == sk._last_targets.body


def test_hold_released_failure_is_capped_too():
    w, sk, st = _to_carry()
    held = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    st = sk.step(w.t, w.obs(), paused=True)
    assert st.status == "running" and HR.joints_to_closure(st.arm.right) <= held + 0.25 + 1e-6   # HOLD released: held, capped


def test_carry_overdrive_option_lowers_the_command_and_default_is_off():
    w, sk, st = _to_carry()
    assert HR.joints_to_closure(st.arm.right) > 0.95                      # default 1.0 = unchanged behaviour
    w, sk, st = _to_carry(carry_overdrive=0.3)
    assert HR.joints_to_closure(st.arm.right) <= 0.6 + 0.3 + 1e-6


def test_two_hand_box_slip_warn_and_drop():
    w, sk, st = _to_carry(BOX)
    assert sk.two_hand and not sk.slip_level != "ok"
    # palms open by 1.5 cm then 2.5 cm: warn, then drop (before the old 3 cm box_slip limit)
    import humanoid_arc_bme.onboard.skills.pick_object as PO
    orig = sk._grip_metric
    sk._grip_metric = lambda obs: (orig(obs)[0] + 0.015, *orig(obs)[1:])
    st = sk.step(w.t, w.obs())
    assert st.status == "running" and st.info.get("request_walk_stop")
    sk._grip_metric = lambda obs: (orig(obs)[0] + 0.025, *orig(obs)[1:])
    st = sk.step(w.t + 0.05, w.obs())
    assert st.status == "failed" and "slip" in st.reason and st.info["stand_hold"]
    assert PO.PickConfig().slip_sep_drop_m < PO.PickConfig().box_slip_m


# ------------------------------------------------------------------ skill: place
def test_place_at_refuses_overhead_and_floor():
    w, sk, st = _to_carry()
    assert "above" in sk.place_at(w.t, (0.3, 0.0, 1.20))
    assert "floor" in sk.place_at(w.t, (0.3, 0.0, 0.2))
    assert sk.place_at(w.t, (0.3, 0.05, 0.80)) == ""


class BlockedWorld(World):
    """A surface at object-centre height `block_z`: the arm joints stop (the table holds the object) when the object would sink below it."""

    block_z = -1.0

    def step(self, dt, arm):
        names = [n for n in self.j if "hand" not in n]
        saved, c0 = {n: self.j[n] for n in names}, self.c.copy()
        super().step(dt, arm)
        if self.c[2] < self.block_z:
            for n, v in saved.items():
                self.j[n] = v
            self.c = c0


def _place_run(world, goal, hook=None, t_max=60.0):
    sk = PickObjectSkill(CUP, PickConfig(carry=True), LIM)
    st = sk.start(world.t, world.obs())
    while sk.phase != "carry" and st.status == "running" and world.t < 90:
        st = sk.step(world.t, world.obs())
        world.step(0.05, st.arm)
    assert sk.phase == "carry"
    assert sk.place_at(world.t, goal) == ""
    steps, t_end = [], world.t + t_max
    while st.status == "running" and world.t < t_end:
        if hook:
            hook(world, sk)
        st = sk.step(world.t, world.obs())
        steps.append(st)
        world.step(0.05, st.arm)
    return sk, st, steps


def test_place_releases_on_touch_down_before_the_planned_height_and_does_not_push():
    w = BlockedWorld(CUP)
    z = CUP.center[2]
    goal = (CUP.center[0], CUP.center[1] + 0.05, z)

    def hook(w_, s):
        if s.phase == "place" and getattr(s, "_place_sub", "") == "down":
            w_.block_z = z + 0.03                                        # the surface is 3 cm higher than the operator's point
    sk, st, steps = _place_run(w, goal, hook)
    ev = [e for e in sk.log if "release_on" in e]
    assert ev and ev[0]["release_on"] == "contact", sk.log[-6:]
    lag = float(sk._fk_now(w.obs())["right"][2] - sk._set["right"][2]) if "right" in sk._set else 0.0
    assert lag < 0.04, lag                                               # the setpoint did not run away into the surface
    assert st.status == "succeeded"


def test_place_releases_at_height_without_contact_and_opens_gradually():
    w = World(CUP)
    z = CUP.center[2]
    sk, st, steps = _place_run(w, (CUP.center[0], CUP.center[1] + 0.05, z))
    ev = [e for e in sk.log if "release_on" in e]
    assert ev and ev[0]["release_on"] == "height" and st.status == "succeeded"
    rel = [HR.joints_to_closure(s.arm.right) for s in steps if s.phase == "release" and s.arm is not None]
    assert len(rel) >= 5 and all(a >= b - 1e-9 for a, b in zip(rel, rel[1:])) and rel[0] > 0.5 > rel[-1]   # ramp, not a step


def test_place_waits_while_the_pelvis_is_tilted():
    w = World(CUP)
    z = CUP.center[2]

    def hook(w_, s):
        w_.tilt = 12.0 if s.phase == "place" else 0.0                     # above place_release_max_tilt_deg (8), below the abort (15)
    sk, st, steps = _place_run(w, (CUP.center[0], CUP.center[1] + 0.05, z), hook, t_max=25.0)
    assert not [e for e in sk.log if "release_on" in e] and sk.phase == "place"
    w.tilt = 0.0


def test_release_stuck_hand_fails_holding_the_arm():
    w = World(CUP)
    z = CUP.center[2]

    def hook(w_, s):
        if s.phase == "release":
            _set_closure(w_, 0.8)                                         # the hand will not open
    sk, st, steps = _place_run(w, (CUP.center[0], CUP.center[1] + 0.05, z), hook)
    assert st.status == "failed" and "did not open" in st.reason and st.info["stand_hold"]
    assert not any(s.phase == "retreat" for s in steps)


# ------------------------------------------------------------------ executor
def test_executor_slip_warn_stops_walking_and_keeps_carrying_then_drop_is_reported():
    w = World(CUP)
    ex = _executor()
    out = _drive(ex, w)
    assert out.status.state == SUCCEEDED and ex._carry is not None
    for _ in range(30):
        out = ex.tick(_obs(w), 0.05)
        w.step(0.05, out.arm)
    ex._steps = [("wait",)]
    ex._begin("Go", "wait")                                              # a walk command is running while carrying
    assert ex.busy()
    base = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    w.engaged = False
    _set_closure(w, base + 0.04)
    out = ex.tick(_obs(w), 0.05)
    assert ex.carry_alert == "slip_warn" and ex._carry is not None and not ex.busy()
    assert ex.status.state == FAILED and "walking stopped" in ex.status.message and out.arm is not None
    _set_closure(w, base + 0.09)
    out = ex.tick(_obs(w), 0.05)
    assert ex._carry is None and out.arm is not None and "slip" in ex.status.message and ex.carry_alert == "abort_holding"
    for _ in range(5):                                                   # the arm stays held, nothing walks
        out = ex.tick(_obs(w), 0.05)
        assert out.arm is not None and out.base == (0.0, 0.0, 0.0)


def test_executor_forget_carry_on_disarm():
    w = World(CUP)
    ex = _executor()
    _drive(ex, w)
    assert ex.forget_carry("disarm") is True and ex._carry is None and ex._arm_targets is None and ex.carry_alert == "disarm_dropped"
    assert ex.forget_carry("disarm") is False


# ------------------------------------------------------------------ guard footprint
def _walls(y):
    return [Box(-1.0, 3.0, y, y + 0.1, 2.0), Box(-1.0, 3.0, -y - 0.1, -y, 2.0)]


def _guard(boxes, carry):
    r = PipelineRunner(dataclasses.replace(default_runner_config(), costmap_corridor="footprint", footprint_subtract_inflation=True))
    r.set_carry(carry)
    o = None
    for i in range(12):
        t = i * 0.1
        o = r.tick(tick_in(t, None, cmd=(0.2, 0.0, 0.0), down=DepthFrame(t, noisy(render(DOWN, boxes), i), DK, DM)))
    return o, r


def test_carry_widens_the_guard_footprint():
    o, r = _guard(_walls(0.42), False)
    assert r.footprint_half_width() == r.cfg.footprint_half_width_m and o.command_out[0] > 0.0   # walls at 0.42 m: outside 0.37, passes
    o, r = _guard(_walls(0.42), True)
    assert abs(r.footprint_half_width() - (r.cfg.footprint_half_width_m + r.cfg.carry_extra_half_width_m)) < 1e-9
    assert o.command_out == (0.0, 0.0, 0.0)                              # the carried load makes the same gap a collision
    o, r = _guard(_walls(0.42), True)
    r.set_carry(False)
    assert r.footprint_half_width() == r.cfg.footprint_half_width_m


def test_carry_margin_config_is_validated():
    import pytest
    with pytest.raises(ValueError):
        PipelineRunner(dataclasses.replace(default_runner_config(), carry_extra_half_width_m=0.9))
    with pytest.raises(ValueError):
        PipelineRunner(dataclasses.replace(default_runner_config(), carry_extra_half_width_m=float("nan")))


def _to_place_down(obj=CUP):
    w = World(obj)
    sk = PickObjectSkill(obj, PickConfig(carry=False), LIM)
    st = sk.start(w.t, w.obs())
    while not (sk.phase == "place" and getattr(sk, "_place_sub", "") == "down") and st.status == "running" and w.t < 120:
        st = sk.step(w.t, w.obs())
        w.step(0.05, st.arm)
    assert sk.phase == "place" and sk._place_sub == "down", (sk.phase, st.reason)
    return w, sk, st


def test_a_grip_jump_while_lowering_onto_the_support_is_the_touchdown_not_a_slip():
    """Isaac j1_cup_s10: the table pushed the fingers as the cup met it; the slip monitor aborted with the hand closed over the placed cup."""
    w, sk, st = _to_place_down()
    base = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    w.engaged = False
    _set_closure(w, base + 0.08)                                         # past slip drop
    for _ in range(80):
        st = sk.step(w.t, w.obs())
        if st.status != "running" or sk.phase != "place":
            break
        w.step(0.05, st.arm)
    assert any("slip_as_touchdown" in e for e in sk.log)
    assert st.status == "running" and sk.phase == "release", (sk.phase, st.reason)


def test_a_grip_jump_while_still_above_the_place_is_a_slip():
    w = World(CUP)
    sk = PickObjectSkill(CUP, PickConfig(carry=False), LIM)
    st = sk.start(w.t, w.obs())
    while sk.phase != "place" and st.status == "running" and w.t < 120:
        st = sk.step(w.t, w.obs())
        w.step(0.05, st.arm)
    assert sk.phase == "place" and getattr(sk, "_place_sub", "over") == "over"
    base = HR.joints_to_closure([w.j[n] for n in RIGHT_HAND_JOINTS])
    w.engaged = False
    _set_closure(w, base + 0.08)
    st = sk.step(w.t, w.obs())
    assert st.status == "failed" and "slip" in st.reason
