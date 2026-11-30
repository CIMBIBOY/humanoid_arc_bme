"""skills/pick_object.py against a kinematic stand-in (numpy only): one-hand cup pick and place, two-hand box lift and place, aborts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.g1_layout import (LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS,
                                                WAIST_JOINTS)
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand
from humanoid_arc_bme.onboard.manipulation.kinematics import G1ArmKinematics
from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
from humanoid_arc_bme.onboard.skills.door import DoorObservation, pelvis_transform
from humanoid_arc_bme.onboard.skills.pick_object import LEFT_DEFAULT, ObjectSpec, PickConfig, PickObjectSkill
from humanoid_arc_bme.onboard.geometry import quat_to_matrix

LIM = load_limits(DEFAULT_LIMITS)
CFG = PickConfig()
POSE = (0.0, 0.0, 0.0)
CHAIN_R = WAIST_JOINTS + RIGHT_ARM_JOINTS


class World:
    """Joints follow targets with a lag; a cylinder sticks to the closed right hand when it is in the pocket (fingers stall at 0.6); a box
    sticks between two palms that reach its faces and then holds them apart at its width."""

    def __init__(self, obj: ObjectSpec):
        self.obj = obj
        self.c = np.array(obj.center, float)
        self.j = {n: 0.0 for n in UPPER_BODY_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS}
        for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
            self.j[n] = v
        for n, v in zip(LEFT_ARM_JOINTS, LEFT_DEFAULT):
            self.j[n] = v
        self.kr = G1ArmKinematics("right", use_waist=True, margin_rad=0.11)
        self.hr = Dex3Hand("right")
        self.engaged = False
        self.t = 0.0
        self.tilt = 0.0
        self.rate = 2.0
        self.bias = np.array(CFG.fk_bias)

    def obs(self, stop=False):
        return DoorObservation(self.t, POSE, dict(self.j), math.radians(self.tilt), 0.0, stop)

    def _contact(self, kin, q, pocket, bias):
        R, t = pelvis_transform(POSE, 0.0, 0.0, CFG.pelvis_height_m)
        fk = kin.fk(q)
        return R @ (np.array(fk.position) + bias + quat_to_matrix(fk.quat) @ (np.asarray(pocket) - GS.TOOL_IN_WRIST)) + t, quat_to_matrix(fk.quat)

    def step(self, dt, arm):
        if arm is not None:
            tgt = dict(zip(UPPER_BODY_JOINTS, arm.body))
            tgt.update(zip(LEFT_HAND_JOINTS, arm.left))
            tgt.update(zip(RIGHT_HAND_JOINTS, arm.right))
            for n, v in tgt.items():
                d = min(1.0, dt / 0.1) * (v - self.j[n])
                self.j[n] += max(-self.rate * dt, min(self.rate * dt, d))
            cmd = self.hr.joints_to_closure(arm.right)
        else:
            cmd = 0.0
        q = np.array([self.j[n] for n in CHAIN_R])
        if self.obj.kind == "cylinder":
            pk, _ = self._contact(self.kr, q, GS.pocket_for_radius(self.obj.radius_m, "right", CFG.cyl_pocket_dx_per_r, CFG.cyl_pocket_ky),
                                  self.bias)                                   # the stand-in captures where the skill aims (R23 fit)
            if not self.engaged and cmd >= 0.9 and np.linalg.norm((pk - self.c)[:2]) < 0.015 and abs(pk[2] - self.c[2]) < self.obj.height_m / 2:
                self.engaged, self.off = True, self.c - pk
            if self.engaged and cmd < 0.5:
                self.engaged = False
            if self.engaged:
                self.c = pk + self.off
                if self.hr.joints_to_closure([self.j[n] for n in RIGHT_HAND_JOINTS]) > 0.6:
                    for n, v in zip(RIGHT_HAND_JOINTS, self.hr.closure_to_joints(0.6)):
                        self.j[n] = float(v)
        else:
            kl = G1ArmKinematics("left", use_waist=False, waist=tuple(q[:3]), margin_rad=0.11)
            ql = np.array([self.j[n] for n in LEFT_ARM_JOINTS])
            pr, _ = self._contact(self.kr, q, GS.pocket_for_radius(0.0, "right"), self.bias)
            pl, _ = self._contact(kl, ql, GS.pocket_for_radius(0.0, "left"), self.bias * np.array([1, -1, 1]))
            lat = np.array([0.0, 1.0, 0.0])
            w = self.obj.size_m[1]
            sep = float((pl - pr) @ lat)
            mid = (pl + pr) / 2
            near = np.linalg.norm((mid - self.c)[[0, 2]]) < 0.03
            if not self.engaged and near and sep <= w + 0.01:
                self.engaged, self.off = True, self.c - mid
            if self.engaged and sep > w + 0.02:
                self.engaged = False
            if self.engaged:
                self.c = mid + self.off
                hl = Dex3Hand("left")                               # the box faces block the fingers (R24 grip probe)
                for hand, names in ((self.hr, RIGHT_HAND_JOINTS), (hl, LEFT_HAND_JOINTS)):
                    if hand.joints_to_closure([self.j[n] for n in names]) > 0.05:
                        for n, v in zip(names, hand.closure_to_joints(0.05)):
                            self.j[n] = float(v)
                if sep < w:                                         # the box holds the palms apart: push both back out to its faces
                    for kin, names, p_now, sgn, pocket, bias in ((self.kr, CHAIN_R, pr, -1, GS.pocket_for_radius(0.0, "right"), self.bias),
                                                                 (kl, LEFT_ARM_JOINTS, pl, 1, GS.pocket_for_radius(0.0, "left"), self.bias * np.array([1, -1, 1]))):
                        want = p_now + sgn * lat * (w - sep) / 2
                        qq = np.array([self.j[n] for n in names])
                        fk = kin.fk(qq)
                        R, t = pelvis_transform(POSE, 0.0, 0.0, CFG.pelvis_height_m)
                        tool = R.T @ (want - t) - bias - quat_to_matrix(fk.quat) @ (np.asarray(pocket) - GS.TOOL_IN_WRIST)
                        r = kin.ik(Pose(tuple(tool)), qq, ori_weight=0.0, max_iters=30)
                        for n, v in zip(names, r.q):
                            self.j[n] = float(v)
        self.t += dt


def run(skill, w, hook=None, t_max=120.0):
    st = skill.start(w.t, w.obs())
    steps = [st]
    while st.status == "running" and w.t < t_max:
        stop = bool(hook(w, skill)) if hook else False
        st = skill.step(w.t, w.obs(stop))
        steps.append(st)
        w.step(0.05, st.arm)
    return st, steps


def phases(steps):
    out = []
    for s in steps:
        if not out or out[-1] != s.phase:
            out.append(s.phase)
    return out


CUP = ObjectSpec("cylinder", (0.275, -0.35, 0.80), radius_m=0.035, height_m=0.10)   # the reach sweep's best pose
BOX = ObjectSpec("box", (0.36, 0.0, 0.85), size_m=(0.20, 0.26, 0.15))


def test_cup_pick_and_place():
    w = World(CUP)
    sk = PickObjectSkill(CUP, PickConfig(place_offset=(0.0, 0.05, 0.0)), LIM)
    st, steps = run(sk, w)
    assert st.status == "succeeded", (st.reason, sk.log)
    assert phases(steps) == ["pregrasp", "approach", "close", "lift", "place", "release", "retreat", "home"]
    assert np.linalg.norm(w.c - (np.array(CUP.center) + (0, 0.05, 0))) < 0.03       # put down where asked
    assert not w.engaged and st.arm is None and all(s.base == (0.0, 0.0, 0.0) for s in steps)


def test_box_two_hand_lift_and_place():
    w = World(BOX)
    sk = PickObjectSkill(BOX, PickConfig(), LIM)
    st, steps = run(sk, w)
    assert st.status == "succeeded", (st.reason, sk.log)
    assert "lift" in phases(steps) and "place" in phases(steps)
    lifted = max(s.info.get("err_cm", 0) for s in steps)
    assert lifted < 8.0
    assert abs(w.c[2] - (BOX.center[2] + 0.005)) < 0.03 and not w.engaged


def test_refusals():
    w = World(CUP)
    big = ObjectSpec("cylinder", (0.3, -0.18, 0.8), radius_m=0.06, height_m=0.1)
    assert PickObjectSkill(big, CFG, LIM).start(0.0, w.obs()).status == "failed"
    far = ObjectSpec("cylinder", (1.2, -0.18, 0.8), radius_m=0.03, height_m=0.1)
    st = PickObjectSkill(far, CFG, LIM).start(0.0, w.obs())
    assert st.status == "failed" and "out of reach" in st.reason
    wide = ObjectSpec("box", (0.4, 0.0, 0.85), size_m=(0.2, 0.6, 0.2))
    assert "two-hand span" in PickObjectSkill(wide, CFG, LIM).start(0.0, w.obs()).reason


def test_closed_on_nothing_opens_and_goes_home():
    w = World(CUP)
    moved = ObjectSpec("cylinder", (0.275, -0.29, 0.80), radius_m=0.035, height_m=0.10)   # the skill thinks it is 6 cm off
    w.obj = CUP
    sk = PickObjectSkill(moved, PickConfig(headroom_m=0.0), LIM)          # at the edge of reach: headroom would refuse it at the plan
    st, steps = run(sk, w)
    assert st.status == "failed" and "closed on nothing" in st.reason
    assert phases(steps)[-1] == "home" and st.arm is None


def test_object_lost_while_lifted_holds_and_reports():
    w = World(CUP)
    sk = PickObjectSkill(CUP, CFG, LIM)

    def hook(w_, s):
        if s.phase == "lift" and w_.engaged:
            w_.engaged = False
            for n, v in zip(RIGHT_HAND_JOINTS, w_.hr.closure_to_joints(1.0)):
                w_.j[n] = float(v)
        return False
    st, steps = run(sk, w, hook)
    assert st.status == "failed" and "object lost" in st.reason
    assert st.arm is not None                                        # held where it is: no motion after the failure


def test_stop_and_tilt():
    w = World(CUP)
    sk = PickObjectSkill(CUP, CFG, LIM)
    st, steps = run(sk, w, lambda w_, s: s.phase == "lift")
    assert st.status == "failed" and st.reason == "STOP" and st.arm is not None
    assert 0.6 < Dex3Hand("right").joints_to_closure(st.arm.right) <= 0.6 + PickConfig().hold_overdrive + 1e-6  # still closed on the object, no harder than the cap

    w = World(CUP)
    sk = PickObjectSkill(CUP, CFG, LIM)

    def tilt(w_, s):
        if s.phase == "approach":
            w_.tilt = 16.0                                             # sustained > 15 deg (SONIC sways past 10 deg: not a fault)
        if s.phase == "home":
            w_.tilt = 0.0
        return False
    st, steps = run(sk, w, tilt)
    assert st.status == "failed" and "tilt" in st.reason and phases(steps)[-1] == "home"


def test_small_flat_object_is_a_one_hand_top_grasp():
    """Isaac R18: a glasses-sized box (0.14 x 0.05 x 0.03 m) was refused (outside the two-hand span); now a one-hand top grasp."""
    glasses = ObjectSpec("box", (0.30, -0.30, 0.775), size_m=(0.14, 0.05, 0.03), yaw_rad=1.57)
    sk = PickObjectSkill(glasses, CFG, LIM)
    st = sk.start(0.0, World(glasses).obs())
    assert not sk.two_hand and st.status == "running" and sk.plan_info["grasp"].startswith("top")


def test_floor_pick_is_refused_with_the_reason_and_squat_lowers_for_low_tables():
    floor = ObjectSpec("cylinder", (0.30, -0.30, 0.06), radius_m=0.035, height_m=0.10)
    st = PickObjectSkill(floor, CFG, LIM).start(0.0, World(floor).obs())
    assert st.status == "failed" and "squat posture is not enabled" in st.reason
    st = PickObjectSkill(floor, PickConfig(allow_squat=True), LIM).start(0.0, World(floor).obs())
    assert st.status == "failed" and "not possible with this controller" in st.reason
    low = ObjectSpec("cylinder", (0.275, -0.35, 0.50), radius_m=0.035, height_m=0.10)     # a 0.45 m coffee table
    sk = PickObjectSkill(low, PickConfig(allow_squat=True), LIM)
    st = sk.start(0.0, World(low).obs())
    assert st.status == "running" and sk.phase == "lower", st.reason
    assert sk.posture[0] == 4 and sk.posture[1] == pytest.approx(0.488)
    from humanoid_arc_bme.onboard.runtime import groot_controller as G
    tx = G.FakeTransport()
    c = G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0)
    c.on_arm(0.0, None)
    c.set_posture(sk.posture)
    c.step(0.0, 0.05, None, (0.3, 0.0, 0.0))                                           # walking is refused while lowered
    t, f = G.decode_message(tx.sent[-1])
    assert f["mode"] == 4 and f["height"] == pytest.approx(0.488) and f["movement"] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        c.set_posture((4, 0.10))                                                        # below the posture range
    c.stop(0.1)
    assert c._posture is None                                                           # STOP / disarm: back to standing IDLE


def test_pick_arm_offset_is_absorbed_after_correction():
    """Isaac R18 / R15: SONIC holds the arm a few cm off; the 8 cm abort judges the error after the measured-hand correction."""
    w = World(CUP)
    real = w.step

    def offset_step(dt, arm):                                                           # SONIC-like steady offset on the right arm
        real(dt, arm)
        if arm is not None:
            from humanoid_arc_bme.onboard.pipeline.interfaces import Pose
            q = np.array([w.j[n] for n in CHAIN_R])
            fk = w.kr.fk(q)
            r = w.kr.ik(Pose(tuple(np.array(fk.position) + np.array([0.0, 0.03, -0.04])), fk.quat), q, ori_weight=0.3, max_iters=20)
            for n, v in zip(CHAIN_R, r.q):
                w.j[n] = float(v)
    w.step = offset_step
    sk = PickObjectSkill(CUP, PickConfig(), LIM)
    st, steps = run(sk, w)
    assert "arm error" not in st.reason, st.reason
