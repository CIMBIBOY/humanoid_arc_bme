"""grasp_style "top": the old scripted pick-and-place strategy (IsaacLab timer script, removed) in the onboard skill, on a kinematic stand-in."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec, PickConfig, PickObjectSkill

import test_pick_object as TP

TOP = PickConfig(grasp_style="top", place_offset=(0.10, 0.0, 0.0))
CUP = ObjectSpec("cylinder", (0.35, -0.20, 0.85), radius_m=0.035, height_m=0.10)      # ~6 cm above the pelvis (S1 waist roll range)
SBOX = ObjectSpec("box", (0.35, -0.20, 0.85), size_m=(0.05, 0.05, 0.10))             # the old demo's 5 x 5 x 10 cm box


class TopWorld(TP.World):
    """The stand-in with the top-style hand: the object is captured when the commanded fingers close (index >= 0.8 rad) with the object
    centre within 1.5 cm of the pocket the skill planned (`skill`, set after construction); a captured object stalls the fingers at 0.6 rad
    (short of the 0.9 target)."""

    skill = None

    def step(self, dt, arm):
        if arm is not None:
            tgt = dict(zip(TP.UPPER_BODY_JOINTS, arm.body))
            tgt.update(zip(TP.LEFT_HAND_JOINTS, arm.left))
            tgt.update(zip(RIGHT_HAND_JOINTS, arm.right))
            for n, v in tgt.items():
                d = min(1.0, dt / 0.1) * (v - self.j[n])
                self.j[n] += max(-self.rate * dt, min(self.rate * dt, d))
            cmd_index = float(dict(zip(RIGHT_HAND_JOINTS, arm.right))["right_hand_index_0_joint"])
        else:
            cmd_index = 0.0
        q = np.array([self.j[n] for n in TP.CHAIN_R])
        pocket = getattr(self.skill, "pocket", None)
        if pocket is None:                                      # not planned yet: nothing can be captured
            self.t += dt
            return
        pk, _ = self._contact(self.kr, q, np.asarray(pocket), self.bias)
        if not self.engaged and cmd_index >= 0.8 and np.linalg.norm(pk - self.c) < 0.015:
            self.engaged, self.off = True, self.c - pk
        if self.engaged and cmd_index < 0.3:
            self.engaged = False
        if self.engaged:
            self.c = pk + self.off
            for n in RIGHT_HAND_JOINTS[3:]:
                self.j[n] = min(self.j[n], 0.6)                 # the object blocks index / middle
        self.t += dt


@pytest.mark.parametrize("obj", [CUP, SBOX], ids=["cup", "small_box"])
def test_top_grasp_picks_lifts_and_places(obj):
    w = TopWorld(obj)
    sk = PickObjectSkill(obj, TOP, TP.LIM)
    w.skill = sk
    z0 = w.c[2]
    lifted = [0.0]

    def hook(w_, s):
        lifted[0] = max(lifted[0], w_.c[2] - z0)
        return False
    st, steps = TP.run(sk, w, hook)
    assert st.status == "succeeded", (st.reason, sk.log[-5:])
    assert TP.phases(steps)[:6] == ["ready", "pregrasp", "approach", "close", "lift", "place"]
    assert sk.plan_info["grasp"] == "top" and lifted[0] >= 0.05
    assert np.linalg.norm(w.c[:2] - (np.array(obj.center[:2]) + (0.10, 0.0))) < 0.03 and not w.engaged
    closes = [s.arm.right for s in steps if s.phase == "close" and s.arm is not None]
    assert np.allclose(closes[-1], TOP.top_grip_q)                         # the fixed finger angles of the old demo


def test_top_grasp_closes_on_nothing_retries_then_aborts_with_open_hand():
    w = TopWorld(CUP)
    w.c = w.c + np.array([0.0, 0.06, 0.0])                                  # the object is not where the skill thinks
    sk = PickObjectSkill(CUP, TOP, TP.LIM)
    w.skill = sk
    st, steps = TP.run(sk, w)
    assert st.status == "failed" and "closed on nothing" in st.reason and "short of the grip target" in st.reason
    assert TP.phases(steps).count("close") == 2 and TP.phases(steps)[-1] == "home" and st.arm is None


def test_top_grasp_never_closes_unaligned():
    w = TopWorld(CUP)
    sk = PickObjectSkill(CUP, PickConfig(grasp_style="top", close_align_tol_m=0.0005), TP.LIM)
    w.skill = sk
    st, steps = TP.run(sk, w)
    assert st.status == "failed" and "not aligned" in st.reason and not w.engaged


def test_top_grasp_object_lost_while_lifted_holds_and_reports():
    w = TopWorld(SBOX)
    sk = PickObjectSkill(SBOX, TOP, TP.LIM)
    w.skill = sk

    def hook(w_, s):
        if s.phase == "lift" and w_.engaged:
            w_.engaged = False
            for n in RIGHT_HAND_JOINTS[3:]:
                w_.j[n] = 0.9                                                 # the fingers close fully: nothing in the hand
        return False
    st, steps = TP.run(sk, w, hook)
    assert st.status == "failed" and "object lost" in st.reason and st.arm is not None


def test_top_style_is_opt_in_and_validated():
    assert PickConfig().grasp_style == "side"
    with pytest.raises(ValueError):
        PickObjectSkill(CUP, PickConfig(grasp_style="sideways"), TP.LIM)
    two = ObjectSpec("box", (0.36, 0.0, 0.85), size_m=(0.20, 0.26, 0.15))
    sk = PickObjectSkill(two, PickConfig(grasp_style="top"), TP.LIM)       # a two-hand box keeps the two-hand path
    assert sk.two_hand and not sk._top


def test_plans_for_sonic_hold_the_waist_pitch():
    """SONIC does not follow a commanded waist pitch: with waist_pitch_tracked=False every planned pose keeps it within the hold band."""
    from humanoid_arc_bme.onboard.g1_layout import WAIST_JOINTS
    cfg = dataclasses.replace(TOP, waist_pitch_tracked=False)
    cup = ObjectSpec("cylinder", (0.42, -0.18, 0.81), radius_m=0.035, height_m=0.10)
    w = TP.World(cup)
    sk = PickObjectSkill(cup, cfg, TP.LIM)
    assert sk._plan(w.obs()) == ""
    i = WAIST_JOINTS.index("waist_pitch_joint")
    assert abs(sk._seed["right"][i]) <= cfg.waist_pitch_hold_rad + 1e-6


def test_a_cylinder_out_of_reach_with_the_heading_wrist_is_reached_with_a_turned_wrist():
    """With the waist pitch held the top grasp's reach is a thin band; a cylinder grasps the same from any wrist yaw, so the plan turns it."""
    cup = ObjectSpec("cylinder", (0.44, -0.22, 0.81), radius_m=0.035, height_m=0.10)
    heading_only = dataclasses.replace(TOP, waist_pitch_tracked=False, top_wrist_yaw_rad=(0.0,))
    assert PickObjectSkill(cup, heading_only, TP.LIM)._plan(TP.World(cup).obs()) != ""
    sk = PickObjectSkill(cup, dataclasses.replace(TOP, waist_pitch_tracked=False), TP.LIM)
    assert sk._plan(TP.World(cup).obs()) == ""
    assert sk.plan_info["wrist_yaw_deg"] != 0.0
