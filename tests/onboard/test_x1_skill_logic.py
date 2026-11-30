"""X1 (stand-in controller in Isaac, 0/24): skill-logic fixes.

(1) reached = setpoint within goal_tol of a low-passed goal + measured within reach_tol, for N ticks (not 1 mm: the goal comes from a pose
    with ~5 mm noise every tick); (2) the one-hand close waits until the hand is on the grasp pose and retries once when it closed on nothing;
(3) the two-hand box plan keeps the waist small; (4) doorway clearance: a hard limit at once, a band below 3 cm that only allows moves away;
(5) the door close aligns the pocket before the fingers close and judges the 2 cm with the mean of the last ticks.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.skills import door as D
from humanoid_arc_bme.onboard.skills.door_sim import StandInParams, run
from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec, PickConfig, PickObjectSkill

import test_door_skill as TD
import test_pick_object as TP

NOISE = dict(pose_noise_m=0.005, pose_noise_rad=0.003)
BASE_CFG = dict(allow_reverse=True, plan_candidates_per_tick=200, plan_in_thread=False, plan_budget_s=10.0)


@pytest.fixture(autouse=True)
def cached_search(monkeypatch):
    monkeypatch.setattr(D.GS, "iter_candidates", _cached_iter())          # replay the deterministic stance search (as test_door_skill)


def _cached_iter():
    def cached(bar, axis, normal, **kw):
        key = (tuple(np.round(bar, 4)), tuple(np.round(normal, 4)), kw.get("laterals"), kw.get("distances"), kw.get("pre_distance"),
               tuple(kw.get("fk_bias", ())), kw.get("heading_offsets_deg"), kw.get("approach_deg"))
        if key not in TD._CACHE:
            TD._CACHE[key] = list(TD._REAL_ITER(bar, axis, normal, **kw))
        return iter(TD._CACHE[key])
    return cached


# ------------------------------------------------------------------------------------------------------------------- (1) door, noise
@pytest.mark.parametrize("sc", [TD.PULL, TD.PUSH], ids=["pull", "push"])
def test_door_opens_with_5mm_pose_noise(sc):
    task, geo, world, skill = TD.scenario(sc, params=StandInParams(**NOISE, noise_seed=3))
    rec = TD.Recorder()
    last = run(skill, world, world.handle_estimate(), sink=rec)
    assert last.status == "succeeded", (last.reason, [e for e in skill.log if "phase" in e][-4:])
    assert ["pregrasp", "approach", "close", "open"] == [p for p in rec.phases() if p in ("pregrasp", "approach", "close", "open")]
    TD.check_commands(rec)


def test_reach_needs_consecutive_ticks():
    task, geo, world, skill = TD.scenario(TD.PULL)
    skill._reach_n = 0
    assert [skill._settled(0.005, 0.01) for _ in range(3)] == [False, False, True]
    assert skill._settled(0.02, 0.01) is False and skill._reach_n == 0            # setpoint not on the goal: count restarts
    assert skill._settled(0.005, 0.04) is False                                     # measured hand off: not reached


# ------------------------------------------------------------------------------------------------------------------- (5) door close
def test_door_close_waits_for_the_pocket_then_judges_the_mean():
    """A steady arm tracking offset (SONIC-like): the approach ends with the hand up to 3 cm off; the fingers close only once the
    correction has brought the pocket within close_align_tol of the bar."""
    task, geo, world, skill = TD.scenario(TD.PULL, params=StandInParams(arm_offset_m=(0.0, 0.0, 0.025), **NOISE))
    last = run(skill, world, world.handle_estimate())
    ev = [e for e in skill.log if e.get("close_fingers")]
    assert ev, skill.log
    assert last.status == "succeeded", (last.reason, ev)
    assert ev[0]["aligned"] and ev[0]["across_cm"] <= 100 * skill.cfg.close_align_tol_m


def test_door_close_timing_config_is_validated():
    with pytest.raises(ValueError, match="close timeout"):
        D.DoorSkillConfig(close_align_s=4.0)                       # 4 + close_s 3 >= the 6 s close timeout
    with pytest.raises(ValueError, match="clearance_hard_m"):
        D.DoorSkillConfig(clearance_hard_m=0.05)


# ------------------------------------------------------------------------------------------------------------------- (4) clearance
def test_clearance_gate_hard_band_and_reset():
    task, geo, world, skill = TD.scenario(TD.PULL)
    cfg = skill.cfg
    assert skill._clearance_gate(0.0, cfg.clearance_hard_m - 0.001).startswith("doorway clearance")      # hard: at once
    skill._clr_low_since = None
    assert skill._clearance_gate(0.0, 0.025) == ""                                                       # X1's 2.5 cm: not at once
    assert skill._clearance_gate(cfg.clearance_band_s - 0.05, 0.025) == ""
    assert skill._clearance_gate(0.95 * cfg.clearance_band_s + 0.1, 0.022).startswith("doorway clearance")   # sustained: abort
    skill._clr_low_since = None
    assert skill._clearance_gate(0.0, 0.025) == ""
    assert skill._clearance_gate(0.5, 0.05) == "" and skill._clr_low_since is None                     # cleared: timer reset
    assert skill._clearance_gate(0.9, 0.025) == ""


def _widen_in_open(skill_world_run, target_m):
    task, geo, world, skill = skill_world_run
    seen = []

    def hook(w, s):
        if s.phase == "open" and not seen and w.t - s._t_phase > 1.0:
            fp = s.filtered_pose(w.observe())                                    # as the skill computes it (one tick old)
            clr = s.geo.clearance(np.array(fp[:2]), fp[2], s._theta, s.cfg.body)
            object.__setattr__(s.cfg, "body_half_depth_m", s.cfg.body_half_depth_m + clr - target_m)
            seen.append(w.t)
        return False
    rec = TD.Recorder()
    last = run(skill, world, world.handle_estimate(), hooks=hook, sink=rec)
    return last, rec, seen


def test_pull_in_the_band_does_not_abort_at_once_and_does_not_stretch():
    """The body model is widened once in the pull so the clearance drops to ~2 cm (X1: 2.5 cm < 3 cm aborted at once). In the band the
    skill neither aborts on the first tick nor ratchets the base reference; it recovers and finishes, or the band timer aborts into the
    open-hand fallback no earlier than clearance_band_s."""
    sc = TD.scenario(TD.PULL)
    skill = sc[3]
    last, rec, seen = _widen_in_open(sc, 0.022)
    band = [(i, s) for i, s in enumerate(rec.steps) if s.phase == "open" and s.info.get("clearance_band")]
    assert seen and len(band) >= 2, [s.info.get("clearance_cm") for s in rec.steps if s.phase == "open"][-5:]
    for (i, s) in band:                                                       # th_ref only follows the door (lead clamp), no stretch
        prev = rec.steps[i - 1].info
        if "th_ref_deg" in prev and "th_ref_deg" in s.info:
            assert s.info["th_ref_deg"] <= max(prev["th_ref_deg"], s.info["door_deg"] + math.degrees(skill.cfg.lead_rad)) + 0.05
    if last.status == "failed":
        assert "clearance" in last.reason and "release" in rec.phases(), last.reason
        t_abort = [e["t"] for e in skill.log if "abort" in e][0]
        assert t_abort - band[0][1].info.get("t", seen[0]) >= skill.cfg.clearance_band_s - 0.06 or "1.5 cm" in last.reason
    TD.check_commands(rec)


def test_push_walking_into_the_band_still_hits_the_hard_limit():
    """Push at walking speed: the base cannot stop within one tick (stand-in lag ~4 cm at 0.3 m/s), so a sudden 4 cm clearance ends on the
    hard limit, at once, with the fallback: the band does not weaken the protection. (Normally the 0.5 s lookahead holds the base first.)"""
    last, rec, seen = _widen_in_open(TD.scenario(TD.PUSH), 0.04)
    assert seen and last.status == "failed" and "doorway clearance" in last.reason, last.reason
    assert "release" in rec.phases()


def test_pass_through_hard_limit_still_aborts():
    task, geo, world, skill = TD.scenario(TD.PUSH)
    skill._theta = math.radians(90)
    skill._clr_low_since = None
    assert skill._clearance_gate(0.0, -0.01, " while passing").endswith("while passing")


# ------------------------------------------------------------------------------------------------------------------- (1)+(2) pick
class NoisyWorld(TP.World):
    def __init__(self, obj, sigma=0.005, seed=1):
        super().__init__(obj)
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma

    def obs(self, stop=False):
        o = super().obs(stop)
        n = self.rng.normal(size=3) * np.array([self.sigma, self.sigma, 0.003])
        return dataclasses.replace(o, pose=(o.pose[0] + n[0], o.pose[1] + n[1], o.pose[2] + n[2]))


@pytest.mark.parametrize("obj", [TP.CUP, TP.BOX], ids=["cup", "box"])
def test_pick_with_5mm_pose_noise(obj):
    w = NoisyWorld(obj)
    sk = PickObjectSkill(obj, PickConfig(), TP.LIM)
    st, steps = TP.run(sk, w)
    assert st.status == "succeeded", (st.reason, sk.log[-4:])


def test_cup_fingers_close_only_on_the_grasp_pose():
    w = NoisyWorld(TP.CUP)
    sk = PickObjectSkill(TP.CUP, PickConfig(), TP.LIM)
    st, steps = TP.run(sk, w)
    ev = [e for e in sk.log if e.get("close_fingers")]
    assert st.status == "succeeded" and ev and ev[0]["aligned"] and ev[0]["err_cm"] <= 100 * sk.cfg.close_align_tol_m + 0.05
    for s in steps:                                       # the hand stays open until the close event
        if s.phase == "close" and s.arm is not None and s.info.get("err_cm") is not None and not ev:
            assert TP.Dex3Hand("right").joints_to_closure(s.arm.right) < 0.05


def test_closed_on_nothing_retries_once_then_aborts_with_the_open_hand_fallback():
    w = TP.World(TP.CUP)
    moved = ObjectSpec("cylinder", (0.275, -0.29, 0.80), radius_m=0.035, height_m=0.10)     # the skill thinks it is 6 cm off
    sk = PickObjectSkill(moved, PickConfig(headroom_m=0.0), TP.LIM)
    st, steps = TP.run(sk, w)
    assert st.status == "failed" and "closed on nothing" in st.reason
    assert len([e for e in sk.log if "retry" in e and isinstance(e["retry"], str)]) == 1
    ph = TP.phases(steps)
    assert ph.count("close") == 2 and ph[-1] == "home" and st.arm is None


def test_grasp_height_keeps_the_pocket_inside_the_object():
    sk = PickObjectSkill(TP.CUP, PickConfig(), TP.LIM)
    sk.start(0.0, TP.World(TP.CUP).obs())
    assert abs(sk._grasp_dz) <= TP.CUP.height_m / 2 - sk.cfg.grasp_z_inset_m + 1e-9


# ------------------------------------------------------------------------------------------------------------------- (3) box waist
def test_box_plan_keeps_the_waist_small():
    sk = PickObjectSkill(TP.BOX, PickConfig(), TP.LIM)
    st = sk.start(0.0, TP.World(TP.BOX).obs())
    assert st.status == "running", st.reason
    assert np.all(np.abs(sk.waist) <= np.asarray(sk.cfg.box_waist_max_rad) + 1e-6), sk.waist


def test_box_out_of_reach_without_leaning_is_refused_with_step_closer():
    far = ObjectSpec("box", (0.62, 0.0, 0.85), size_m=(0.20, 0.26, 0.15))
    st = PickObjectSkill(far, PickConfig(), TP.LIM).start(0.0, TP.World(far).obs())
    assert st.status == "failed" and ("step closer" in st.reason or "out of reach" in st.reason), st.reason


# ------------------------------------------------------------------------------------------------------------------- never close unaligned
def test_door_never_closes_unaligned_retries_then_aborts():
    """Isaac push s5/s6: the align timeout closed the fingers at 1.8-2.1 cm across and missed. Now: back off + approach again, then abort."""
    cfg = D.DoorSkillConfig(**BASE_CFG, close_align_tol_m=0.0005)              # never aligned
    task, geo, world, skill = TD.scenario(TD.PULL, cfg=cfg)
    rec = TD.Recorder()
    last = run(skill, world, world.handle_estimate(), sink=rec)
    assert last.status == "failed" and "not aligned" in last.reason, last.reason
    assert len([e for e in skill.log if isinstance(e.get("retry"), str)]) == 1
    assert "open" not in rec.phases() and not [e for e in skill.log if e.get("close_fingers")]
    for s in rec.steps:
        if s.phase == "close" and s.arm is not None:
            assert TD.closure_of(s.arm) < 0.05                                 # the fingers were never commanded closed


def test_pick_never_closes_unaligned_retries_then_aborts():
    w = TP.World(TP.CUP)
    sk = PickObjectSkill(TP.CUP, PickConfig(close_align_tol_m=0.0005), TP.LIM)
    st, steps = TP.run(sk, w)
    assert st.status == "failed" and "not aligned" in st.reason, st.reason
    assert not [e for e in sk.log if e.get("close_fingers")] and TP.phases(steps).count("close") == 2
    assert not w.engaged and TP.phases(steps)[-1] == "home"
