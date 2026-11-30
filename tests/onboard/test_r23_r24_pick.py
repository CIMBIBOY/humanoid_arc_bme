"""Isaac R23 (cup closed on nothing with the hand on the skill's pose: pocket geometry) and R24 (two-hand box: left elbow at its limit in the
pregrasp, a lift with the box untouched)."""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.skills.pick_object import ObjectSpec, PickConfig, PickObjectSkill

import test_pick_object as TP


# ------------------------------------------------------------------------------------------------------------------- R23 pocket
def test_pocket_rule_is_unchanged_for_the_bar_and_fitted_for_the_cup():
    assert np.allclose(GS.pocket_for_radius(0.006), GS.POCKET_IN_WRIST)                       # the door's bar
    assert np.allclose(GS.pocket_for_radius(0.006, "right", 0.38, 0.5), GS.POCKET_IN_WRIST)  # any fit leaves the bar alone
    assert np.allclose(GS.pocket_for_radius(0.035), (0.100, 0.049, -0.003))                   # the old rule (defaults)
    cfg = PickConfig()
    p = GS.pocket_for_radius(0.035, "right", cfg.cyl_pocket_dx_per_r, cfg.cyl_pocket_ky)
    old, truth = np.array([0.100, 0.049]), np.array([0.089, 0.063])                          # R23: where the cup really ended up
    assert np.allclose(p[:2], old + (old - truth), atol=0.002)                                 # = the old aim corrected by the offset
    left = GS.pocket_for_radius(0.035, "left", cfg.cyl_pocket_dx_per_r, cfg.cyl_pocket_ky)
    assert left[1] == pytest.approx(-p[1]) and left[0] == pytest.approx(p[0])                 # mirrored palm normal


def test_cup_plan_uses_the_fitted_pocket():
    sk = PickObjectSkill(TP.CUP, PickConfig(), TP.LIM)
    assert sk.start(0.0, TP.World(TP.CUP).obs()).status == "running"
    assert np.allclose(sk.pocket, GS.pocket_for_radius(TP.CUP.radius_m, "right", 0.38, 0.5))
    old = PickObjectSkill(TP.CUP, PickConfig(cyl_pocket_dx_per_r=0.0, cyl_pocket_ky=1.0), TP.LIM)
    old.start(0.0, TP.World(TP.CUP).obs())
    assert np.allclose(old.pocket, (0.100, 0.049, -0.003))                                    # the old rule stays selectable


# ------------------------------------------------------------------------------------------------------------------- R24 box
def test_box_margin_is_diagnostic_by_default_and_the_palm_tilt_search_gains_margin():
    """R24 item 1 was withdrawn (invalid runs): the margin is reported, nothing is refused by default. The palm-tilt candidates (valid R21
    runs: right wrist yaw at its limit) pick the pose with the largest smallest-joint margin."""
    close_high = ObjectSpec("box", (0.26, 0.0, 0.90), size_m=(0.16, 0.25, 0.12))
    level = PickObjectSkill(close_high, PickConfig(box_palm_tilts_deg=(0.0,)), TP.LIM)
    assert level.start(0.0, TP.World(close_high).obs()).status == "running"
    sk = PickObjectSkill(close_high, PickConfig(), TP.LIM)
    assert sk.start(0.0, TP.World(close_high).obs()).status == "running"
    assert sk.plan_info["margin"] > level.plan_info["margin"] + 0.05 and sk.plan_info["palm_tilt_deg"] != 0.0
    st = PickObjectSkill(close_high, PickConfig(box_min_margin=0.4), TP.LIM).start(0.0, TP.World(close_high).obs())
    assert st.status == "failed" and "% of its range" in st.reason


def test_box_grip_is_checked_before_the_lift():
    w = TP.World(TP.BOX)
    sk = PickObjectSkill(TP.BOX, PickConfig(), TP.LIM)
    st, steps = TP.run(sk, w)
    assert st.status == "succeeded", (st.reason, sk.log[-4:])
    ph = TP.phases(steps)
    assert ph.index("grip") == ph.index("approach") + 1 and ph[ph.index("grip") + 1] == "lift"
    probe = [e for e in sk.log if e.get("phase") == "lift"][0]["probe"]
    assert max(probe.values()) < sk.cfg.box_probe_held                                         # the fingers stalled on the box faces


def test_box_not_there_aborts_before_the_lift_with_open_hands():
    w = TP.World(TP.BOX)
    w.c = w.c + np.array([0.0, 0.0, 0.5])                                                      # the box is not where the skill thinks
    sk = PickObjectSkill(TP.BOX, PickConfig(), TP.LIM)
    st, steps = TP.run(sk, w)
    assert st.status == "failed" and "before the lift" in st.reason, st.reason
    ph = TP.phases(steps)
    assert "lift" not in ph and ph[-1] == "home" and st.arm is None
