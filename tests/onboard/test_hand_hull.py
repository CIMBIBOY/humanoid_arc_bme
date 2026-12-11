"""Pocket solver on the measured Dex3 hand (config/dex3_right_hand_hull.json)."""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_arc_bme.onboard.manipulation import hand_hull as HH
from humanoid_arc_bme.onboard.skills.pick_object import HAND_HULL_PATH, pocket_for

HULL = HH.load_hull(HAND_HULL_PATH)
CUP = HH.Footprint(0.10, radius_m=0.035)


def _feasible(fp, centre):
    ok, _ = HH._feasibility(HULL, fp, np.array([centre], float), 0.006, 0.75, 120.0)
    return bool(ok[0])


def test_hull_file_has_the_open_hand_and_all_fingers():
    assert HULL.closures[0] == 0.0 and HULL.closures[-1] == 1.0
    for links in HH.FINGERS.values():
        assert all(ln in HULL.points[0] for ln in links)


def test_old_box_pocket_hits_a_cup_on_the_way_down():
    """Isaac 2026-12-11 (f1_si_cup_top_d42): with the old demo's pocket the descending open hand pushed the 7 cm cup 5 cm and tipped it."""
    assert not _feasible(CUP, (0.12, 0.045, 0.0))


@pytest.mark.parametrize("fp", [CUP, HH.Footprint(0.10, radius_m=0.04), HH.Footprint(0.10, half_xy=(0.025, 0.025))], ids=["cup35", "mug40", "box5"])
def test_solved_pocket_is_feasible_with_its_tolerance(fp):
    pk = pocket_for(str(HAND_HULL_PATH), fp)
    assert pk is not None and pk.tolerance_m >= 0.005
    c = np.array(pk.centre)
    for d in np.eye(3):                                   # the tolerance holds in every axis direction
        for s in (-1, 1):
            assert _feasible(fp, c + s * pk.tolerance_m * d)


def test_too_big_an_object_has_no_pocket():
    assert pocket_for(str(HAND_HULL_PATH), HH.Footprint(0.10, radius_m=0.09)) is None


def test_box_footprint_turns_with_yaw():
    fp0, fp90 = HH.Footprint(0.1, half_xy=(0.05, 0.01)), HH.Footprint(0.1, half_xy=(0.05, 0.01), yaw_rad=np.pi / 2)
    p = np.array([[0.0, 0.03]])
    assert fp0.signed_distance(p)[0] > 0 > fp90.signed_distance(p)[0]
