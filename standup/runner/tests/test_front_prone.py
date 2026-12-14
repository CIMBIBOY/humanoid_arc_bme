"""Face-down (prone) plans in getup_scripted.py: layout field scripted.start_pose. Default (supine) keeps "not face up" unchanged."""
import copy
import math

import numpy as np
import pytest

import getup_runner as g
import getup_scripted as gs
from conftest import PRONE, SUPINE, UPRIGHT, RUNNER_DIR, lying, segment, concat, quat_pitch
from test_scripted import make_traj


def _lay(start_pose=None):
    lay = g.load_layout(RUNNER_DIR / "layout_scripted_g1.yaml")
    if start_pose is not None:
        lay.scripted = dict(lay.scripted or {}, start_pose=start_pose)
    return lay


def _bad(lay, quat):
    gs.ScriptedRunner.traj = make_traj()
    link = g.ReplayLink(concat(segment(0, 1.0, np.zeros(29), quat)))
    r = gs.ScriptedRunner(lay, None, link, live=False, verbose=False)
    return r.precheck(link.latest(), 500.0)


def test_default_layout_still_refuses_face_down():
    bad = _bad(_lay(), PRONE)
    assert any("not face up" in b for b in bad), bad
    assert _bad(_lay(), SUPINE) == []


def test_prone_layout_accepts_face_down_within_25_deg_and_refuses_face_up():
    lay = _lay("prone")
    assert _bad(lay, PRONE) == []
    for pitch in (90 - 24, 90 + 24):          # head / feet tilted up to 24 deg from flat
        assert _bad(lay, quat_pitch(pitch)) == [], pitch
    for pitch in (90 - 27, 90 + 27):
        assert any("not face down" in b for b in _bad(lay, quat_pitch(pitch))), pitch
    bad = _bad(lay, SUPINE)
    assert any("not face down" in b for b in bad) and not any("not face up" in b for b in bad), bad


def test_prone_layout_other_checks_stay():
    lay = _lay("prone")
    assert any("not lying" in b for b in _bad(lay, UPRIGHT))
    gs.ScriptedRunner.traj = make_traj()
    link = g.ReplayLink(concat(segment(0, 1.0, np.zeros(29), PRONE, temp=95.0)))
    r = gs.ScriptedRunner(lay, None, link, live=False, verbose=False)
    assert any("temperature" in b for b in r.precheck(link.latest(), 500.0))
    assert any("rate" in b for b in r.precheck(link.latest(), 50.0))


def test_unknown_start_pose_is_refused():
    assert any("start_pose" in b for b in _bad(_lay("sideways"), PRONE))


def test_prone_plan_never_repositions():
    gs.ScriptedRunner.traj = make_traj()
    link = g.ReplayLink(concat(segment(0, 1.0, np.zeros(29), PRONE)))
    r = gs.ScriptedRunner(_lay("prone"), None, link, live=False, verbose=False, reposition="on")
    assert r.reposition_mode == "off"
