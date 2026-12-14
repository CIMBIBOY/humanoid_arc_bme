"""Opt-in supine gate of face-down plans (layout scripted.supine_gate): at the end of the 'roll' phase the robot must lie on its back, else the plan
aborts. Default off: nothing changes."""
import numpy as np

import getup_runner as g
import getup_scripted as gs
from conftest import PRONE, SUPINE, RUNNER_DIR, lying, segment, concat
from test_scripted import make_traj


def test_helper_window_and_threshold():
    f = gs.supine_gate_abort
    assert f(10, -1, -1.0) is None                      # no roll phase / gate off
    assert f(9, 10, -1.0) is None                       # before the window
    assert f(10, 10, 0.95) is None                      # supine
    assert "not supine" in f(10, 10, -1.0)              # face down at the gate
    assert "not supine" in f(35, 10, 0.2)               # on its side, still in the window (25 rows)
    assert f(36, 10, -1.0) is None                      # after the window: the plan is on its own
    assert f(10, 10, 0.89) is not None and f(10, 10, 0.9) is None


def _traj():
    tr = make_traj(T=300, floor_rows=200)
    tr["phase_names"] = ["roll", "stand"]
    return tr


def _lay(gate, start_pose=None):
    lay = g.load_layout(RUNNER_DIR / "layout_scripted_g1.yaml")
    sc = dict(lay.scripted or {})
    if start_pose:
        sc["start_pose"] = start_pose
    if gate is not None:
        sc["supine_gate"] = gate
    lay.scripted = sc
    return lay


def _run(lay, quat):
    tr = _traj()
    gs.ScriptedRunner.traj = tr
    link = g.ReplayLink(concat(segment(0, 14.0, g.SONIC_DEFAULT, quat)), can_command=True)
    r = gs.ScriptedRunner(lay, None, link, live=True, handover=False, verbose=False)
    r.run()
    return r, " | ".join(m for _, m in r.events)


def test_gate_row_is_the_last_roll_row():
    gs.ScriptedRunner.traj = _traj()
    link = g.ReplayLink(concat(segment(0, 1.0, np.zeros(29), SUPINE)))
    assert gs.ScriptedRunner(_lay(True), None, link, live=False, verbose=False).supine_gate_row == 199
    assert gs.ScriptedRunner(_lay(None), None, link, live=False, verbose=False).supine_gate_row == -1


def test_prone_robot_is_stopped_at_the_end_of_the_roll_only_with_the_gate_on():
    _, ev = _run(_lay(True, "prone"), PRONE)
    assert "not supine at the end of the roll" in ev, ev
    _, ev = _run(_lay(None, "prone"), PRONE)
    assert "not supine" not in ev, ev


def test_supine_robot_passes_the_gate():
    _, ev = _run(_lay(True), SUPINE)
    assert "not supine" not in ev, ev
