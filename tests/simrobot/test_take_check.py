"""take_check: the showcase take's chain checks on synthetic logs."""
import numpy as np

from humanoid_arc_bme.isaac import take_check as TC

GOOD_LOG = """
[behaviour GETUP] LYING -> GETUP (operator)
[behaviour HANDOVER] GETUP -> HANDOVER
[behaviour SONIC] HANDOVER -> SONIC
sub-mode walk
sub-mode grab
sub-mode walk
[behaviour FALL_REFLEX] SONIC -> FALL_REFLEX
[behaviour DAMP] FALL_REFLEX -> DAMP
[behaviour SETTLE] DAMP -> SETTLE
[behaviour GETUP] SETTLE -> GETUP
[behaviour HANDOVER] GETUP -> HANDOVER
[behaviour SONIC] HANDOVER -> SONIC
sub-mode grab
sub-mode walk
[behaviour FALL_REFLEX] SONIC -> FALL_REFLEX
[behaviour DAMP] FALL_REFLEX -> DAMP
[behaviour SETTLE] DAMP -> SETTLE
[behaviour GETUP] SETTLE -> GETUP
[behaviour HANDOVER] GETUP -> HANDOVER
[behaviour SONIC] HANDOVER -> SONIC
"""


def test_a_full_two_cycle_log_passes_the_supervisor_and_grab_checks():
    assert TC.check_supervisor(TC.transitions(GOOD_LOG), 2)[0]
    assert TC.check_grab(TC.sub_modes(GOOD_LOG), 2)[0]


def test_an_overrun_damping_or_a_missing_fall_fails():
    bad = GOOD_LOG.replace("[behaviour DAMP] FALL_REFLEX -> DAMP\n", "[behaviour DAMP] GETUP -> DAMP\n", 1)
    ok, msg = TC.check_supervisor(TC.transitions(bad), 2)
    assert not ok and "GETUP" in msg


def _obj_rows(path_xyz):
    rows = np.zeros((len(path_xyz), 7))
    rows[:, :3] = path_xyz
    rows[:, 3] = 1.0                                     # upright quaternion (w=1)
    return rows


def test_a_picked_and_placed_object_counts_but_a_dropped_one_does_not():
    n = 50
    t = np.linspace(0, 10, n)
    up = np.r_[np.full(10, 0.80), np.full(30, 0.95), np.full(10, 0.80)]
    placed = _obj_rows(np.c_[np.linspace(0.5, 1.5, n), np.zeros(n), up])
    dropped = _obj_rows(np.c_[np.linspace(0.5, 1.5, n), np.zeros(n), np.r_[np.full(10, 0.80), np.full(30, 0.95), np.full(10, 0.04)]])
    still = _obj_rows(np.c_[np.full(n, 3.0), np.zeros(n), np.full(n, 0.8)])
    moves = TC.object_moves(t, np.c_[placed, dropped, still], ["a", "b", "c"])
    assert [m["id"] for m in moves] == ["a", "b"]
    ok, msg = TC.check_objects(moves, 1)
    assert ok and "placed upright on a support 1" in msg
    assert not TC.check_objects(moves, 2)[0]


def test_timeline_needs_every_step_ok_and_a_replan():
    tl = [{"step": "nav_c1", "result": "ok", "detail": "SUCCEEDED, replans 2"}, {"step": "pick_c1", "result": "ok", "detail": ""}]
    assert TC.check_timeline(tl)[0]
    assert not TC.check_timeline([{"step": "nav_c1", "result": "ok", "detail": "SUCCEEDED, replans 0"}])[0]
    assert not TC.check_timeline(tl + [{"step": "place_c1", "result": "failed", "detail": ""}])[0]


def test_the_session_shutdown_after_the_take_is_not_part_of_it():
    log = GOOD_LOG + "[behaviour POLICY_HOLD] SONIC -> POLICY_HOLD (operator stop: runtime commands no longer forwarded)\n" \
                     "[behaviour DAMP] POLICY_HOLD -> DAMP (operator damp: SONIC stop-gated)\n"
    assert TC.check_supervisor(TC.transitions(log), 2)[0]
