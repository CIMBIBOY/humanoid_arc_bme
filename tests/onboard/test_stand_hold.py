"""STAND HOLD (user requirement 2026-11-27): SONIC cannot get up after a fall, so our layer never cuts the robot loose. Every way out of
ARMED (STOP, disarm, deadman, tilt trip, fault / tick exception, controller exception, stalled loop, damp request) ends in the IDLE planner
message streamed at ~20 Hz with no upper-body / hand fields and never the deploy's stop control, until the operator arms again."""
from __future__ import annotations

import pytest

from humanoid_arc_bme.onboard.runtime import groot_controller as G
from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import DEFAULT_LIMITS
from tests.onboard.test_operator_runtime import arm, make, release_once, run


def _groot(tx, **kw):
    return G.GrootPlannerController(tx, enabled=True, threaded=False, limits=load_limits(DEFAULT_LIMITS), **kw)


def _armed_rt(tmp_path, **kw):
    tx = G.FakeTransport()
    holder = {}

    def factory():
        holder["c"] = _groot(tx, clock=lambda: clock.t, **kw)
        return holder["c"]
    rt, clock, _ = make(tmp_path, controllers={"groot": factory})
    holder["c"] = rt.controller
    run(rt, clock, 1.2)
    assert arm(rt)[0], rt.preflight()
    release_once(rt, clock)
    run(rt, clock, 0.5, hb=(0.15, 0.0, 0.0), held=True)
    return rt, clock, tx


def _assert_stand_hold(rt, clock, tx, seconds=3.0, hb_hz=10.0):
    n0 = len(tx.sent)
    run(rt, clock, seconds, hb_hz=hb_hz)
    after = [G.decode_message(m) for m in tx.sent[n0:]]
    assert after, "nothing streamed"
    assert all(t == "planner" and f["mode"] == G.MODE_IDLE and f["movement"] == (0.0, 0.0, 0.0) for t, f in after)
    assert not any("upper_body_position" in f or "left_hand_joints" in f or "right_hand_joints" in f for _, f in after)
    assert not any(t == "command" and f.get("stop") for t, f in (G.decode_message(m) for m in tx.sent))
    rate = len(after) / seconds
    assert 18.0 <= rate <= 22.0, rate                                    # ~20 Hz, no silence after 1 s
    st = rt.status()
    assert st["stand_hold"] and "STAND HOLD" in st["stand_message"] and "inhibited" in st["stand_message"]


@pytest.mark.parametrize("trigger", ["stop", "disarm", "deadman", "tilt", "tick_exception", "controller_exception", "damp"])
def test_every_way_out_of_armed_ends_in_stand_hold(tmp_path, trigger):
    rt, clock, tx = _armed_rt(tmp_path)
    if trigger == "stop":
        rt.stop("test")
    elif trigger == "disarm":
        rt.disarm("test")
    elif trigger == "deadman":
        run(rt, clock, 1.0, hb=None)                                    # the UI goes silent
    elif trigger == "tilt":
        rt._tilt = lambda: 25.0
        run(rt, clock, 0.1, hb=(0.15, 0.0, 0.0), held=True)
    elif trigger == "tick_exception":
        rt._obstacle_stage = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        run(rt, clock, 0.1, hb=(0.15, 0.0, 0.0), held=True)
    elif trigger == "controller_exception":
        def bad(*a, **k):
            raise RuntimeError("planner exploded")
        rt.controller.step = bad
        run(rt, clock, 0.1, hb=(0.15, 0.0, 0.0), held=True)
    elif trigger == "damp":
        assert "stand hold" in rt.damp()
    assert not rt.sup.armed
    if trigger == "tilt":
        rt._tilt = lambda: 2.0
    _assert_stand_hold(rt, clock, tx, hb_hz=10.0 if trigger != "deadman" else 0.0)


def test_stalled_control_loop_keeps_streaming_idle_from_the_sender():
    tx = G.FakeTransport()
    c = _groot(tx, clock=lambda: 0.0, step_deadline_s=0.15)
    c.on_arm(0.0, None)
    c._ub = {"body": [0.0] * 17, "left": [0.0] * 7, "right": [0.0] * 7}     # arm / hand control active when the loop stalls
    c.step(0.05, 0.05, None, (0.3, 0.0, 0.0))
    for k in range(1, 61):                                               # the loop never steps again: 3 s
        c.pump(0.05 + 0.05 * k)
    msgs = [G.decode_message(m) for m in tx.sent[2:]]
    idle = [f for t, f in msgs if t == "planner" and f["mode"] == G.MODE_IDLE]
    assert len(idle) >= 55 and c.stand_hold and "silent" in c.fault()
    # Operator 2026-12-15 (commit 240bc8d, "arms stay up on disarm"): arms a task had out STAY where they are in every stand hold (disarm, STOP,
    # a stalled loop): the last targets keep streaming with the IDLE messages until "arms down" (lower_arms). Only the walk is released at once.
    assert all("upper_body_position" in f for f in idle) and c._ub is not None
    c.lower_arms()
    assert c._ub is None


def test_stand_hold_ignores_arm_commands_and_ends_only_by_arming_or_shutdown():
    tx = G.FakeTransport()
    c = _groot(tx, clock=lambda: 0.0)
    c.on_arm(0.0, None)
    c.on_disarm(0.1, "test")
    c.set_upper_body([0.1] * 17, [0.0] * 7, [0.0] * 7)                  # ignored in stand hold
    c.pump(0.2)
    assert "upper_body_position" not in G.decode_message(tx.sent[-1])[1] and c._ub_goal is None
    c.on_arm(1.0, None)
    assert not c.stand_hold
    c.on_disarm(1.1, "test")
    c.shutdown_stand_hold()
    n = len(tx.sent)
    for k in range(10):
        c.pump(1.2 + 0.05 * k)
    assert len(tx.sent) == n                                             # explicit shutdown: silence (deploy -> IDLE after 1 s)
    burst = _groot(G.FakeTransport(), clock=lambda: 0.0, stand_on_disarm="burst")
    assert not burst.stand_hold
    with pytest.raises(ValueError):
        _groot(G.FakeTransport(), stand_on_disarm="limp")


def test_rearm_needs_the_same_preflight(tmp_path):
    rt, clock, tx = _armed_rt(tmp_path)
    rt.stop("test")
    run(rt, clock, 0.5)
    with pytest.raises(PermissionError):
        arm(rt)                                                          # a latched STOP still needs Reset STOP first
    rt.reset_stop()
    rt._tilt = lambda: 25.0
    run(rt, clock, 0.3)
    assert [c for c in rt.preflight() if c.name == "upright"][0].status == "fail" and rt.status()["stand_hold"]
    rt._tilt = lambda: 2.0
    run(rt, clock, 1.0)
    assert arm(rt)[0] and not rt.status()["stand_hold"] and not rt.controller.stand_hold   # same preflight, then the hold ends


def test_the_deploy_stop_control_is_never_sent():
    tx = G.FakeTransport()
    c = _groot(tx, clock=lambda: 0.0, allow_control_stop=True)          # even with the old flag
    c.on_arm(0.0, None)
    c.damp(0.1)
    c.emergency_stop(0.2)
    assert not any(t == "command" and f.get("stop") for t, f in (G.decode_message(m) for m in tx.sent))
    import inspect
    src = inspect.getsource(G)
    assert "build_command_message(False, True" not in src


def test_arms_down_eases_the_arm_down_and_a_task_that_sends_nothing_does_not_make_it_jump():
    tx = G.FakeTransport()
    c = _groot(tx, clock=lambda: 0.0)
    c.on_arm(0.0, None)
    raised = [0.0] * 3 + [-0.9, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] + [-0.9, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    c._ub = {"body": list(raised)}
    hang = [0.0] * 14
    c.lower_arms(hang)
    assert c._ub is not None and c._lower is not None            # nothing is dropped at once
    t = 0.0
    shoulder = []
    for _ in range(40):                                          # 4 s at 10 Hz: the task loop says "nothing to send" every tick
        t += 0.1
        c.release_upper_body()
        with c._lock:
            c._lower_step(t)
        if c._ub is not None:
            shoulder.append(c._ub_goal["body"][3] if c._ub_goal else None)
    goals = [g for g in shoulder if g is not None]
    assert goals and all(abs(b - a) <= 0.2 * 0.1 + 1e-9 for a, b in zip(goals, goals[1:]))   # never faster than LOWER_RAD_S
    assert goals[-1] > goals[0]                                   # and it moves, up from -0.9 towards 0


def test_arms_down_without_a_pose_or_without_arms_out_lets_go_at_once():
    c = _groot(G.FakeTransport(), clock=lambda: 0.0)
    c.on_arm(0.0, None)
    c._ub = {"body": [0.0] * 17}
    c.lower_arms()
    assert c._ub is None and c._lower is None
    c.lower_arms([0.0] * 14)                                      # nothing held: nothing to ease
    assert c._lower is None
