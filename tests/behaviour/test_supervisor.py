"""Supervisor state machine (humanoid_arc_bme/behaviour/supervisor.py) against fakes: transitions, refusals, one writer, the gateway rule,
operator stop / damp, exceptions, fail-closed paths. No robot, no DDS, no Isaac."""
from __future__ import annotations

import numpy as np

from fakes import PRONE, SIDE_L, SUPINE, UPRIGHT, make, run, to_lying, to_sonic
from humanoid_arc_bme.behaviour.standup_core import SS
from humanoid_arc_bme.onboard.runtime.groot_controller import build_command_message, build_planner_message

STATUS_KEYS = {"state", "sub_mode", "pose", "plan", "plan_progress", "fall_guard", "sonic", "auto_getup", "last_event", "events", "faults", "t"}


def planner_msg():
    return build_planner_message(1, (1, 0, 0), (1, 0, 0), 0.4)


# ------------------------------------------------------------------ idle, refusals
def test_starts_stopped_then_lying_and_status_fields():
    sup, ns = make()
    assert sup.state == "STOPPED"
    to_lying(sup, ns)
    st = sup.status()
    assert set(st) == STATUS_KEYS
    assert st["pose"] == "supine" and st["plan"] == "getup_back_i2w" and st["sub_mode"] is None and st["plan_progress"] is None
    assert st["fall_guard"] == "disarmed" and st["sonic"] == {"running": False, "pid": None, "gate": None} and st["auto_getup"] is False
    assert ns.link.published == []                        # nothing of ours writes while lying


def test_upright_robot_stays_stopped_and_getup_refused():
    sup, ns = make()
    ns.link.quat = UPRIGHT.copy()
    run(sup, ns, 3.0)
    assert sup.state == "STOPPED"
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "LYING or SETTLE" in rep["error"]


def test_getup_needs_confirm_clear():
    sup, ns = make()
    to_lying(sup, ns)
    for req in ({"op": "getup"}, {"op": "getup", "confirm_clear": False}, {"op": "getup", "confirm_clear": "yes"}):
        rep = sup.handle(req)
        assert not rep["ok"] and "confirm_clear" in rep["error"]
    assert sup.state == "LYING" and not ns.sonic.alive()


def test_plan_choice_by_pose_and_side_refused():
    sup, ns = make()
    to_lying(sup, ns)
    ns.link.quat = PRONE.copy()
    run(sup, ns, 0.1)
    assert sup.status()["plan"] == "getup_front_f3w"
    ns.link.quat = SIDE_L.copy()
    run(sup, ns, 0.1)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "no get-up plan" in rep["error"] and sup.status()["plan"] is None
    ns.link.quat = SUPINE.copy()
    run(sup, ns, 0.1)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert rep == {"ok": True, "plan": "getup_back_i2w"}


def test_chain_refusal_blocks_getup():
    sup, ns = make(chain_refusal="the SONIC deploy binary lacks [stop-gate]")
    to_lying(sup, ns)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "stop-gate" in rep["error"]
    assert any("chain refused" in f for f in sup.status()["faults"]) and not ns.sonic.alive()


def test_foreign_writer_and_stale_lowstate_refuse_getup():
    sup, ns = make()
    to_lying(sup, ns)
    ns.link.foreign += 1
    run(sup, ns, 0.1)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "another program" in rep["error"]
    run(sup, ns, 1.2)
    ns.link.stale = True
    run(sup, ns, 0.1)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "rt/lowstate" in rep["error"]


def test_runner_precheck_refusal_spawns_nothing():
    sup, ns = make()
    to_lying(sup, ns)
    orig = sup.make_runner

    def bad_runner(*a):
        r = orig(*a)
        r.bad = ["motor temperature 91 C >= 90.0"]
        return r
    sup.make_runner = bad_runner
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert not rep["ok"] and "temperature" in rep["error"] and not ns.sonic.alive() and sup.state == "LYING"


# ------------------------------------------------------------------ get-up, hand-over
def test_getup_waits_for_loaded_then_plan_then_handover_then_sonic():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    assert sup.state == "GETUP" and ns.sonic.alive()
    run(sup, ns, 1.0)
    r = ns.runners[-1]
    assert r.started is None and ns.link.published == []          # loading: nothing sent, the plan has not started
    assert sup.status()["plan_progress"] == 0.0 or sup.status()["plan_progress"] is not None
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.2)
    assert r.started is not None and sup.writer == "runner" and len(ns.link.published) > 0
    r.phase = "HOLD_FOR_SONIC"
    run(sup, ns, 0.1)
    assert sup.state == "HANDOVER" and sup.status()["plan_progress"] == 1.0
    r.phase, ns.sonic.gate_touched_ = "RELEASED", True
    r.starter.gate_opened()
    ns.link.quat = UPRIGHT.copy()
    run(sup, ns, 0.04)
    st = sup.status()
    assert st["state"] == "SONIC" and st["sub_mode"] == "walk" and st["fall_guard"] == "armed" and st["sonic"]["gate"] == "open"


def test_deploy_exit_or_timeout_while_loading_aborts_without_sending():
    sup, ns = make({"deploy_load_timeout_s": 5.0})
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["error"] = "[standing-start] ERROR: handover hold: no rt/lowcmd -> exiting (3)"
    run(sup, ns, 0.1)
    assert sup.state == "LYING" and ns.sonic.terminated and ns.link.published == []
    run(sup, ns, 1.5)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    run(sup, ns, 5.2)
    assert sup.state == "LYING" and any("did not load" in f for f in sup.status()["faults"]) and ns.link.published == []


def test_released_without_gate_is_fault_not_sonic():
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.phase, r.exit_code = "RELEASED", 4                 # a foreign writer before the gate (hand-started deploy)
    run(sup, ns, 0.04)
    assert sup.state == "FAULT" and sup.writer is None and sup.guard is None


def test_sonic_never_writes_runner_takes_back_over():
    """Fail closed (v4 refused at the gate / no first command): the runner's silence limit returns it to HOLD_FOR_SONIC with
    gate_failed; the supervisor stays in HANDOVER with the runner as the writer, never enters SONIC, never forwards."""
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.phase, ns.sonic.gate_touched_ = "GATE_OPEN", True
    run(sup, ns, 0.1)
    r.phase, r.gate_failed = "HOLD_FOR_SONIC", True
    ns.sonic.alive_ = False
    ns.sub.inbox.append(planner_msg())
    run(sup, ns, 1.0)
    assert sup.state == "HANDOVER" and sup.writer == "runner" and sup.guard is None
    assert any("did not take over" in e[1] for e in sup.status()["events"])
    assert ns.pub.sent == [m for m in ns.pub.sent if not m.startswith(b"planner") or m == SS.planner_idle_message()]
    assert ns.gateway.forwarded == 0 and ns.gateway.dropped == 1


# ------------------------------------------------------------------ gateway rule
def test_gateway_forwards_only_in_sonic_and_never_stop():
    sup, ns = make()
    to_lying(sup, ns)
    ns.sub.inbox.append(planner_msg())
    run(sup, ns, 0.04)
    assert ns.gateway.forwarded == 0 and ns.gateway.dropped == 1
    sup2, ns2 = make()
    to_sonic(sup2, ns2)
    run(sup2, ns2, 1.7)                                   # past the start sender's window
    n0 = len(ns2.pub.sent)
    m = planner_msg()
    ns2.sub.inbox += [m, build_command_message(False, True, False)]
    run(sup2, ns2, 0.02)
    assert ns2.pub.sent[n0:].count(m) == 1 and ns2.gateway.refused_stop == 1
    assert not any(x.startswith(b"command") and SS.decode(x)[1]["stop"] for x in ns2.pub.sent)
    sup2.handle({"op": "stop"})
    assert sup2.state == "POLICY_HOLD"
    ns2.sub.inbox.append(m)
    run(sup2, ns2, 0.2)
    assert ns2.gateway.forwarded == 1 and ns2.gateway.dropped == 1
    assert ns2.pub.sent[-1] == SS.planner_idle_message()  # SONIC holds on the supervisor's IDLE stream


def test_idle_fill_when_runtime_silent_in_sonic():
    sup, ns = make()
    to_sonic(sup, ns)
    run(sup, ns, 2.0)
    n0 = len(ns.pub.sent)
    run(sup, ns, 1.0)
    idles = [x for x in ns.pub.sent[n0:] if x == SS.planner_idle_message()]
    assert 15 <= len(idles) <= 25                         # 20 Hz
    for _ in range(50):                                   # the runtime streams: no idle fill
        ns.sub.inbox.append(planner_msg())
        run(sup, ns, 0.02)
    assert ns.pub.sent[-1] != SS.planner_idle_message()


# ------------------------------------------------------------------ fall guard, reflex, settle
def test_guard_fire_stop_gate_and_command_same_tick_then_settle():
    sup, ns = make()
    to_sonic(sup, ns)
    g = ns.guards[-1]
    assert g.steps and np.allclose(g.steps[-1][1], 0.3)  # SONIC's last command is the guard's q_cmd
    sup.handle({"op": "sub_mode", "value": "grab"})
    assert sup.status()["sub_mode"] == "grab" and sup.status()["fall_guard"] == "armed"
    n_pub = len(ns.link.published)
    g.fire_at, g.done_at = ns.clock.t + 0.1, ns.clock.t + 3.0
    run(sup, ns, 0.12)
    assert sup.state == "FALL_REFLEX" and ns.sonic.stop_touched_t is not None
    first = [t for t, _ in ns.link.published[n_pub:]][0]
    assert first == ns.sonic.stop_touched_t               # the reflex command in the tick of the touch
    assert "sub-mode grab" in sup.last_event
    run(sup, ns, 0.7)
    assert ns.sonic.terminated == 1                        # stop-gated deploy terminated 0.6 s after the fire
    ns.link.quat = SUPINE.copy()
    run(sup, ns, 2.5)
    assert sup.state == "DAMP"
    run(sup, ns, 2.5)
    st = sup.status()
    assert st["state"] == "SETTLE" and st["plan"] == "getup_back_i2w" and st["fall_guard"] == "done" and sup.writer is None
    n = len(ns.link.published)
    run(sup, ns, 1.0)
    assert len(ns.link.published) == n                     # SETTLE: silent
    assert sup.unsafe_writes == 0
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]       # next get-up from SETTLE


def test_guard_armed_in_policy_hold_under_sonic():
    sup, ns = make()
    to_sonic(sup, ns)
    sup.handle({"op": "stop"})
    assert sup.state == "POLICY_HOLD" and sup.status()["fall_guard"] == "armed"
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.04)
    assert sup.state == "FALL_REFLEX"


def test_no_supervisor_write_while_sonic_writes():
    sup, ns = make()
    to_sonic(sup, ns)
    n = len(ns.link.published)
    run(sup, ns, 3.0)
    assert len(ns.link.published) == n
    sup.writer = "guard"                                   # a bug that would write under SONIC: refused, counted
    assert sup._publish(sup._damping()) is False and sup.unsafe_writes == 1
    assert len(ns.link.published) == n


def test_guard_off_by_override_no_fire_no_reflex():
    sup, ns = make({"fall_guard": False})
    to_sonic(sup, ns)
    assert sup.status()["fall_guard"] == "disarmed" and ns.guards == []


# ------------------------------------------------------------------ operator
def test_stop_and_damp_reach_the_runner_as_keys():
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    sup.handle({"op": "stop"})
    sup.handle({"op": "damp"})
    run(sup, ns, 0.04)
    assert r.keys == ["x", "d"]
    r.phase = "DAMP"
    ns.link.gyro[:] = 1.0                                  # the robot still moves: the runner keeps damping
    run(sup, ns, 0.1)
    assert sup.state == "DAMP" and sup.writer == "runner"
    ns.link.gyro[:] = 0.0
    run(sup, ns, 2.2)                                      # lying still: runner dropped, supervisor damps out, then SETTLE
    assert sup.writer in ("damp", None)
    run(sup, ns, 1.2)
    assert sup.state == "SETTLE" and ns.sonic.terminated


def test_stop_while_loading_aborts():
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    rep = sup.handle({"op": "stop"})
    assert rep["ok"] and sup.state == "LYING" and ns.sonic.terminated and ns.link.published == []


def test_damp_under_sonic_stop_gate_then_damping_same_tick():
    sup, ns = make()
    to_sonic(sup, ns)
    n = len(ns.link.published)
    sup.handle({"op": "damp"})
    assert sup.state == "DAMP" and ns.sonic.stop_touched_t == ns.clock.t
    assert ns.link.published[n][0] == ns.clock.t and np.all(ns.link.published[n][1].kp == 0)


def test_stop_during_reflex_is_only_noted():
    sup, ns = make()
    to_sonic(sup, ns)
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.04)
    sup.handle({"op": "stop"})
    assert sup.state == "FALL_REFLEX" and sup.writer == "guard"


def test_auto_getup_only_when_enabled():
    sup, ns = make()
    to_lying(sup, ns)
    run(sup, ns, 4.0)
    assert sup.state == "LYING"
    assert sup.handle({"op": "auto_getup", "value": True}) == {"ok": True, "auto_getup": True}
    run(sup, ns, 0.1)
    assert sup.state == "GETUP"
    assert not sup.handle({"op": "auto_getup", "value": "on"})["ok"]


def test_bad_ops():
    sup, _ = make()
    assert not sup.handle({"op": "fly"})["ok"]
    assert not sup.handle({"op": "sub_mode", "value": "run"})["ok"]


# ------------------------------------------------------------------ exceptions
def test_exception_while_runner_commands_lying_robot_goes_to_runner_exception_path():
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.raise_tick = True
    run(sup, ns, 0.1)
    assert r.exceptions and np.all(ns.link.published[-1][1].kp == 0)


def test_exception_in_reflex_damps_and_in_sonic_sends_nothing():
    """A failing STATE STEP (the part that makes the command) is the writer's exception path: in the reflex, damping. A failing
    observation sends nothing by itself (third audit): under SONIC nothing, in the reflex the last command stays frozen."""
    sup, ns = make()
    to_sonic(sup, ns)
    n = len(ns.link.published)
    ns.link.raise_latest = True
    run(sup, ns, 0.1)
    assert len(ns.link.published) == n                     # SONIC writes: nothing from us
    ns.link.raise_latest = False
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.04)
    ns.link.raise_latest = True
    run(sup, ns, 0.04)
    assert np.all(ns.link.published[-1][1].kp == 50.0)     # observation lost: the reflex command frozen, not damping
    run(sup, ns, 1.2)
    assert not sup.fatal and sup.state == "FALL_REFLEX" and "observation DOWN" in sup.faults[-1]
    ns.link.raise_latest = False

    def broken(t):
        raise RuntimeError("reflex step bug")
    sup._step_FALL_REFLEX = broken
    run(sup, ns, 0.04)
    assert np.all(ns.link.published[-1][1].kp == 0)        # the command part failed: damping (exception path)
    run(sup, ns, 1.2)
    assert sup.fatal and sup.state == "FAULT"


def test_stale_lowstate_in_sonic_blinds_guard_noted():
    sup, ns = make()
    to_sonic(sup, ns)
    ns.link.stale = True
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.2)
    assert sup.state == "SONIC" and any("blind" in e[1] for e in sup.status()["events"])


def test_runner_damp_ends_when_still_even_if_not_lying():
    """A get-up that damps a half-risen robot (sitting, tilt < 60 deg) ends once the robot is still: DAMP -> STOPPED (not lying, no plan)."""
    from fakes import quat_pitch
    sup, ns = make()
    to_lying(sup, ns)
    sup.handle({"op": "getup", "confirm_clear": True})
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    ns.runners[-1].phase = "DAMP"
    ns.link.quat = quat_pitch(-50)
    run(sup, ns, 2.2)
    run(sup, ns, 1.2)
    st = sup.status()
    assert st["state"] == "STOPPED" and sup.writer is None and st["plan"] is None
