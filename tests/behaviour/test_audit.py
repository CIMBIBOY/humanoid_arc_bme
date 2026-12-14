"""Regression tests of the 2026-12-15 supervisor audit (items 1-14), each failing on the audited code (integrate-20261215 0b74f7b)."""
from __future__ import annotations

import os
import signal
import socket
import threading
import time
from pathlib import Path

import numpy as np
import zmq

from fakes import SUPINE, UPRIGHT, make, run, to_lying, to_sonic
from humanoid_arc_bme.behaviour import cli
from humanoid_arc_bme.behaviour.client import SubModeReporter
from humanoid_arc_bme.behaviour.control import ControlServer
from humanoid_arc_bme.behaviour.standup_core import G, SS


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def planner_msg():
    from humanoid_arc_bme.onboard.runtime.groot_controller import build_planner_message
    return build_planner_message(1, (1, 0, 0), (1, 0, 0), 0.5)


def fire(sup, ns, done_after=None):
    g = ns.guards[-1]
    g.fire_at = ns.clock.t + 0.02
    g.done_at = None if done_after is None else ns.clock.t + done_after
    run(sup, ns, 0.06)
    assert sup.state == "FALL_REFLEX", sup.status()
    return g


# ------------------------------------------------------------------ 1 exit semantics
def test_1_signal_is_a_stop_and_never_exits_while_sonic_holds_a_standing_robot():
    sup, ns = make()
    to_sonic(sup, ns)
    sup.request_exit()
    run(sup, ns, 1.0)
    assert sup.state == "POLICY_HOLD" and sup.writer == "sonic" and not sup.safe_to_exit()
    assert not sup.handle({"op": "release"})["ok"]                               # needs the explicit confirmation
    assert sup.handle({"op": "release", "confirm_unsupervised": True})["ok"] and sup.safe_to_exit()
    assert "UNSUPERVISED" in sup.faults[-1]


def test_1_exit_after_a_damp_of_a_lying_robot_and_release_refused_when_idle():
    sup, ns = make()
    to_sonic(sup, ns)
    sup.request_exit()
    sup.handle({"op": "damp"})
    ns.link.quat = SUPINE.copy()
    run(sup, ns, 3.0)
    assert sup.state == "SETTLE" and sup.writer is None and sup.safe_to_exit()
    assert not sup.handle({"op": "release", "confirm_unsupervised": True})["ok"]  # nothing to release


def test_1_sighup_ignored_sigint_sigterm_counted():
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        c = {"n": 0}
        cli.install_signals(c)
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        assert c["n"] == 2
    finally:
        for s, h in old.items():
            signal.signal(s, h)


# ------------------------------------------------------------------ 2 control socket, last words
def test_2_control_socket_answers_every_malformed_request():
    ep = f"tcp://127.0.0.1:{free_port()}"
    srv = ControlServer(ep)
    ctx = zmq.Context.instance()

    def ask(send, handler=lambda r: {"ok": True}):
        c = ctx.socket(zmq.REQ)
        c.setsockopt(zmq.LINGER, 0)
        c.setsockopt(zmq.RCVTIMEO, 1000)
        c.connect(ep)
        send(c)
        t0 = time.time()
        while srv.poll(handler) == 0 and time.time() - t0 < 1:
            time.sleep(0.005)
        r = c.recv_json()
        c.close(0)
        return r
    try:
        assert "parts" in ask(lambda c: c.send_multipart([b'{"op":"status"}', b"x"]))["error"]
        assert ask(lambda c: c.send(b"[" * 100000))["ok"] is False                  # RecursionError in the JSON parser
        assert ask(lambda c: c.send(b"\xff\xfe"))["ok"] is False                     # not UTF-8
        assert "ZeroDivisionError" in ask(lambda c: c.send(b'{"op":"status"}'), handler=lambda r: 1 / 0)["error"]
        assert ask(lambda c: c.send(b'{"op":"status"}'), handler=lambda r: {"x": float("nan"), 1j: 1})["ok"] is False   # unserialisable
        assert ask(lambda c: c.send(b'{"op":"status"}'))["ok"] is True               # still serving
    finally:
        srv.close()


class _WordsLink:
    def __init__(self):
        self.pub = []

    def publish(self, cmd):
        self.pub.append(cmd)

    def latest(self):
        return None


def test_2_last_words_follow_decide_estop_whenever_we_write():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    assert sup.writer == "runner" and not sup.fatal                                # not fatal: the audited code sent nothing here
    lk = _WordsLink()
    assert cli.last_words(sup, lk, 0.02, sleep=lambda s: None) == "damp"
    assert len(lk.pub) == int(round(G.QUIT_DAMP_S / 0.02)) and all(np.all(c.kp == 0) for c in lk.pub)
    sup.lying = False                                                             # upright: the RUNNER's last command frozen, then damping
    sup.last_cmd = G.Cmd.damping()                                                # a stale supervisor command (re-audit D) is not used
    lk = _WordsLink()
    assert cli.last_words(sup, lk, 0.02, sleep=lambda s: None) == "hold"
    n_hold = G.GIVE_UP_TICKS_FROZEN                                               # no failing tick behind us: the whole 2 s
    assert all(c is ns.runners[-1].last_cmd for c in lk.pub[:n_hold]) and np.all(lk.pub[-1].kp == 0)
    sup2, ns2 = make()
    to_sonic(sup2, ns2)
    lk = _WordsLink()
    assert cli.last_words(sup2, lk, 0.02, sleep=lambda s: None) == "not the writer" and not lk.pub


# ------------------------------------------------------------------ 3 POLICY_HOLD under SONIC, resume
def test_3_stop_under_sonic_streams_idle_and_resume_forwards_again():
    sup, ns = make()
    to_sonic(sup, ns)
    run(sup, ns, 2.0)
    assert sup.handle({"op": "stop"})["state"] == "POLICY_HOLD"
    f0, n0 = ns.gateway.forwarded, len(ns.pub.sent)
    for _ in range(50):
        ns.sub.inbox.append(planner_msg())
        run(sup, ns, 0.02)
    assert ns.gateway.forwarded == f0 and len(ns.pub.sent) > n0                   # runtime not forwarded, IDLE stream instead
    assert sup.handle({"op": "resume"})["state"] == "SONIC"
    for _ in range(50):
        ns.sub.inbox.append(planner_msg())
        run(sup, ns, 0.02)
    assert ns.gateway.forwarded > f0
    assert not sup.handle({"op": "resume"})["ok"]                                  # only from POLICY_HOLD under SONIC


# ------------------------------------------------------------------ 4 damp without the stop-gate patch
def test_4_nogate_damp_keeps_sonic_the_writer_and_settles():
    sup, ns = make({"fall_guard": False})
    ns.sonic.stop_gate = False
    to_sonic(sup, ns)
    n = len(ns.link.published)
    assert sup.handle({"op": "damp"})["state"] == "DAMP" and sup.writer == "sonic"
    run(sup, ns, 1.2)
    assert sup.exc_streak == 0 and not sup.fatal and sup.unsafe_writes == 0 and len(ns.link.published) == n
    ns.link.quat = SUPINE.copy()
    run(sup, ns, 2.5)
    assert sup.state == "SETTLE" and sup.writer is None and ns.sonic.terminated


# ------------------------------------------------------------------ 5 gate_failed
def test_5_gate_failed_terminates_the_deploy_and_no_unsafe_writes():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.phase = "GATE_OPEN"
    ns.sonic.gate_touched_ = True
    r.starter.gate_opened()
    run(sup, ns, 0.1)
    r.phase, r.gate_failed = "HOLD_FOR_SONIC", True
    run(sup, ns, 0.1)
    assert ns.sonic.terminated and ns.sonic.stop_touched_t is not None and not sup.sonic_may_write()
    sup.handle({"op": "damp"})
    r.phase = "DAMP"
    run(sup, ns, 4.5)
    assert sup.state == "SETTLE" and sup.unsafe_writes == 0


def test_5_sonic_may_write_when_its_lowcmd_arrives_even_without_the_gate():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    assert not ns.sonic.gate_touched_ and not sup.sonic_may_write()
    ns.link.sonic = (np.zeros(29), ns.clock.t)                                    # a deploy writing despite its gate
    assert sup.sonic_may_write()


# ------------------------------------------------------------------ 6 stop gate verification
def test_6_handover_line_required_before_the_plan():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    ns.sonic.flags.update(loaded=1.0, handover_on=False)
    run(sup, ns, 0.1)
    assert sup.state == "LYING" and ns.runners[-1].started is None and "handover] v4 on" in sup.faults[-1]


def _sonic_writes(ns, per_tick=10):
    """SONIC's 500 Hz rt/lowcmd arriving: 10 messages per 20 ms tick."""
    def each():
        ns.link.foreign += per_tick
        ns.link.sonic = (np.zeros(29), ns.clock.t)
    return each


def test_6_sonic_ignoring_its_stop_gate_is_killed_then_the_reflex_continues():
    sup, ns = make()
    to_sonic(sup, ns)
    fire(sup, ns, done_after=3.0)
    ns.sonic.alive_ = True                                                        # the fake's deploy still runs (kill_at not reached)
    n0 = len(ns.link.published)
    run(sup, ns, 0.3, each=_sonic_writes(ns))
    assert ns.sonic.killed == 1 and sup.rogue is not None and "SIGKILL" in sup.faults[-1]
    n1 = len(ns.link.published)
    assert n1 - n0 <= 6 and sup.unsafe_writes == 0                                # silent once seen (grace + 3 messages)
    run(sup, ns, 0.04)                                                            # killed: its rt/lowcmd stops
    assert len(ns.link.published) == n1                                           # still waiting for the quiet time
    run(sup, ns, 0.1)
    assert sup.rogue is None and sup.state == "FALL_REFLEX" and sup.writer == "guard" and len(ns.link.published) > n1


def test_6_a_single_late_sonic_message_does_not_abort_the_reflex():
    sup, ns = make()
    to_sonic(sup, ns)
    fire(sup, ns, done_after=3.0)
    ns.sonic.alive_ = True
    run(sup, ns, 0.12)                                                            # past the grace
    ns.link.foreign += 1
    ns.link.sonic = (np.zeros(29), ns.clock.t)                                    # one delayed DDS delivery
    n0 = len(ns.link.published)
    run(sup, ns, 0.3)
    assert sup.state == "FALL_REFLEX" and sup.rogue is None and not getattr(ns.sonic, "killed", 0)
    assert len(ns.link.published) - n0 == 15 and sup.unsafe_writes == 0          # one reflex command per tick, none refused


def test_6_sonic_never_silent_after_the_kill_faults_and_we_stay_silent():
    sup, ns = make()
    to_sonic(sup, ns)
    fire(sup, ns)
    ns.sonic.alive_ = True
    run(sup, ns, 0.3, each=_sonic_writes(ns))
    n1 = len(ns.link.published)
    run(sup, ns, 1.2, each=_sonic_writes(ns))                                     # still arriving (another writer?)
    assert sup.state == "FAULT" and sup.writer is None and len(ns.link.published) == n1


# ------------------------------------------------------------------ 7 reflex end on an upright robot
def test_7_reflex_timeout_upright_freezes_and_only_the_operator_damps():
    sup, ns = make()
    to_sonic(sup, ns)
    g = fire(sup, ns)
    g.state, g.fire_at = "armed", 1e9                                             # handed back: not a fall; robot stays upright
    run(sup, ns, 21.0)
    assert sup.state == "POLICY_HOLD" and sup.writer == "guard"
    assert np.all(ns.link.published[-1][1].kp == 50.0)                            # frozen reflex command, not damping
    run(sup, ns, 5.0)
    assert sup.state == "POLICY_HOLD" and np.all(ns.link.published[-1][1].kp == 50.0)
    sup.handle({"op": "damp"})
    assert sup.state == "DAMP" and np.all(ns.link.published[-1][1].kp == 0)


# ------------------------------------------------------------------ 8 fall guard over a runner hold
def test_8_guard_fires_while_the_runner_holds_a_standing_robot():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.phase, r.upright = "HOLD_FOR_SONIC", True
    ns.link.quat = UPRIGHT.copy()
    run(sup, ns, 0.1)
    g = ns.guards[-1]
    assert sup.status()["fall_guard"] == "armed" and np.allclose(g.steps[-1][1], 0.05)   # q_cmd = the runner's last command
    g.fire_at = ns.clock.t + 0.02
    run(sup, ns, 0.06)
    assert sup.state == "FALL_REFLEX" and sup.writer == "guard" and r.phase == "RELEASED" and sup.runner is None
    assert np.all(ns.link.published[-1][1].kp == 50.0) and sup.unsafe_writes == 0 and ns.sonic.stop_touched_t is not None


# ------------------------------------------------------------------ 9 sub-mode
def test_9_sub_mode_resets_to_walk_at_every_getup():
    sup, ns = make()
    to_sonic(sup, ns)
    sup.handle({"op": "sub_mode", "value": "grab"})
    fire(sup, ns, done_after=0.5)
    ns.link.quat = SUPINE.copy()
    run(sup, ns, 6.0)
    assert sup.state == "SETTLE"
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"] and sup.sub_mode_req == "walk"


def test_9_reporter_resends_its_value_periodically():
    class C:
        def __init__(self):
            self.n = 0

        def request(self, op, **f):
            self.n += 1
            return {"ok": True}
    c = C()
    rep = SubModeReporter(c, retry_s=0.01, resend_s=0.05)
    rep.report(True)
    time.sleep(0.4)
    assert c.n >= 3                                                               # acknowledged, still re-sent (a restarted supervisor)


# ------------------------------------------------------------------ 10 sim-only knobs
def test_10_sim_only_knobs_need_sim_loopback():
    assert cli.sim_only_refusal({"getup_layout_overrides": {"safety": {"overrun_factor": 4}}})
    assert cli.sim_only_refusal({"sonic": {"exclusive_host": False}})
    assert cli.sim_only_refusal({"sonic": {"exclusive_host": False}, "getup_layout_overrides": {"a": 1}, "sim_loopback": True}) is None
    assert cli.sim_only_refusal({}) is None


# ------------------------------------------------------------------ 11 numbers from the layout and the runner
def test_11_layout_numbers_and_runner_give_up_counts():
    sup, _ns = make()
    sc = G.SafetyCfg()
    assert (sup.dt, sup.stale_s, sup.lying_tilt_deg) == (0.02, sc.stale_s, sc.lying_tilt_deg)
    assert not hasattr(sup, "fire_info") and not hasattr(ControlServer, "served")
    assert sup.give_up_ticks() == G.GIVE_UP_TICKS


# ------------------------------------------------------------------ 13 vendor mode release off the loop
def test_13_vendor_release_never_blocks_the_control_socket():
    sup, ns = make({"vendor_mode_check": True})
    ns.link.vmode = "ai"
    gate = threading.Event()

    def slow_release():
        gate.wait(5)
        return False
    ns.link.release_vendor_mode = slow_release
    to_lying(sup, ns)
    t0 = time.monotonic()
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    assert time.monotonic() - t0 < 0.2
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.2)
    assert sup.getup_phase == "loading" and ns.runners[-1].started is None       # waits for the release
    gate.set()
    time.sleep(0.05)
    run(sup, ns, 0.06)
    assert sup.state == "LYING" and "did not release" in sup.faults[-1] and ns.sonic.terminated


# ------------------------------------------------------------------ 14 single instance
def test_14_single_instance_lock_per_host(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOCK_DIR", tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/elsewhere")                           # third audit: not taken from the environment
    p = cli.lock_path({"run_dir": "/a"})
    assert p == tmp_path / "g1_behaviour.lock" and cli.lock_path({"run_dir": "/b", "control_endpoint": "tcp://127.0.0.1:1"}) == p
    assert cli.lock_path({"sim_loopback": True, "domain": 94}) == tmp_path / "g1_behaviour_sim94.lock"
    a = cli.acquire_lock(p)
    assert a is not None and cli.acquire_lock(p) is None and (p.stat().st_mode & 0o777) == 0o666
    a.close()
    b = cli.acquire_lock(p)
    assert b is not None
    b.close()


def test_14_default_lock_is_fixed_in_tmp():
    assert cli.lock_path({}) == Path("/tmp/g1_behaviour.lock") and cli.deploy_pid_path({}) == Path("/tmp/g1_behaviour.deploy_pid")


def test_14_refused_when_a_port_is_taken():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    port = s.getsockname()[1]
    try:
        free = free_port()
        cfg = {"sonic": {"zmq_port": free_port()}, "sonic_input_endpoint": f"tcp://127.0.0.1:{free}",
               "control_endpoint": f"tcp://127.0.0.1:{port}"}
        taken = cli.ports_taken(cfg)
        assert len(taken) == 1 and "control socket" in taken[0]
        cfg["control_endpoint"] = f"tcp://127.0.0.1:{free_port()}"
        assert cli.ports_taken(cfg) == []
    finally:
        s.close()


# ------------------------------------------------------------------ re-audit A: a fault under SONIC is not a dead end
def _break_link(ns):
    def boom():
        raise RuntimeError("lowstate decode failed")
    ns.link.latest = boom


def test_A_fault_under_sonic_keeps_protecting():
    sup, ns = make()
    to_sonic(sup, ns)
    g = ns.guards[-1]
    real_poll = ns.gateway.poll
    ns.gateway.poll = lambda fwd, t: (_ for _ in ()).throw(RuntimeError("gateway bug"))
    run(sup, ns, 1.2)
    assert sup.state == "FAULT" and sup.degraded and not sup.fatal and sup.writer == "sonic"
    assert sup.status()["faults"] and "SONIC" in sup.status()["faults"][-1]
    n_steps = len(g.steps)
    run(sup, ns, 0.2)
    assert len(g.steps) > n_steps                                                 # the fall guard is still stepped
    ns.gateway.poll = real_poll
    n_idle = len(ns.pub.sent)
    run(sup, ns, 0.5)
    assert len(ns.pub.sent) > n_idle and all(m == SS.planner_idle_message() for m in ns.pub.sent[n_idle:])   # IDLE, nothing forwarded
    assert not sup.handle({"op": "resume"})["ok"] and "resume refused" in sup.handle({"op": "resume"})["error"]
    assert sup.handle({"op": "stop"})["ok"] and sup.state == "FAULT"
    assert not sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    g.fire_at = ns.clock.t + 0.02                                                 # a fall now: the reflex still takes the motors
    run(sup, ns, 0.06)
    assert sup.state == "FALL_REFLEX" and ns.sonic.stop_touched_t is not None and np.all(ns.link.published[-1][1].kp == 50.0)


def test_A_fault_under_sonic_accepts_damp_and_release():
    for op in ("damp", "release"):
        sup, ns = make()
        to_sonic(sup, ns)
        ns.gateway.poll = lambda fwd, t: (_ for _ in ()).throw(RuntimeError("gateway bug"))
        run(sup, ns, 1.2)
        assert sup.state == "FAULT" and sup.writer == "sonic"
        if op == "damp":
            assert sup.handle({"op": "damp"})["state"] == "DAMP" and np.all(ns.link.published[-1][1].kp == 0)
        else:
            assert sup.handle({"op": "release", "confirm_unsupervised": True})["released"] and sup.safe_to_exit()


def test_A_guard_that_keeps_raising_is_reported_down():
    sup, ns = make()
    to_sonic(sup, ns)
    g = ns.guards[-1]
    real = g.step
    g.step = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("guard bug"))
    run(sup, ns, 1.2)
    st = sup.status()
    assert st["fall_guard"] == "DOWN" and "fall guard DOWN" in st["faults"][-1] and sup.state == "SONIC" and sup.exc_streak == 0
    g.step = real                                                                 # transient: the next tick tries again
    run(sup, ns, 0.1)
    assert sup.status()["fall_guard"] == "armed" and sup.guard_errors >= 50


# ------------------------------------------------------------------ re-audit B: stopping a released deploy
class _Tr:
    def __init__(self, peers=1):
        self.peers, self.sent, self.closed = peers, [], False

    def poll_peers(self):
        return self.peers

    def send(self, m):
        self.sent.append(m)

    def close(self):
        self.closed = True


def test_B_sonic_stop_sends_the_deploys_own_stop_and_kills_on_request(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOCK_DIR", tmp_path)
    t = [0.0]
    clk, slp = (lambda: t[0]), (lambda d: t.__setitem__(0, t[0] + d))
    q = dict(sleep=slp, clock=clk, out=lambda m: None)
    tr = _Tr()
    assert cli.sonic_stop({}, transport=tr, **q) == 0
    assert tr.sent and set(tr.sent) == {SS.command_message(False, True, False)} and tr.closed
    sig = []
    cli.deploy_pid_path({}).write_text("77")                                      # recorded by our supervisor at spawn
    assert cli.sonic_stop({}, kill=True, transport=_Tr(0), check_pid=lambda p: None, signal_fn=lambda p, s_: sig.append((p, s_)),
                          alive_fn=lambda p: not sig, **q) == 0
    assert sig == [(77, signal.SIGTERM)]
    stubborn = []
    assert cli.sonic_stop({}, kill=True, pid=78, transport=_Tr(0), check_pid=lambda p: None, signal_fn=lambda p, s_: stubborn.append(s_),
                          alive_fn=lambda p: signal.SIGKILL not in stubborn, **q) == 0
    assert stubborn == [signal.SIGTERM, signal.SIGKILL]


def test_B_sonic_stop_kill_refused_while_a_supervisor_runs_and_for_foreign_pids(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOCK_DIR", tmp_path)
    t = [0.0]
    q = dict(sleep=lambda d: t.__setitem__(0, t[0] + d), clock=lambda: t[0], out=lambda m: None, signal_fn=lambda p, s_: 1 / 0)
    held = cli.acquire_lock(cli.lock_path({}))                                    # a live supervisor
    tr = _Tr()
    assert cli.sonic_stop({}, kill=True, pid=77, transport=tr, check_pid=lambda p: None, **q) == 2 and not tr.sent
    held.close()
    cli.deploy_pid_path({}).unlink(missing_ok=True)
    assert cli.sonic_stop({}, kill=True, transport=_Tr(0), check_pid=lambda p: None, **q) == 1          # nothing recorded: no guessing
    assert cli.sonic_stop({}, kill=True, pid=1, transport=_Tr(0), **q) == 1                             # pid 1 is no g1_deploy of ours
    assert cli.own_deploy(1) and cli.own_deploy(os.getpid()) and cli.own_deploy(2 ** 22 + 1)


# ------------------------------------------------------------------ third audit 1: a non-command part never sends
def _gateway_breaks(ns):
    ns.gateway.poll = lambda fwd, t: (_ for _ in ()).throw(RuntimeError("zmq broke"))


def test_3a_gateway_failure_does_not_cancel_the_reflex():
    sup, ns = make()
    to_sonic(sup, ns)
    _gateway_breaks(ns)
    run(sup, ns, 1.1)
    g = ns.guards[-1]
    g.fire_at, g.done_at = ns.clock.t, 1e9
    n0 = len(ns.link.published)
    run(sup, ns, 0.2)
    assert sup.state == "FALL_REFLEX" and all(np.all(c.kp == 50.0) for _t, c in ns.link.published[n0:])


def test_3a_gateway_failure_does_not_damp_a_healthy_getup():
    sup, ns = make()
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    ns.sonic.flags["loaded"] = 1.0
    run(sup, ns, 0.1)
    r = ns.runners[-1]
    r.phase = "POLICY"
    _gateway_breaks(ns)
    run(sup, ns, 1.5)
    assert r.exceptions == [] and r.phase == "POLICY" and not sup.fatal and "gateway DOWN" in sup.faults[-1]
    assert all(np.all(c.kp == 1.0) for _t, c in ns.link.published[-10:])          # the runner's own commands only


def test_3a_gateway_failure_sends_nothing_while_waiting_for_a_rogue_sonic():
    sup, ns = make()
    to_sonic(sup, ns)
    fire(sup, ns, done_after=3.0)
    ns.sonic.alive_ = True
    _gateway_breaks(ns)
    run(sup, ns, 0.3, each=_sonic_writes(ns))
    assert sup.rogue is not None
    n1 = len(ns.link.published)
    run(sup, ns, 0.04, each=_sonic_writes(ns))
    assert len(ns.link.published) == n1


def test_4a_reflex_without_lowstate_damps_after_the_runners_stale_limit():
    """Fourth audit: lowstate lost during the reflex: the command stays frozen, and after SafetyCfg.stale_hold_max_s (2 s, the runner's
    ESTOP_HOLD rule) the robot is damped, not frozen until the 20 s reflex timeout."""
    from humanoid_arc_bme.behaviour.standup_core import G
    sup, ns = make()
    to_sonic(sup, ns)
    ns.guards[-1].fire_at = ns.clock.t
    run(sup, ns, 0.1)
    assert sup.state == "FALL_REFLEX"
    ns.link.raise_latest = True                                       # no lowstate from now on
    run(sup, ns, 1.0)
    assert sup.state == "FALL_REFLEX" and np.all(ns.link.published[-1][1].kp == 50.0)   # frozen, not damped yet
    run(sup, ns, G.SafetyCfg().stale_hold_max_s)
    assert sup.state in ("DAMP", "SETTLE") and np.all(ns.link.published[-1][1].kp == 0)


def test_4b_shared_files_open_without_o_creat_when_they_exist(tmp_path, monkeypatch):
    """Fourth audit: fs.protected_regular=2 refuses an O_CREAT open of ANOTHER user's file in /tmp (root included): the lock and the
    deploy pid file must open an existing file without O_CREAT. Simulated: any O_CREAT open of an existing path raises PermissionError."""
    from humanoid_arc_bme.behaviour import cli, sonic_process as SP
    lock, pidf = tmp_path / "g1_behaviour.lock", tmp_path / "g1_behaviour.deploy_pid"
    lock.write_text(""), pidf.write_text("1")                                  # "another user's" files
    real = os.open

    def kernel(path, flags, *a):
        if flags & os.O_CREAT and os.path.exists(path):
            raise PermissionError(13, "protected_regular")
        return real(path, flags, *a)
    monkeypatch.setattr(os, "open", kernel)
    f = cli.acquire_lock(lock)
    assert f is not None
    SP.write_shared(pidf, "4242")
    assert pidf.read_text() == "4242"
    f.close()
