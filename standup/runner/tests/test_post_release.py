"""Switch review S2 / S3: after RELEASED the runner keeps watching, read only. A FAKE deploy (log lines and a rt/lowcmd stream scheduled
on the replay clock) for each branch. The invariant under test everywhere: after the first foreign rt/lowcmd the runner never publishes."""
import numpy as np
import pytest

import getup_runner as g
from getup_helpers import ZeroPolicy, concat, lying, quat_pitch, segment, standing
from test_done_replay import CFG, LOADED, MODE, full_trace

GATE_T = 5.52          # the gate is touched at about this replay time with full_trace (see test_done_replay)
SONIC_T = 5.55         # SONIC's first rt/lowcmd, 30 ms after the touch


class DeployLink(g.ReplayLink):
    """ReplayLink that also plays the deploy's log: lines [(time, text)] appended to the file when the replay clock passes them."""

    def __init__(self, trace, log, lines, **kw):
        super().__init__(trace, can_command=True, **kw)
        self.log, self.lines = log, sorted(lines)

    def sleep_until(self, t):
        super().sleep_until(t)
        while self.lines and self.lines[0][0] <= self.clock:
            with open(self.log, "a") as f:
                f.write(self.lines.pop(0)[1])


def good_lines(t_cmd=SONIC_T, control_after=0.52, ident=True):
    out = [(0.2, CFG + MODE + LOADED)]
    if ident:
        out.append((t_cmd - 0.01, "[standing-start] pose captured, largest distance from default 0.05 rad (joint 3): INIT ramp 0.5 s from these angles\n"))
    out.append((t_cmd + 0.5, "Init Done\n"))
    if control_after is not None:
        out.append((t_cmd + control_after, "[Control] DEBUG: operator_state.start=true, transitioning to CONTROL state\n"))
    return out


class Starter:
    def __init__(self):
        self.stops, self.opened, self.cancelled = 0, 0, False

    def connected(self):
        return True

    def gate_opened(self):
        self.opened += 1

    def cancel_start(self):
        self.cancelled = True

    def request_stop(self):
        self.stops += 1

    def summary(self):
        return {}


def run_case(lay, tmp_path, lines, foreign_until=None, mutate=None, foreign=(SONIC_T,), gate=True, keys=None):
    tr = full_trace(foreign=list(foreign))
    if foreign_until is not None:
        tr = full_trace(foreign=None)
        tr["foreign_lowcmd_t"] = np.arange(SONIC_T, foreign_until, 0.002)
    if mutate:
        mutate(tr)
    log = tmp_path / "sonic.log"
    log.write_text("loading models...\n")
    (tmp_path / "gate.status").write_text("loaded\npose-ok\n")
    link = DeployLink(tr, log, lines, keys=keys)
    st = Starter()
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate") if gate else None,
                 sonic_log=str(log), starter=st)
    published = []
    orig = link.publish
    link.publish = lambda cmd: (published.append(link.now()), orig(cmd))[1]
    code = r.run()
    rel = next((t for t, m in r.events if "RELEASED" in m), None)
    return r, link, st, code, published, rel


def silent_after_release(r, published, rel):
    assert rel is not None
    return r.sent_after_release == 0 and not [t for t in published if t > rel + 1e-9]


def test_good_hand_over_has_no_alarm(lay, tmp_path):
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines())
    assert code == 0 and r.fault is None and not r.alarms and r.sonic_control_t is not None and st.stops == 0
    assert silent_after_release(r, pub, rel)


def test_control_budget_is_derived_from_the_ramp_and_before_the_fall(lay, tmp_path):
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(full_trace(), can_command=True), live=True, verbose=False)
    assert r.ctrl_budget_s() == pytest.approx(0.60)                  # 0.5 s ramp + 0.10 s
    r.sonic_ramp_s = 1.0
    assert r.ctrl_budget_s() == pytest.approx(1.10)                  # follows the deploy's own mode line
    assert 0.60 < 0.72                                               # the earliest MuJoCo fall of a policy-less robot (0.72-1.06 s)


@pytest.mark.parametrize("control_after, alarm", [(0.52, False), (0.58, False), (0.75, True), (None, True)])
def test_control_line_must_come_within_the_budget(lay, tmp_path, control_after, alarm):
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(control_after=control_after))
    kinds = [k for _t, k, _m in r.alarms]
    assert ("no_control" in kinds) is alarm, (kinds, r.events[-4:])
    if alarm:
        t_alarm = next(t for t, k, _m in r.alarms if k == "no_control")
        assert 0.58 <= t_alarm - SONIC_T <= 0.70 and code == 5 and r.fault == "no_control"
        assert st.stops == 0                                          # the robot is not down: no stop, no damping, no command
    else:
        assert code == 0
    assert silent_after_release(r, pub, rel)


def test_tilt_after_release_is_an_alarm_not_a_command(lay, tmp_path):
    def fall(tr):
        m = tr["t"] >= 7.0
        tr["quat"][m] = quat_pitch(25.0)
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(), mutate=fall)
    assert [k for _t, k, _m in r.alarms] == ["post_release_fall"] and code == 5
    assert st.stops == 0                                              # 25 deg is falling, not down: PROTOCOL says never damp it
    assert silent_after_release(r, pub, rel)


def test_one_glitch_sample_is_not_a_fall(lay, tmp_path):
    def glitch(tr):
        tr["quat"][(tr["t"] >= 7.0) & (tr["t"] < 7.02)] = quat_pitch(40.0)
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(), mutate=glitch)
    assert not r.alarms and code == 0


def test_robot_down_asks_the_deploy_to_stop_once_and_still_sends_nothing(lay, tmp_path):
    def down(tr):
        m = tr["t"] >= 7.0
        tr["quat"][m] = quat_pitch(-80.0)
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(), mutate=down)
    assert "post_release_fall" in [k for _t, k, _m in r.alarms] and st.stops == 1 and code == 5
    assert silent_after_release(r, pub, rel)


def test_no_stop_without_a_touched_gate(lay, tmp_path):
    """The deploy's stop is only ever requested for OUR deploy (the gate was touched by us)."""
    def down(tr):
        tr["quat"][tr["t"] >= 7.0] = quat_pitch(-80.0)
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(), mutate=down, foreign=(4.0,), gate=False)
    assert st.stops == 0


def test_sonic_stops_writing_is_an_alarm(lay, tmp_path):
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(), foreign_until=7.0)
    assert "writer_stalled" in [k for _t, k, _m in r.alarms] and code == 5
    assert silent_after_release(r, pub, rel)


def test_deploy_safety_stop_line_is_an_alarm(lay, tmp_path):
    lines = good_lines() + [(7.5, "[ERROR] Safety check failed, stopping control.\n")]
    r, link, st, code, pub, rel = run_case(lay, tmp_path, lines)
    assert "deploy_safety_stop" in [k for _t, k, _m in r.alarms] and silent_after_release(r, pub, rel)


def test_writer_that_is_not_the_gated_deploy_is_an_alarm(lay, tmp_path):
    """S3: the gate was touched, but the log never shows 'pose captured' (a stock deploy that was already running, started by hand)."""
    r, link, st, code, pub, rel = run_case(lay, tmp_path, good_lines(ident=False))
    assert "writer_not_gated_deploy" in [k for _t, k, _m in r.alarms] and code == 5
    assert silent_after_release(r, pub, rel)


def test_hand_started_deploy_before_the_gate_is_not_a_hand_over(lay, tmp_path):
    """S3: a foreign writer while HOLD_FOR_SONIC and the gate was NEVER touched (gate file given) used to be exit 0 = 'SONIC took over'.
    Now: the runner still stops writing at once, but it is exit 4, a fault and an alarm."""
    def early(tr):
        pass
    lines = [(0.2, CFG + MODE + LOADED)]            # loaded, but the gate-status says pose-bad so the gate stays shut
    tr_foreign = (6.2,)
    log = tmp_path / "sonic.log"
    log.write_text("x\n")
    (tmp_path / "gate.status").write_text("loaded\npose-bad: rt/lowstate is 60 ms old\n")
    tr = full_trace(foreign=list(tr_foreign))
    link = DeployLink(tr, log, lines)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate"), sonic_log=str(log), starter=Starter())
    code = r.run()
    assert r.gate_t is None and code == 4 and r.fault == "foreign_lowcmd"
    assert "unexpected_writer" in [k for _t, k, _m in r.alarms]
    assert any("UNEXPECTED WRITER" in m for _t, m in r.events)


def test_no_gate_stock_deploy_on_a_held_robot_is_still_a_hand_over(lay):
    """PROTOCOL section 5: no gate file, the operator starts the stock deploy on purpose: unchanged, exit 0."""
    link = g.ReplayLink(full_trace(foreign=[8.5]), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    assert r.run() == 0 and not r.alarms


def test_send_in_released_is_blocked(lay):
    link = g.ReplayLink(full_trace(foreign=[8.5]), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    r.run()
    assert r.phase == "RELEASED"
    n = len(link.published)
    r.send(g.Cmd.damping())
    assert len(link.published) == n and r.sent_after_release == 1


def test_stop_request_message_is_the_only_stop_the_starter_can_send():
    import sonic_start as ss

    class T:
        def __init__(self):
            self.sent = []
            self.connected = True

        def poll_peers(self):
            return 1

        def send(self, m):
            self.sent.append(m)

    tp = T()
    st = ss.SonicStarter(tp, clock=lambda: 100.0)
    st.gate_opened()
    st.pump()
    assert all(ss.decode(m)[1].get("stop", 0) == 0 for m in tp.sent if m.startswith(b"command"))
    tp.sent.clear()
    st.request_stop()
    stops = [ss.decode(m)[1] for m in tp.sent]
    assert len(stops) == 3 and all(d == {"start": 0, "stop": 1, "planner": 0} for d in stops)
    n = len(tp.sent)
    st.pump()
    assert not any(ss.decode(m)[1].get("start") for m in tp.sent[n:] if m.startswith(b"command"))      # start is cancelled


# ---- S4: the gate is not touched while rt/lowstate had a gap (the deploy refuses a sample older than 50 ms and is then gone)
def _with_gap(tr, t0, gap_s):
    keep = ~((tr["t"] >= t0) & (tr["t"] < t0 + gap_s))
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(tr["t"]) else v) for k, v in tr.items()}
    out["tick"] = np.arange(len(out["t"]))
    return out


def _gated(lay, tmp_path, tr, cls=None):
    log = tmp_path / "gate.log"
    log.write_text("loading models...\n")
    (tmp_path / "gate.status").write_text("loaded\npose-ok\n")
    link = (cls or DeployLink)(tr, log, [(0.2, CFG + MODE + LOADED)])
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate"), sonic_log=str(log), starter=Starter())
    r.run()
    return r


def test_s4_no_gap_touches_the_gate(lay, tmp_path):
    assert _gated(lay, tmp_path, full_trace()).gate_t is not None


def test_s4_one_stale_sample_before_the_gate_delays_it_and_is_then_forgotten(lay, tmp_path):
    base = _gated(lay, tmp_path, full_trace())
    tr = _with_gap(full_trace(), base.gate_t - 0.3, 0.06)         # 60 ms gap inside the hold window: would be refused by the deploy
    d = tmp_path / "b"
    d.mkdir()
    r = _gated(lay, d, tr)
    assert r.gate_t is not None and r.gate_t - base.gate_t >= 0.3 - 1e-6        # waited until the gap left the window
    assert r.gate_t > base.gate_t and any("gap" in m and "gate not touched yet" in m for _t, m in r.events)
    tr2 = _with_gap(full_trace(), base.gate_t - 0.3, 0.012)       # a 12 ms gap (normal jitter): no effect
    d2 = tmp_path / "c"
    d2.mkdir()
    assert abs(_gated(lay, d2, tr2).gate_t - base.gate_t) < 0.05


def test_s4_a_link_that_cannot_tell_does_not_block(lay, tmp_path):
    class Blind(DeployLink):
        max_gap_since = None
    assert _gated(lay, tmp_path, full_trace(), cls=Blind).gate_t is not None
