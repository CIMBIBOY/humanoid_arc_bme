"""Tests for the second Sonnet review (redesigned state machine)."""
import queue
from types import SimpleNamespace

import numpy as np

import getup_runner as g
from getup_helpers import ZeroPolicy, concat, lying, run, standing
from test_done_replay import full_trace


def phases(r):
    return [m.split()[1] for _t, m in r.events if m.startswith("-> ")]


def test_remote_b_held_counts_once_second_press_only_noted_l2b_damps(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 4.0))
    t = tr["t"]
    tr["buttons"][(t >= 3.5) & (t < 3.7)] = g.BTN_B     # first press, held 200 ms (10 ticks)
    r, link, _ = run(tr, lay)
    assert phases(r)[:3] == ["RAMP", "POLICY", "POLICY_HOLD"] and r.phase == "POLICY_HOLD"
    tr["buttons"][(t >= 4.5) & (t < 4.7)] = g.BTN_B     # second press: noted, upright -> the policy keeps balancing
    r, link, _ = run(tr, lay)
    assert phases(r) == ["RAMP", "POLICY", "POLICY_HOLD"]
    tr["buttons"][(t >= 5.5) & (t < 5.7)] = g.BTN_B | g.BTN_L2     # L2+B: the explicit damping request
    r, link, _ = run(tr, lay)
    t_damp = [te for te, m in r.events if m.startswith("-> DAMP")][0]
    assert phases(r)[:4] == ["RAMP", "POLICY", "POLICY_HOLD", "DAMP"] and 5.5 <= t_damp <= 5.55


def test_time_limit_live_standing_keeps_policy(lay):
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, max_seconds=7.0)
    r.run()
    assert phases(r) == ["RAMP", "POLICY", "HOLD_FOR_SONIC"] and r.fault is None    # live: the time limit never ends a wait for SONIC
    link = g.ReplayLink(concat(lying(0, 3.0), standing(3.0, 3.0)), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, max_seconds=3.2)  # in POLICY, robot upright
    r.run()
    assert phases(r)[:3] == ["RAMP", "POLICY", "POLICY_HOLD"] and r.fault == "time_limit"


def test_time_limit_live_lying_damps(lay):
    link = g.ReplayLink(concat(lying(0, 6.0)), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, max_seconds=3.0)
    r.run()
    assert r.fault == "time_limit" and r.phase == "DAMP"


def test_two_keys_in_one_tick_do_not_damp_upright(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 3.0))
    r, _, _ = run(tr, lay, keys=[(3.5, "x"), (3.5, "x")])
    assert r.fault == "key" and phases(r) == ["RAMP", "POLICY", "POLICY_HOLD"]


def test_key_in_hold_for_sonic_then_sonic_takes_over(lay):
    link = g.ReplayLink(full_trace(foreign=[9.0]), keys=[(7.0, "x")], can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    code = r.run()
    assert phases(r)[:4] == ["RAMP", "POLICY", "HOLD_FOR_SONIC", "POLICY_HOLD"]
    assert "RELEASED" in phases(r) and code == 0
    assert not [t for t, _c in link.published if t > 9.0 + 1e-9]


class FlakyLink(g.ReplayLink):
    def __init__(self, *a, fail_after=3.5, **kw):
        super().__init__(*a, **kw)
        self.fail_after = fail_after

    def poll_keys(self):
        if self.clock > self.fail_after:
            raise RuntimeError("link broke")
        return super().poll_keys()


def test_loop_exception_lying_goes_to_damp_and_keeps_sending(lay):
    tr = concat(lying(0, 6.0))
    link = FlakyLink(tr, fail_after=3.5, can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    try:
        r.run()
    except RuntimeError:
        pass  # 50 failing ticks in a row -> give up
    assert r.exit_code == 3 and r.phase == "DAMP"
    damp = [t for t, c in link.published if t > 3.5 and np.all(c.kp == 0)]
    assert damp and damp[-1] - damp[0] > 0.9
    assert all(np.all(c.kp == 0) for t, c in link.published if t > 3.5)


def test_loop_exception_upright_freezes_2s_then_damps(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 5.0))
    link = FlakyLink(tr, fail_after=3.5, can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    try:
        r.run()
    except RuntimeError:
        pass
    assert r.exit_code == 3 and r.phase == "DAMP"
    after = [(t, c) for t, c in link.published if t > 3.5]
    frozen = [c for t, c in after if t < 5.45]
    assert frozen and all(np.allclose(c.kp, lay.kp) for c in frozen)          # upright: frozen, not damped, ~2 s
    damp = [t for t, c in after if np.all(c.kp == 0)]
    assert damp and damp[0] >= 5.45 and damp[-1] - damp[0] > 0.9           # then 1 s of damping (it is down by then)


def test_loop_exception_after_sonic_writes_sends_nothing(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 4.0), foreign=[3.45])
    link = FlakyLink(tr, fail_after=3.44, can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    try:
        r.run()
    except RuntimeError:
        pass
    assert not [t for t, _c in link.published if t > 3.45 + 1e-9]


def test_signal_handlers():
    """Ctrl-C and kill are stops like any key: they never damp an upright robot (only 'd' / L2+B do); in DAMP they quit."""
    keys = SimpleNamespace(q=queue.SimpleQueue(), hup=False)
    r = SimpleNamespace(phase="POLICY")
    h = g.make_signal_handlers(r, keys)
    import signal
    drain = lambda: [keys.q.get_nowait() for _ in range(keys.q.qsize())]
    h[signal.SIGINT](0, None)
    assert drain() == ["x"]
    r.phase = "POLICY_HOLD"
    h[signal.SIGINT](0, None)
    h[signal.SIGTERM](0, None)
    assert drain() == ["x", "x"]
    r.phase = "DAMP"
    h[signal.SIGINT](0, None)
    h[signal.SIGTERM](0, None)
    assert drain() == ["q", "q"]
    r.phase = "POLICY"
    h[signal.SIGTERM](0, None)
    assert drain() == ["x"]
    h[signal.SIGHUP](0, None)
    h[signal.SIGHUP](0, None)
    assert drain() == ["x"] and keys.hup       # one stop only


def test_lost_terminal_does_not_raise(lay, monkeypatch):
    class Broken:
        def write(self, *_):
            raise OSError(5, "EIO")

        def flush(self):
            raise OSError(5, "EIO")
    link = g.ReplayLink(concat(lying(0, 4.0)), keys=[(2.5, "x")], can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=True)
    monkeypatch.setattr("sys.stdout", Broken())
    code = r.run()
    assert code == 2 and r.fault == "key" and r.exit_code != 3 and r.verbose is False


def test_hold_reminder_every_30s(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 70.0))
    r, _, _ = run(tr, lay, handover=False)
    assert sum("still holding" in m for _t, m in r.events) == 2
