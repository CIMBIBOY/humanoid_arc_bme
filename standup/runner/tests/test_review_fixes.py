"""Tests for the Sonnet review findings (2026-12-11): overrun tolerance, no log save in the loop, own-message filter,
damping after quit, no damping burst into SONIC's stream."""
import collections
import threading
from types import SimpleNamespace

import numpy as np

import getup_runner as g
from getup_helpers import ConstPolicy, ZeroPolicy, concat, lying, run, standing


def test_single_hiccup_is_tolerated(lay):
    r, _, _ = run(concat(lying(0, 4.0)), lay, delays={1.0: 0.025})   # one 45 ms period (< 60 ms)
    assert r.fault is None


def test_long_period_or_three_slow_in_a_row(lay):
    r, _, _ = run(concat(lying(0, 4.0)), lay, delays={1.0: 0.045})   # one 65 ms period
    assert r.fault == "overrun_period"
    # three 45 ms periods in a row (watchdog called directly with synthetic tick times)
    link = g.ReplayLink(concat(lying(0, 4.0)), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    r.start(0.0)
    s = link.latest()
    t = 0.0
    results = []
    for period in (0.02, 0.045, 0.045, 0.02, 0.045, 0.045, 0.045):
        r.prev_tick_t = t
        t += period
        s.t = t
        r.tick_changed_t = t
        results.append(r.watchdog(t, s, []))
    assert results == [None] * 6 + ["overrun_period"]


def test_log_saved_once_not_in_loop(lay, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(g.Runner, "save_log", lambda self: calls.append(1))
    run(concat(lying(0, 12.0)), lay)
    assert len(calls) == 1


class FakeCmd:
    def __init__(self):
        self.motor_cmd = [SimpleNamespace(mode=0, q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0) for _ in range(35)]
        self.mode_pr = self.mode_machine = self.crc = 0


def fake_dds_link():
    link = object.__new__(g.DdsLink)
    link._lock = threading.Lock()
    link._foreign = 0
    link._latest = None
    link.can_command = True
    link._default_cmd = FakeCmd
    link._crc = SimpleNamespace(Crc=lambda m: hash(tuple(round(c.q, 9) for c in m.motor_cmd) + tuple(c.kp for c in m.motor_cmd)) & 0xFFFFFFFF)
    link._pub = SimpleNamespace(Write=lambda m: None)              # the foreign reader is never matched with this process's writer
    return link


def test_own_writes_are_never_counted_and_every_received_lowcmd_is_foreign():
    """Own writes never reach _on_cmd (QoS IgnoreLocal.Process, make_foreign_reader); whatever does arrive is another writer."""
    link = fake_dds_link()
    rng = np.random.default_rng(0)
    for _ in range(50):
        link.publish(g.Cmd(rng.uniform(-1, 1, 29), np.full(29, 10.0), np.ones(29)))
    assert link.foreign_lowcmd() == 0
    link._on_cmd(FakeCmd())
    assert link.foreign_lowcmd() == 1


def test_quit_from_damp_keeps_damping_one_second(lay):
    link = g.ReplayLink(concat(lying(0, 8.0)), keys=[(1.0, "x"), (2.0, "q")], can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    r.run()
    after = [(t, c) for t, c in link.published if t > 2.0]
    assert after and all(np.all(c.kp == 0) for _t, c in after)
    assert 0.95 <= after[-1][0] - 2.0 <= 1.1


def test_exception_burst_not_sent_once_sonic_writes(lay):
    class Boom(ZeroPolicy):
        def __call__(self, obs):
            if self.calls > 10:
                raise RuntimeError("boom")
            return super().__call__(obs)
    # foreign writer appears; the runner is in POLICY (before done) -> releases; no damping later
    tr = concat(lying(0, 3.0), standing(3.0, 4.0), foreign=[5.5])
    link = g.ReplayLink(tr, can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, handover=True)
    r.run()
    assert not [t for t, _ in link.published if t > 5.5 + 1e-9]
    # exception while commanding, no SONIC: damping burst is sent
    link = g.ReplayLink(concat(lying(0, 4.0)), can_command=True)
    r = g.Runner(lay, Boom(), link, live=True, verbose=False)
    r.run()
    assert r.phase == "DAMP" and all(np.all(c.kp == 0) for t, c in link.published if t > 2.3)


def test_key_ends_post_release_log(lay):
    tr = concat(lying(0, 3.0), standing(3.0, 12.0), foreign=[7.0])
    link = g.ReplayLink(tr, keys=[(8.0, "x")], can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False)
    assert r.run() == 0 and r.phase == "FINISHED"
    assert link.clock < 8.2
