"""loop_jitter: the period statistics on synthetic timestamps, the read-only subscription flow with a fake SDK, the CLI gate."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

import loop_jitter as lj

SCRIPT = Path(lj.__file__)


def steady(n, period_s, start=0.0):
    return [start + i * period_s for i in range(n)]


def test_steady_50_hz_has_no_late_period_and_no_lost_cycle():
    s = lj.period_stats(steady(501, 0.02), 20.0)
    assert s["count"] == 501 and s["mean_hz"] == 50.0
    assert s["period_ms"] == {"p50": 20.0, "p90": 20.0, "p99": 20.0, "p99.9": 20.0, "max": 20.0}
    assert s["late"] == 0 and s["lost_cycles"] == 0 and s["late_above_ms"] == 25.0


def test_a_stall_is_counted_as_late_and_as_lost_cycles():
    t = steady(100, 0.02)
    t = t[:50] + [x + 0.041 for x in t[50:]]   # one 61 ms period: 2 cycles lost
    t = t[:80] + [x + 0.007 for x in t[80:]]   # one 27 ms period: late (> 25 ms) but no whole cycle lost
    s = lj.period_stats(t, 20.0)
    assert s["period_ms"]["max"] == pytest.approx(61.0) and s["late"] == 2 and s["lost_cycles"] == 2
    assert s["period_ms"]["p50"] == pytest.approx(20.0) and s["period_ms"]["p99"] > 25.0


def test_small_jitter_inside_the_tolerance_is_not_late():
    t, now = [], 0.0
    for i in range(1000):
        t.append(now)
        now += 0.02 + (0.003 if i % 2 else -0.003)   # alternating 17 / 23 ms
    s = lj.period_stats(t, 20.0)
    assert s["late"] == 0 and s["lost_cycles"] == 0 and s["period_ms"]["max"] == pytest.approx(23.0)


def test_fewer_than_two_arrivals_has_no_period():
    for t in ([], [1.0]):
        s = lj.period_stats(t, 20.0)
        assert s["count"] == len(t) and s["period_ms"] is None and s["mean_hz"] is None and s["late"] == 0


def test_verdict_follows_the_lowcmd_p99_only():
    ok = {lj.LOWCMD: steady(200, 0.02), lj.LOWSTATE: steady(2000, 0.002)}
    assert lj.build_report(ok, 20.0, 2.0, 0.25, 25.0)["verdict"]["ok"]
    slow = {lj.LOWCMD: steady(200, 0.03), lj.LOWSTATE: steady(2000, 0.002)}
    assert not lj.build_report(slow, 20.0, 2.0, 0.25, 25.0)["verdict"]["ok"]
    silent = {lj.LOWCMD: [], lj.LOWSTATE: steady(2000, 0.002)}
    rep = lj.build_report(silent, 20.0, 2.0, 0.25, 25.0)
    assert not rep["verdict"]["ok"] and "not publishing" in rep["verdict"]["reason"]
    assert "FAIL" in lj.format_report(rep)


class LowCmd_:
    pass


class LowState_:
    pass


class FakeSdk:
    """A unitree_sdk2py.core.channel stand-in: every subscriber is fed by a thread; a publisher must never be created."""

    def __init__(self, period_s=0.01):
        self.period_s, self.publishers, self.subscribed, self.init = period_s, 0, [], None
        sdk = self

        class ChannelSubscriber:
            def __init__(self, name, typ):
                self.name, self.stop = name, threading.Event()
                sdk.subscribed.append((name, typ.__name__))

            def Init(self, handler, queue_len=0):
                def feed():
                    while not self.stop.is_set():
                        handler(types.SimpleNamespace(tick=1))
                        time.sleep(sdk.period_s)

                self.thread = threading.Thread(target=feed, daemon=True)
                self.thread.start()

            def Close(self):
                self.stop.set()

        class ChannelPublisher:
            def __init__(self, *a, **k):
                sdk.publishers += 1

        self.ChannelSubscriber, self.ChannelPublisher = ChannelSubscriber, ChannelPublisher

    def ChannelFactoryInitialize(self, *args):
        self.init = args


TYPES = {lj.LOWCMD: LowCmd_, lj.LOWSTATE: LowState_}


def test_record_arrivals_subscribes_read_only():
    sdk = FakeSdk()
    arrivals = lj.record_arrivals(0.3, "eth0", 0, TYPES, sdk)
    assert sdk.init == (0, "eth0")
    assert sorted(sdk.subscribed) == [(lj.LOWCMD, "LowCmd_"), (lj.LOWSTATE, "LowState_")]
    assert all(len(t) >= 10 for t in arrivals.values())
    with pytest.raises(RuntimeError, match="read-only"):
        sdk.ChannelPublisher("rt/lowcmd", LowCmd_)
    assert sdk.publishers == 0


def test_main_prints_and_writes_the_report(tmp_path, capsys):
    out = tmp_path / "r1.json"
    code = lj.main(["--i-understand-read-only", "--seconds", "0.3", "--iface", "none", "--deadline-ms", "10",
                    "--state-deadline-ms", "10", "--max-p99-ms", "1000", "--out", str(out)], sdk=FakeSdk(), topic_types=TYPES)
    assert code == 0
    assert "PASS" in capsys.readouterr().out
    rep = json.loads(out.read_text())
    assert rep["verdict"]["ok"] and set(rep["topics"]) == {lj.LOWCMD, lj.LOWSTATE} and rep["topics"][lj.LOWCMD]["count"] >= 10


def test_main_exit_1_when_the_loop_is_too_slow(capsys):
    code = lj.main(["--i-understand-read-only", "--seconds", "0.3", "--iface", "none", "--max-p99-ms", "1"], sdk=FakeSdk(), topic_types=TYPES)
    assert code == 1 and "FAIL" in capsys.readouterr().out


def test_refuses_without_the_acknowledgement_flag():
    r = subprocess.run([sys.executable, str(SCRIPT), "--seconds", "1"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "REFUSING" in r.stderr and "--i-understand-read-only" in r.stderr


def test_a_window_the_recorder_cannot_hold_is_refused():
    with pytest.raises(SystemExit) as e:
        lj.main(["--i-understand-read-only", "--seconds", "600"], sdk=FakeSdk(), topic_types=TYPES)
    assert e.value.code == 2


def test_the_source_never_creates_a_publisher_or_an_rpc_client():
    import re

    text = SCRIPT.read_text()
    for pat in (r"ChannelPublisher\s*\(", r"\.Write\s*\(", r"\bLocoClient\b", r"\bMotionSwitcherClient\b", r"\bSportClient\b"):
        assert not re.search(pat, text), pat
