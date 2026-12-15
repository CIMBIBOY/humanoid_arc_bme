"""The 2026-12-15 supervisor hang (Isaac run e2e_fall_fwd3): the stall watchdog, the slow-publish report, the foreign-only rt/lowcmd
reader, and (when CycloneDDS is installed) the real deadlock reproduction without Isaac."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
import types

import pytest

from fakes import FakeLink, make, run
from humanoid_arc_bme.behaviour.stall import StallWatchdog
from humanoid_arc_bme.behaviour.standup_core import G


# ------------------------------------------------------------------ the watchdog's re-arming (pure)
class FakeFH:
    def __init__(self):
        self.calls = []

    def register(self, sig, file=None, all_threads=True, chain=False):
        self.calls.append(("register", sig))

    def unregister(self, sig):
        self.calls.append(("unregister", sig))

    def dump_traceback_later(self, t, repeat=False, file=None, exit=False):
        self.calls.append(("later", t, repeat))

    def cancel_dump_traceback_later(self):
        self.calls.append(("cancel",))


def test_watchdog_rearms_at_a_fifth_of_the_stall_time_not_every_tick(tmp_path):
    fh, now = FakeFH(), [10.0]
    w = StallWatchdog(tmp_path / "stall.log", stall_s=0.5, fh=fh, clock=lambda: now[0], sig=signal.SIGUSR1)
    assert not w.tick()                                   # not started: nothing armed
    w.start()
    assert fh.calls == [("register", signal.SIGUSR1), ("later", 0.5, True)]
    for _ in range(4):                                    # 50 Hz ticks: 20 ms apart, under 0.1 s since the arm
        now[0] += 0.02
        assert not w.tick()
    now[0] += 0.03                                        # past 0.1 s
    assert w.tick() and w.arms == 2
    now[0] += 5.0                                         # a long gap re-arms at once
    assert w.tick() and w.arms == 3
    w.stop()
    assert fh.calls[-2:] == [("cancel",), ("unregister", signal.SIGUSR1)]
    assert not w.tick()                                   # stopped: nothing armed again


def test_watchdog_really_dumps_a_stalled_tick_and_on_sigusr1(tmp_path):
    path = tmp_path / "stall.log"
    w = StallWatchdog(path, stall_s=0.2)
    w.start()
    try:
        time.sleep(0.5)                                   # no tick: the stall
        assert "Timeout" in path.read_text() and "test_watchdog_really_dumps" in path.read_text()
        w.tick()                                          # a tick re-arms (and cancels the old timer)
        n = len(path.read_text())
        os.kill(os.getpid(), signal.SIGUSR1)              # `kill -USR1 <pid>`
        time.sleep(0.05)
        assert len(path.read_text()) > n and "most recent call first" in path.read_text()[n:]
    finally:
        w.stop()


# ------------------------------------------------------------------ a slow publish is counted and reported
def test_slow_publish_is_counted_and_reported_once():
    sup, ns = make()
    slow = [0.0]

    def publish(cmd):
        ns.clock.t += slow[0]
        ns.link.published.append((ns.clock(), cmd))
    ns.link.publish = publish
    sup.writer = "damp"
    assert sup._publish(G.Cmd.damping(None)) and sup.publish_slow == 0
    slow[0] = 0.3
    assert sup._publish(G.Cmd.damping(None)) and sup._publish(G.Cmd.damping(None))
    assert sup.publish_slow == 2 and 0.29 < sup.publish_max_s < 0.31
    assert sum("DDS publish took" in e[1] for e in sup.events) == 1


# ------------------------------------------------------------------ the foreign-only reader
def test_foreign_reader_ignores_local_writers(monkeypatch):
    """The reader of rt/lowcmd is created with QoS IgnoreLocal.Process (no local delivery of our own write: no deadlock)."""
    seen = {}

    class Policy:
        class IgnoreLocal:
            Process = "ignore-process"

    class Chan:
        def SetReader(self, qos, handler, n):
            seen.update(qos=qos, handler=handler, n=n)

    class Factory:
        def CreateChannel(self, topic, typ):
            seen.update(topic=topic, typ=typ)
            return Chan()
    mods = {"cyclonedds": types.ModuleType("cyclonedds"), "cyclonedds.qos": types.ModuleType("cyclonedds.qos"),
            "unitree_sdk2py": types.ModuleType("unitree_sdk2py"), "unitree_sdk2py.core": types.ModuleType("unitree_sdk2py.core"),
            "unitree_sdk2py.core.channel": types.ModuleType("unitree_sdk2py.core.channel")}
    mods["cyclonedds.qos"].Policy, mods["cyclonedds.qos"].Qos = Policy, lambda *p: p
    mods["unitree_sdk2py.core.channel"].ChannelFactory = Factory
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    h = lambda m: None  # noqa: E731
    G.make_foreign_reader("rt/lowcmd", "LowCmd_", h, 10)
    assert seen == {"topic": "rt/lowcmd", "typ": "LowCmd_", "qos": ("ignore-process",), "handler": h, "n": 10}


# ------------------------------------------------------------------ the real deadlock, reproduced without Isaac
FOREIGN = textwrap.dedent("""
    import os, sys, time
    import numpy as np
    from humanoid_arc_bme.isaac.dds import DdsLink
    from humanoid_arc_bme.isaac.lowlevel import LowCmd, N_MOTORS
    link = DdsLink("controller", domain=int(os.environ["HUMANOID_ARC_DDS_DOMAIN"]))
    z = np.zeros(N_MOTORS)
    end = time.time() + float(sys.argv[1])
    while time.time() < end:                       # SONIC: a foreign writer at 500 Hz
        link.write_cmd(LowCmd(z, z, z, z, z, None))
        time.sleep(0.002)
""")
WRITER = textwrap.dedent("""
    import sys, time
    from humanoid_arc_bme.behaviour.dds_io import SupervisorLink
    from humanoid_arc_bme.behaviour.standup_core import G
    if sys.argv[1] == "legacy":                    # the reader as unitree_sdk2py's ChannelSubscriber makes it: a listener, local delivery
        from unitree_sdk2py.core.channel import ChannelSubscriber
        def legacy(topic, typ, handler, n):
            s = ChannelSubscriber(topic, typ); s.Init(handler, n); return s
        G.make_foreign_reader = legacy
    link = SupervisorLink("lo", 0, sim_loopback=True)
    cmd, nxt = G.Cmd.damping(None), time.time()
    for _ in range(150):                           # the supervisor's 50 Hz reflex stream, 3 s
        link.publish(cmd)
        nxt += 0.02
        time.sleep(max(0.0, nxt - time.time()))
    print("DONE", link.foreign_lowcmd(), flush=True)
""")


def _dds_env():
    py = os.environ.get("ARC_ISAAC_PY")
    if not (py and os.path.exists(py) and os.environ.get("HUMANOID_ARC_DDS_LIB") and os.environ.get("HUMANOID_ARC_DDS_PATHS")
            and os.environ.get("ARC_DEPS")):
        pytest.skip("needs ARC_ISAAC_PY, HUMANOID_ARC_DDS_LIB, HUMANOID_ARC_DDS_PATHS (sonic_env/env.sh), ARC_DEPS (numpy<2) for a real CycloneDDS 0.10.x")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ, HUMANOID_ARC_DDS_DOMAIN=os.environ.get("ARC_TEST_DDS_DOMAIN", "99"))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.environ["HUMANOID_ARC_DDS_PATHS"], os.environ.get("ARC_DEPS"), root]))
    if os.environ.get("ARC_DDS_LD"):
        env["LD_LIBRARY_PATH"] = os.environ["ARC_DDS_LD"] + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    return py, env


def _run_pair(mode: str, timeout: float):
    py, env = _dds_env()
    foreign = subprocess.Popen([py, "-c", FOREIGN, "12"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    writer = None
    try:
        time.sleep(2.0)
        writer = subprocess.Popen([py, "-c", WRITER, mode], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            out, _ = writer.communicate(timeout=timeout)
            return out
        except subprocess.TimeoutExpired:
            return None                                   # hung
    finally:
        for p in (writer, foreign):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()


def test_publish_with_a_foreign_writer_at_500hz_does_not_hang():
    out = _run_pair("fixed", 25)
    assert out is not None and out.startswith("DONE"), f"the supervisor's DDS link hung (None) or failed while a foreign writer wrote rt/lowcmd: {out!r:.600}"
    assert int(out.split()[1]) > 500                      # and it still counts the foreign messages


@pytest.mark.skipif(not os.environ.get("ARC_DDS_CANARY"), reason="documents the hazard of the stock listener reader; set ARC_DDS_CANARY=1")
def test_canary_stock_listener_reader_deadlocks():
    assert _run_pair("legacy", 12) is None
