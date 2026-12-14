"""sonic_start.py: ZMQ start sender (fake clock + fake transport, and a real ZMQ SUB socket as the fake deploy)."""
import os
import time

import pytest

import sonic_start as ss


class FakeTransport:
    def __init__(self):
        self.msgs, self.peers = [], 1

    def send(self, m):
        self.msgs.append(m)

    def poll_peers(self):
        return self.peers

    def close(self):
        pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def topics(msgs):
    return [ss.decode(m) for m in msgs]


def test_message_format():
    topic, f = ss.decode(ss.command_message(True, False, True))
    assert topic == "command" and f == {"start": 1, "stop": 0, "planner": 1}
    topic, f = ss.decode(ss.planner_idle_message())
    assert topic == "planner" and f["mode"] == 0 and f["movement"] == (0, 0, 0) and f["facing"] == (1, 0, 0)
    assert len(ss.command_message(True, False, True)) == len(b"command") + 1280 + 3


def test_message_bytes_match_repo_builders():
    import sys
    from pathlib import Path
    p = Path("/var/lib/sim-cache/work/robot_tree")
    if not (p / "humanoid_arc_bme/onboard/runtime/groot_controller.py").exists():
        pytest.skip("repo not present")
    sys.path.insert(0, str(p))
    try:
        from humanoid_arc_bme.onboard.runtime.groot_controller import MODE_IDLE, build_command_message, build_planner_message
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"repo module not importable: {e!r}")
    assert ss.command_message(True, False, True) == build_command_message(True, False, True)
    assert ss.planner_idle_message() == build_planner_message(MODE_IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.0, -1.0)


def test_schedule_idle_then_start_for_1s_never_stop():
    clk, tr = Clock(), FakeTransport()
    s = ss.SonicStarter(tr, clock=clk)
    for k in range(400):                      # 2 s before the gate, pumped every 5 ms -> idle at 20 Hz
        clk.t = k * 0.005
        s.pump()
    assert s.sent["command"] == 0 and 39 <= s.sent["planner"] <= 41
    clk.t = 2.0
    s.gate_opened()
    assert s.sent["command"] == 1 and s.first_start_t == 2.0          # at once
    for k in range(1, 400):
        clk.t = 2.0 + k * 0.005
        s.pump()
    assert 10 <= s.sent["command"] <= 11                              # t = 2.0, 2.1, ..., (3.0): 10 Hz for 1 s
    cmds = [f for t, f in topics(tr.msgs) if t == "command"]
    assert all(f["start"] == 1 and f["stop"] == 0 and f["planner"] == 1 for f in cmds)
    assert not any(t == "command" and f["stop"] for t, f in topics(tr.msgs))


def test_cancel_stops_start():
    clk, tr = Clock(), FakeTransport()
    s = ss.SonicStarter(tr, clock=clk)
    s.gate_opened()
    clk.t = 0.05
    s.cancel_start()
    for k in range(100):
        clk.t = 0.05 + k * 0.01
        s.pump()
    assert s.sent["command"] == 1 and s.summary()["cancelled"]


def test_real_zmq_fake_deploy_subscriber():
    zmq = pytest.importorskip("zmq")
    import socket
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    s = ss.SonicStarter(ss.ZmqTransport(port, bind="127.0.0.1"))
    sub = zmq.Context.instance().socket(zmq.SUB)
    try:
        assert not s.connected()
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(f"tcp://127.0.0.1:{port}")
        s.start()
        t0 = time.monotonic()
        while not s.connected() and time.monotonic() - t0 < 3:
            time.sleep(0.01)
        assert s.connected()
        time.sleep(0.3)                                   # past the PUB/SUB join
        s.gate_opened()
        got, t0 = [], time.monotonic()
        while time.monotonic() - t0 < 1.5:
            if sub.poll(50):
                got.append(ss.decode(sub.recv()))
        starts = [f for t, f in got if t == "command"]
        idles = [f for t, f in got if t == "planner"]
        assert 9 <= len(starts) <= 12 and all(f["start"] == 1 and f["stop"] == 0 for f in starts)
        assert len(idles) >= 20
    finally:
        s.stop()
        sub.close(0)


def test_deploy_env_check(tmp_path):
    proc = tmp_path / "proc"
    (proc / "123").mkdir(parents=True)
    (proc / "123" / "cmdline").write_bytes(b"./target/release/g1_deploy_onnx_ref\0--input-type\0zmq_manager\0")

    def env(**kv):
        (proc / "123" / "environ").write_bytes(b"\0".join(f"{k}={v}".encode() for k, v in kv.items()))
    gate = str(tmp_path / "gate")
    env(SONIC_START_GATE_FILE=gate, SONIC_STANDING_START_RAMP_S="0.5")
    assert ss.deploy_env_check(gate, proc=str(proc))[0]
    env(SONIC_START_GATE_FILE=gate)
    ok, why = ss.deploy_env_check(gate, proc=str(proc))
    assert not ok and "STOCK" in why
    env(SONIC_START_GATE_FILE="/tmp/other", SONIC_STANDING_START_RAMP_S="0.5")
    assert not ss.deploy_env_check(gate, proc=str(proc))[0]
    env(SONIC_START_GATE_FILE=gate, SONIC_STANDING_START_RAMP_S="5")
    assert not ss.deploy_env_check(gate, proc=str(proc))[0]
    os.chmod(proc / "123" / "environ", 0)
    if os.geteuid() != 0:
        ok, why = ss.deploy_env_check(gate, proc=str(proc))
        assert not ok and "cannot read" in why
    os.chmod(proc / "123" / "environ", 0o600)
    (proc / "123" / "cmdline").write_bytes(b"bash\0")
    assert ss.deploy_env_check(gate, proc=str(proc)) == (False, "no g1_deploy_onnx_ref process found")


def test_no_gate_start_on_sonic_first_command(lay):
    """Fallback B (stock deploy, held robot): with a starter but no gate, the start goes out at SONIC's first rt/lowcmd."""
    import getup_runner as g
    from getup_helpers import ZeroPolicy
    from test_done_replay import full_trace

    class St:
        gate_t = None
        n = 0

        def connected(self):
            return True

        def gate_opened(self):
            St.gate_t, St.n = 1.0, St.n + 1

        def cancel_start(self):
            pass

        def summary(self):
            return {}
    st = St()
    link = g.ReplayLink(full_trace(foreign=[8.0]), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, starter=st)
    assert r.run() == 0 and St.n == 1


def test_threads_and_cancel_never_followed_by_start():
    import threading
    tr = FakeTransport()
    s = ss.SonicStarter(tr)
    s.start()
    ths = [threading.Thread(target=lambda: [s.pump() for _ in range(300)]) for _ in range(3)]
    s.gate_opened()
    [t.start() for t in ths]
    time.sleep(0.05)
    s.cancel_start()
    n = s.sent["command"]
    [t.join() for t in ths]
    time.sleep(0.2)
    s.stop()
    assert s.sent["command"] == n and n >= 1          # nothing after the cancel
    s2 = ss.SonicStarter(FakeTransport())
    s2.cancel_start()
    s2.gate_opened()
    assert s2.sent["command"] == 0                     # a cancelled starter never starts


def test_env_relative_gate_path_refused(tmp_path):
    proc = tmp_path / "proc"
    (proc / "7").mkdir(parents=True)
    (proc / "7" / "cmdline").write_bytes(b"g1_deploy_onnx_ref\0")
    (proc / "7" / "environ").write_bytes(b"SONIC_START_GATE_FILE=gate\0SONIC_STANDING_START_RAMP_S=0.5")
    assert not ss.deploy_env_check(os.path.abspath("gate"), proc=str(proc))[0]


def test_any_stop_cancels_start(lay):
    import getup_runner as g
    from getup_helpers import ZeroPolicy, concat, lying, standing

    class St:
        def __init__(self):
            self.cancelled = False

        def connected(self):
            return True

        def gate_opened(self):
            pass

        def cancel_start(self):
            self.cancelled = True

        def summary(self):
            return {}
    st = St()
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(concat(lying(0, 3.0), standing(3.0, 2.0)), keys=[(3.5, "x")],
                 can_command=True), live=True, verbose=False, starter=st)
    r.run()
    assert st.cancelled and r.phase == "POLICY_HOLD"
