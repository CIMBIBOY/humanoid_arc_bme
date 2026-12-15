"""B1: the runner runs on the SAME host as the deploy (the Jetson), and what the runner can enforce about it; S7, S9; and what the runner
needs from the Jetson (Python version, packages, CPU time per tick)."""
import ast
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import getup_runner as g
import sonic_start as ss
from getup_helpers import concat, LAYOUT_FILE, lying, RUNNER_DIR, SCR_LAYOUT_FILE, standing, ZeroPolicy


def _fake_proc(tmp_path, procs):
    """procs: {pid: (argv list, ppid)} -> a fake /proc."""
    for pid, (argv, ppid) in procs.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "stat").write_text(f"{pid} (some name) S {ppid} 1 1 0 0")
    return str(tmp_path)


DEPLOY = ["/home/unitree/GR00T-WholeBodyControl/gear_sonic_deploy/target/release/g1_deploy_onnx_ref", "enP8p1s0", "model.onnx", "ref/"]


@pytest.mark.parametrize("extra, ok, why", [
    ([], True, ""),                                                      # the binary's own default host is localhost
    (["--zmq-host", "127.0.0.1", "--zmq-port", "5556", "--input-type", "zmq_manager"], True, ""),
    (["--zmq-host", "localhost"], True, ""),
    (["--zmq-host", "192.168.123.99"], False, "SAME host"),               # configured remote: refused
    (["--zmq-host", "laptop.local"], False, "SAME host"),
    (["--zmq-host", "127.0.0.1", "--zmq-port", "5557"], False, "5557"),
    (["--zmq-host", "127.0.0.1", "--input-type", "gamepad_manager"], False, "zmq_manager"),
])
def test_deploy_topology_check(tmp_path, extra, ok, why):
    proc = _fake_proc(tmp_path, {500: (DEPLOY + extra, 1)})
    got, msg = ss.deploy_topology_check(5556, proc=proc)
    assert got is ok and why in msg, msg


def test_deploy_pids_by_binary_name_not_by_any_word_and_not_ancestors(tmp_path, monkeypatch):
    """S7 / switch review a1: the runner whose --sonic-log path contains g1_deploy is not a deploy; its parent shell neither."""
    me = os.getpid()
    proc = _fake_proc(tmp_path, {
        me: (["python3", "getup_scripted.py", "run", "--sonic-log", "/x/gear_sonic_deploy/g1_deploy_onnx_ref.log"], me - 1),
        me - 1: (["bash", "-c", "python3 getup_scripted.py run --sonic-log /x/g1_deploy_onnx_ref.log"], 1),
        900: (DEPLOY, 1),
        901: (["python3", "/tmp/g1_deploy_onnx_ref_fake.py", "log", "good"], 1),       # the test fake: interpreter + script
        902: (["tail", "-f", "/x/g1_deploy_onnx_ref.log"], 1),
    })
    assert ss.deploy_pids(proc) == [900, 901] or sorted(ss.deploy_pids(proc)) == [900, 901]


def test_zmq_sender_binds_loopback_by_default():
    import inspect
    assert inspect.signature(ss.ZmqTransport.__init__).parameters["bind"].default == "127.0.0.1"


@pytest.mark.parametrize("bind, bad", [("127.0.0.1", False), ("localhost", False), ("0.0.0.0", True), ("*", True), ("192.168.123.164", True)])
def test_topology_refusal_for_non_loopback_bind(tmp_path, bind, bad):
    why = g.topology_refusal(str(tmp_path / "gate"), bind)
    assert bool(why) is bad and (not bad or "SAME" not in why or "THIS host" in why)


def test_topology_refuses_a_gate_on_a_network_filesystem(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text(f"/dev/nvme0n1p1 / ext4 rw 0 0\nlaptop:/share /mnt/share nfs4 rw 0 0\ntmpfs /tmp tmpfs rw 0 0\n")
    assert ss.path_on_network_fs("/mnt/share/gate", mounts=str(mounts)) == "nfs4"
    assert ss.path_on_network_fs("/mnt/share", mounts=str(mounts)) == "nfs4"
    assert ss.path_on_network_fs("/mnt/shared_not/gate", mounts=str(mounts)) is None      # prefix of a name is not a mount
    assert ss.path_on_network_fs("/tmp/gate", mounts=str(mounts)) is None


def test_cli_refuses_a_remote_bind_before_anything_else(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    code = g.main(["run", "--layout", str(LAYOUT_FILE), "--iface", "lo", "--allow-lowcmd", "--sonic-gate-file",
                   str(tmp_path / "gate"), "--sonic-log", str(tmp_path / "s.log"), "--sonic-zmq-bind", "0.0.0.0"],
                  runner_cls=g.Runner, policy_loader=lambda lay: None, refusal=lambda lay: None)
    assert code == 1


# ------------------------------------------------------------------------------------------------ S9: a deploy that dies before 'loaded'
FAKE_DIE = r'''
import os, sys, time
log = sys.argv[1]
gate = os.environ.get("SONIC_START_GATE_FILE", "")
with open(log, "a") as f:
    f.write(f"[standing-start] config: SONIC_START_GATE_FILE={gate} SONIC_STANDING_START_RAMP_S=0.5 SONIC_START_GATE_TIMEOUT_S=(unset)\n")
    f.write("[standing-start] mode: standing start, INIT ramp 0.500000 s, gated\n")
time.sleep(float(sys.argv[2]))
sys.exit(1)                                  # no ERROR line: for example the ZMQ port is in use
'''


class Conn:
    def connected(self):
        return True


@pytest.mark.parametrize("alive_s", [0.0, 1.5])
def test_wait_for_deploy_notices_a_deploy_that_dies_before_loaded(lay, tmp_path, alive_s):
    script = tmp_path / "g1_deploy_onnx_ref_fake.py"
    script.write_text(FAKE_DIE)
    gate, log = str(tmp_path / "gate"), str(tmp_path / "sonic.log")
    open(log, "w").close()
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(concat(lying(0, 1.0)), can_command=True), live=True, verbose=False, gate_file=gate, sonic_log=log)
    p = subprocess.Popen([sys.executable, str(script), log, str(alive_s)], env=dict(os.environ, SONIC_START_GATE_FILE=gate, SONIC_STANDING_START_RAMP_S="0.5"))
    t0 = time.monotonic()
    try:
        why = g.wait_for_deploy(r, gate, Conn(), timeout_s=60.0, died_grace_s=1.0)
    finally:
        p.kill()
        p.wait()
    assert why is not None and "exited before its 'loaded' line" in why, why
    assert time.monotonic() - t0 < 15.0              # not the 600 s wait


def test_wait_for_deploy_refuses_a_deploy_configured_remote(lay, tmp_path):
    script = tmp_path / "g1_deploy_onnx_ref_fake.py"
    script.write_text(FAKE_DIE)
    gate, log = str(tmp_path / "gate"), str(tmp_path / "sonic.log")
    open(log, "w").close()
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(concat(lying(0, 1.0)), can_command=True), live=True, verbose=False, gate_file=gate, sonic_log=log)
    p = subprocess.Popen([sys.executable, str(script), log, "20", "--zmq-host", "192.168.123.2"], env=dict(os.environ))
    try:
        why = g.wait_for_deploy(r, gate, Conn(), timeout_s=30.0)
    finally:
        p.kill()
        p.wait()
    assert why is not None and "SAME host" in why and "192.168.123.2" in why, why


def test_wait_for_deploy_timeout_names_the_topology(lay, tmp_path):
    gate, log = str(tmp_path / "gate"), str(tmp_path / "sonic.log")
    open(log, "w").close()
    r = g.Runner(lay, ZeroPolicy(), g.ReplayLink(concat(lying(0, 1.0)), can_command=True), live=True, verbose=False, gate_file=gate, sonic_log=log)
    why = g.wait_for_deploy(r, gate, Conn(), timeout_s=0.8)
    assert "no deploy process was ever seen on this host" in why and "SAME machine" in why


# ------------------------------------------------------------------------------------------------ the Jetson's constraints
RUNNER_FILES = ["getup_runner.py", "getup_scripted.py", "sonic_start.py", "gate_spec.py", "reposition.py"]
SCRIPTED_FILES = ["player_core.py", "balance.py"]
# What the demo path may import on the Jetson (JetPack 6: Python 3.10.12 aarch64, observed 2026-11-13): the standard library, numpy,
# pyyaml (layout), pyzmq (start sender, gate mode), unitree_sdk2py (DDS, `run`/`dry-run`/`record`) and its own dependency cyclonedds
# (only for the QoS of the foreign-only rt/lowcmd reader, getup_runner.make_foreign_reader).
ALLOWED = {"numpy", "yaml", "zmq", "unitree_sdk2py", "cyclonedds", "pytest"}
LOCAL = {"getup_runner", "getup_scripted", "sonic_start", "gate_spec", "reposition", "player_core", "balance",
         "humanoid_arc_bme"}   # this repo's package: only onboard/runtime/sonic_wire.py (stdlib only), checked below


def _files():
    for f in RUNNER_FILES:
        yield RUNNER_DIR / f
    for f in SCRIPTED_FILES:
        yield RUNNER_DIR.parent / "scripted" / f


@pytest.mark.parametrize("path", list(_files()), ids=lambda p: p.name)
def test_runner_files_parse_as_python_3_10_and_import_only_what_the_jetson_has(path):
    tree = ast.parse(path.read_text(), feature_version=(3, 10))        # no 3.11+ syntax (match is 3.10; except* is 3.11)
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
            [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
        for n in names:
            assert n in stdlib or n in ALLOWED or n in LOCAL or n == "__future__", f"{path.name} imports {n}: not on the Jetson's list"
    # stdlib modules added after 3.10 would not exist there
    assert not {n for n in ("tomllib",) if f"import {n}" in path.read_text()}


def test_the_package_modules_the_runner_imports_are_stdlib_only():
    import subprocess
    code = ("import sys; b = set(sys.modules); import humanoid_arc_bme.onboard.runtime.sonic_wire; "
            "print(' '.join(sorted({m.split('.')[0] for m in set(sys.modules) - b})))")
    out = subprocess.run([sys.executable, "-c", code], cwd=RUNNER_DIR.parents[1], capture_output=True, text=True, check=True).stdout.split()
    assert set(out) - set(sys.stdlib_module_names) == {"humanoid_arc_bme"}


def test_tick_compute_time_leaves_a_wide_margin_for_a_slower_cpu():
    """The runner faults at a tick compute time > 2 x dt = 40 ms (overrun_compute). Measured here for the scripted runner's whole tick
    (FK, gate check, balancer, clamps, logging); the Jetson's Orin NX cores are slower than this machine by a factor we do not know
    (S1 prints compute_ms: go if < 5 ms). The test demands that an 8x slower CPU still passes."""
    import getup_scripted as gs
    from test_scripted import make_traj
    gs.ScriptedRunner.traj = make_traj(T=400)
    lay = g.load_layout(SCR_LAYOUT_FILE)
    link = g.ReplayLink(concat(standing(0, 6.0)), can_command=True)
    r = gs.ScriptedRunner(lay, None, link, live=True, handover=False, verbose=False)
    r.run()
    ms = np.array(r.log["compute_ms"])[10:]
    p99 = float(np.percentile(ms, 99))
    print(f"scripted tick compute: median {np.median(ms):.2f} ms p99 {p99:.2f} ms max {ms.max():.2f} ms")
    assert 8.0 * p99 < 2.0 * lay.dt * 1e3 and p99 < 5.0
