"""The supervised-run helpers shared by standup/sim/sup_chain.py and scripts/isaac/sim_ui.py --behaviour (humanoid_arc_bme/isaac/supervised.py):
ports, the supervisor's config, the link to its control socket (real ZMQ, fake supervisor), the Bench's SupervisedDeploy (planner messages reach
the gateway input), the process helpers. No Isaac, loopback only."""
from __future__ import annotations

import json
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from fakes import make, to_lying
from humanoid_arc_bme.behaviour.control import ControlServer
from humanoid_arc_bme.behaviour.gateway import SonicGateway
from humanoid_arc_bme.behaviour.standup_core import SS
from humanoid_arc_bme.isaac import supervised as SV


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(cond, wall_s: float = 3.0) -> bool:
    t0 = time.time()
    while not cond() and time.time() - t0 < wall_s:
        time.sleep(0.01)
    return bool(cond())


def test_ports_are_consecutive_and_busy_ports_are_reported():
    p = SV.Ports.from_base(5730)
    assert (p.deploy_out, p.control, p.input, p.sonic) == (5730, 5731, 5732, 5733)
    assert p.control_endpoint == "tcp://127.0.0.1:5731" and p.input_endpoint == "tcp://127.0.0.1:5732"
    q = SV.Ports(free_port(), free_port(), free_port(), free_port())
    assert q.busy() == []
    with socket.socket() as s:
        s.bind(("127.0.0.1", q.input))
        assert q.busy() == [q.input]


def test_sim_config_points_the_supervisor_at_the_ports():
    p = SV.Ports.from_base(5800)
    cfg = SV.sim_config(p, "/x/sup", 82, "/d", "/ld")
    assert cfg["iface"] == "lo" and cfg["control_endpoint"] == p.control_endpoint and cfg["sonic_input_endpoint"] == p.input_endpoint
    assert cfg["sonic"]["zmq_port"] == p.sonic and cfg["sonic"]["extra_args"][-2:] == ["--zmq-out-port", str(p.deploy_out)]
    assert cfg["sonic"]["deploy_dir"] == "/d" and cfg["sonic"]["ld_library_path"] == "/ld" and cfg["supervisor"]["auto_getup"] is False
    assert cfg["domain"] == 82 and "getup_layout_overrides" not in cfg
    assert SV.sim_config(p, "/x/sup", 82, "/d", "/ld", 4.0)["getup_layout_overrides"] == {"safety": {"overrun_factor": 4.0}}
    json.dumps(cfg)                                                   # written as JSON (= YAML)


@pytest.fixture
def served():
    """A fake-driven supervisor behind a real ControlServer on a free port, plus the other ports of the same run."""
    sup, ns = make()
    to_lying(sup, ns)
    ports = SV.Ports(free_port(), free_port(), free_port(), free_port())
    srv = ControlServer(ports.control_endpoint)
    stop, lock = threading.Event(), threading.Lock()

    def loop():
        while not stop.is_set():
            with lock:
                srv.poll(sup.handle)
            time.sleep(0.002)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    yield sup, ports
    stop.set()
    th.join(2)
    srv.sock.close(0)


def test_link_follows_the_supervisor_and_sends_requests(served):
    sup, ports = served
    link = SV.SupervisorLink(ports.control_endpoint, poll_s=0.02)
    try:
        assert until(lambda: link.state == "LYING")
        box = link.submit("sub_mode", value="grab")
        assert until(lambda: box["done"]) and box["rep"].get("ok")
        assert sup.sub_mode_req == "grab"
    finally:
        link.close()


def test_link_without_a_supervisor_has_no_state_and_requests_answer_an_error():
    link = SV.SupervisorLink(f"tcp://127.0.0.1:{free_port()}", poll_s=0.02)
    try:
        box = link.submit("status")
        assert until(lambda: box["done"], 5.0) and box["rep"]["ok"] is False
        assert link.state is None and link.pids == []
    finally:
        link.close()


def test_supervised_deploy_forwards_planner_messages_to_the_gateway_input_and_counts_deploys(served):
    _sup, ports = served
    pub = type("Pub", (), {"sent": [], "send": lambda self, m: self.sent.append(m), "poll_peers": lambda self: 1, "close": lambda self: None})()
    gw = SonicGateway(ports.sonic, ports.input_endpoint, pub=pub)           # the real SUB side, a fake SONIC side
    dep = SV.SupervisedDeploy(ports)
    try:
        assert dep.running and dep.status()["mode"] == "supervised" and dep.epoch == 0
        msg = SS.planner_idle_message()
        t0 = time.time()
        while not pub.sent and time.time() - t0 < 3.0:                      # a PUB that connects late loses early messages: resend until the SUB has one
            dep.on_message(msg, 0.0)
            time.sleep(0.05)
            gw.poll(True, time.time())
        assert pub.sent and pub.sent[0] == msg and dep.sent >= 1
        dep.link.pids.extend([111, 222])                                    # what the poller records when the supervisor starts a deploy
        assert dep.epoch == 2 and dep.status()["pid"] == 222
    finally:
        dep.close()
        gw.close()


def test_stop_supervisor_terminates_its_process_group_and_is_idempotent():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    assert SV.group_alive(p.pid)
    assert SV.stop_supervisor(p, term_wait_s=5.0) is False                  # SIGTERM was enough
    assert not SV.group_alive(p.pid) and p.returncode == -signal.SIGTERM
    assert SV.stop_supervisor(p) is False                                   # again: nothing to do


def test_stop_supervisor_kills_a_group_that_ignores_sigterm():
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE)
    p.stdout.readline()                                                      # the handler is installed
    assert SV.stop_supervisor(p, term_wait_s=0.5) is True
    assert not SV.group_alive(p.pid)


def test_kill_deploys_touches_only_the_deploy_binary_with_this_runs_port(tmp_path):
    fake = tmp_path / "g1_deploy_onnx_ref"
    shutil.copy(shutil.which("sleep"), fake)                                 # a process whose argv[0] ends with the deploy's name; its argument is the port
    mine = subprocess.Popen([str(fake), "5733"])
    other = subprocess.Popen([str(fake), "5999"])
    bystander = subprocess.Popen(["sleep", "60"])
    try:
        time.sleep(0.3)
        killed = SV.kill_deploys([mine.pid, other.pid, bystander.pid, 2 ** 22 + 5], 5733)
        assert killed == [mine.pid]
        assert until(lambda: mine.poll() is not None) and other.poll() is None and bystander.poll() is None
    finally:
        for q in (mine, other, bystander):
            q.kill()
            q.wait()


def test_supervisor_summary_reads_the_newest_run_folder(tmp_path):
    assert SV.supervisor_summary(tmp_path) == {}
    for name, loop in (("20261215_100000", 0.05), ("20261215_110000", 0.07)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps({"loop": {"max_period_s": loop}}))
    assert SV.supervisor_summary(tmp_path)["loop"]["max_period_s"] == 0.07


def test_sensors_are_drawn_only_while_sonic_owns_the_robot(served):
    sup, ports = served
    dep = SV.SupervisedDeploy(ports)
    try:
        assert until(lambda: dep.link.state == "LYING")
        assert dep.sensors_allowed is False
        dep.link._stop.set()                                                 # no more polling: set the state by hand
        time.sleep(0.3)
        dep.link.status = {"state": "SONIC"}
        assert dep.sensors_allowed is True
        dep.link.status = {"state": "FALL_REFLEX"}
        assert dep.sensors_allowed is False
    finally:
        dep.close()
