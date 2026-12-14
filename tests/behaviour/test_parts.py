"""Behaviour parts with real sockets / files / processes (loopback only): control socket via BehaviourClient, sub-mode reporter, ZMQ
gateway, SONIC process control against a fake deploy binary, plan registry and pose classifier, the fall-guard factory, the CLI's
fail-closed refusal, and the real ScriptedRunner under the supervisor (exception on a lying robot -> damping). No robot, no Isaac."""
from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from fakes import PRONE, SIDE_L, SUPINE, UPRIGHT, make, quat_pitch, quat_roll, run, to_lying
from humanoid_arc_bme.behaviour import plans as P
from humanoid_arc_bme.behaviour.cli import chain_refusal, load_guard_spec
from humanoid_arc_bme.behaviour.client import BehaviourClient, SubModeReporter
from humanoid_arc_bme.behaviour.control import ControlServer
from humanoid_arc_bme.behaviour.gateway import SonicGateway
from humanoid_arc_bme.behaviour.sonic_process import SonicConfig, SonicError, SonicProcess, binary_markers
from humanoid_arc_bme.behaviour.standup_core import FG, SS
from humanoid_arc_bme.behaviour.supervisor import guard_factory, runner_factory


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served():
    """A supervisor (fakes) behind a real ControlServer, served by a background loop as the CLI does."""
    sup, ns = make()
    to_lying(sup, ns)
    ep = f"tcp://127.0.0.1:{free_port()}"
    srv = ControlServer(ep)
    stop = threading.Event()
    lock = threading.Lock()

    def loop():
        while not stop.is_set():
            with lock:
                srv.poll(sup.handle)
            time.sleep(0.002)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    yield sup, ns, ep
    stop.set()
    th.join(1.0)
    srv.close()


def test_control_socket_via_client(served):
    sup, ns, ep = served
    c = BehaviourClient(ep, timeout_s=1.0)
    st = c.status()
    assert set(st) == {"state", "sub_mode", "pose", "plan", "plan_progress", "fall_guard", "sonic", "auto_getup", "last_event", "events",
                       "faults", "t"}
    assert st["state"] == "LYING" and st["plan"] == "getup_back_i2w"
    assert c.request("getup")["ok"] is False                      # no confirm_clear
    assert c.request("getup", confirm_clear=True) == {"ok": True, "plan": "getup_back_i2w"}
    assert c.status()["state"] == "GETUP"
    assert c.request("stop")["ok"] and c.status()["state"] == "LYING"
    assert c.request("auto_getup", value=False)["ok"]
    assert c.request("fly")["ok"] is False                         # unknown op: refused by the client itself
    c.close()


def test_control_socket_rejects_non_json_and_non_loopback(served):
    import zmq
    _sup, _ns, ep = served
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.setsockopt(zmq.RCVTIMEO, 1000)
    s.connect(ep)
    s.send(b"not json")
    assert json.loads(s.recv())["ok"] is False
    s.close(0)
    with pytest.raises(ValueError):
        ControlServer("tcp://0.0.0.0:5999")


def test_submode_reporter_sends_changes_only(served):
    sup, _ns, ep = served
    rep = SubModeReporter(BehaviourClient(ep, timeout_s=1.0), retry_s=0.05)
    for g in (False, False, True, True, True):
        rep.report(g)
    t0 = time.time()
    while sup.sub_mode_req != "grab" and time.time() - t0 < 2.0:
        time.sleep(0.01)
    assert sup.sub_mode_req == "grab"
    rep.report(False)
    t0 = time.time()
    while sup.sub_mode_req != "walk" and time.time() - t0 < 2.0:
        time.sleep(0.01)
    assert sup.sub_mode_req == "walk" and rep.sent == 2


def test_submode_reporter_never_blocks_without_supervisor():
    rep = SubModeReporter(BehaviourClient(f"tcp://127.0.0.1:{free_port()}", timeout_s=0.2), retry_s=0.05)
    t0 = time.perf_counter()
    for i in range(200):
        rep.report(i % 2 == 0)
    assert time.perf_counter() - t0 < 0.05


def test_gateway_real_sockets_and_runtime_connect():
    """The runtime's ZmqPubTransport(connect=True) -> gateway input -> forwarded to the deploy side (a SUB on the SONIC port)."""
    import zmq
    from humanoid_arc_bme.onboard.runtime.groot_controller import ZmqPubTransport, build_planner_message
    sp, ip = free_port(), free_port()
    gw = SonicGateway(sp, f"tcp://127.0.0.1:{ip}")
    deploy = zmq.Context.instance().socket(zmq.SUB)
    deploy.setsockopt(zmq.SUBSCRIBE, b"")
    deploy.setsockopt(zmq.RCVTIMEO, 1000)
    deploy.connect(f"tcp://127.0.0.1:{sp}")
    rt = ZmqPubTransport(f"tcp://127.0.0.1:{ip}", connect=True)
    t0 = time.time()
    while not gw.connected() and time.time() - t0 < 2:
        time.sleep(0.01)
    assert gw.connected()
    msg = build_planner_message(1, (1, 0, 0), (1, 0, 0), 0.4)
    got = []
    for _ in range(100):                  # PUB/SUB slow joiner: until the first message makes it through
        rt.send(msg)
        time.sleep(0.01)
        gw.poll(True, time.time())
        try:
            got.append(deploy.recv(zmq.NOBLOCK))
            break
        except zmq.Again:
            pass
    assert got and got[0] == msg and gw.forwarded >= 1
    n = gw.forwarded
    rt.send(msg)
    time.sleep(0.05)
    gw.poll(False, time.time())
    assert gw.forwarded == n and gw.dropped >= 1
    rt.close()
    deploy.close(0)
    gw.close()


# ------------------------------------------------------------------ SONIC process
FAKE_DEPLOY = """#!/bin/sh
# fake deploy: [start-gate] [handover] [stop-gate]
env | grep '^SONIC_' | sort > "$(dirname "$0")/env.txt"
echo "args: $*" > "$(dirname "$0")/args.txt"
echo "[standing-start] config: fake"
echo "[start-gate] loaded; NO rt/lowcmd until touched"
exec sleep 30
"""


def fake_deploy(tmp_path, body=FAKE_DEPLOY):
    d = tmp_path / "deploy"
    b = d / "target" / "release"
    b.mkdir(parents=True)
    f = b / "g1_deploy_onnx_ref"
    f.write_text(body)
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return d


def test_sonic_process_spawn_env_log_terminate(tmp_path):
    d = fake_deploy(tmp_path)
    sp = SonicProcess(SonicConfig(str(d), "lo", zmq_port=6123, extra_args=["--zmq-out-port", "6124"], env={"SONIC_HANDOVER_FADE_S": 1.0}),
                      tmp_path / "run", deploy_pids=lambda: [])
    assert sp.missing_markers() == []
    gate, log = sp.prepare()
    sp.spawn()
    t0 = time.time()
    while "[start-gate] loaded" not in Path(log).read_text() and time.time() - t0 < 3:
        time.sleep(0.02)
    assert "[start-gate] loaded" in Path(log).read_text() and sp.alive() and sp.gate_state() == "waiting"
    env = dict(ln.split("=", 1) for ln in (d / "target/release/env.txt").read_text().split())
    assert env["SONIC_START_GATE_FILE"] == gate and env["SONIC_HANDOVER_HOLD"] == "1" and env["SONIC_STANDING_START_RAMP_S"] == "0.5"
    assert env["SONIC_STOP_GATE_FILE"] == sp.stop_file and env["SONIC_HANDOVER_FADE_S"] == "1.0"
    args = (d / "target/release/args.txt").read_text()
    assert "lo policy/release/model_decoder.onnx" in args and "--input-type zmq_manager --zmq-host 127.0.0.1 --zmq-port 6123" in args
    assert "--zmq-out-port 6124" in args
    open(gate, "w").close()
    assert sp.gate_state() == "open" and sp.touch_stop_gate() and sp.gate_state() == "stopped"
    sp.terminate()
    t0 = time.time()
    while sp.alive() and time.time() - t0 < 5:
        sp.poll()
        time.sleep(0.02)
    assert not sp.alive()


def test_sonic_process_refuses_other_deploy_and_owned_args(tmp_path):
    d = fake_deploy(tmp_path)
    sp = SonicProcess(SonicConfig(str(d), "lo"), tmp_path / "run", deploy_pids=lambda: [777])
    sp.prepare()
    with pytest.raises(SonicError, match="already runs"):
        sp.spawn()
    with pytest.raises(SonicError, match="set by the supervisor"):
        SonicConfig(str(d), "lo", extra_args=["--zmq-port", "1"]).argv()


def test_binary_without_markers_is_refused(tmp_path):
    d = fake_deploy(tmp_path, "#!/bin/sh\necho '[start-gate] loaded'\n")
    sp = SonicProcess(SonicConfig(str(d), "lo"), tmp_path)
    missing = sp.missing_markers()
    assert missing == ["handover", "stop_gate"]
    assert "stop-gate" in chain_refusal(missing, {}) and "handover" in chain_refusal(missing, {})
    assert chain_refusal(missing, {"fall_guard": False, "handover_hold": False}) is None          # explicit overrides only
    assert "start-gate" in chain_refusal(["start_gate"], {"fall_guard": False, "handover_hold": False})
    assert SonicProcess(SonicConfig(str(tmp_path / "nope"), "lo"), tmp_path).missing_markers() == ["handover", "start_gate", "stop_gate"]


def test_binary_markers_split_across_chunks(tmp_path):
    f = tmp_path / "b"
    f.write_bytes(b"x" * 10 + b"[stop-gate]" + b"y" * 5)
    assert binary_markers(f, chunk=14) == {"stop_gate"}


# ------------------------------------------------------------------ plans, pose, guard
def test_pose_classifier_and_plan_choice():
    assert P.classify_pose(SUPINE) == "supine" and P.plan_for("supine") == "getup_back_i2w"
    assert P.classify_pose(PRONE) == "prone" and P.plan_for("prone") == "getup_front_f3w"
    assert P.classify_pose(SIDE_L) in ("side_L", "side_R") and P.plan_for(P.classify_pose(SIDE_L)) is None
    assert P.classify_pose(UPRIGHT) == "upright" and P.plan_for("upright") is None
    w, x, y, z = quat_roll(30)
    a, _, b, _ = quat_pitch(-30)
    tilted = np.array([w * a, x * a, w * b, x * b])                 # roll 30 then pitch -30: half up, between the classes
    assert P.classify_pose(tilted) == "unknown" and P.plan_for("unknown") is None
    assert P.classify_pose(np.zeros(4)) == "unknown"


def test_registered_plans_load_and_pins_hold():
    plans = P.load_all()
    assert set(plans) == {"getup_back_i2w", "getup_front_f3w"}
    assert plans["getup_front_f3w"].layout().scripted["start_pose"] == "prone"
    bad = {"x": (P.PLANS["getup_back_i2w"][0], P.PLANS["getup_front_f3w"][1])}
    with pytest.raises(P.PlanError, match="sha256"):
        P.load_plan("x", bad)


def test_guard_factory_real_fallguard():
    plans = P.load_all()
    spec = load_guard_spec({"fall_guard": {"cfg": {"tilt_step": 15}}})
    g = guard_factory(spec, plans[P.BACK_PLAN].traj)()
    assert isinstance(g, FG.FallGuard) and g.cfg["tilt_step"] == 15 and g.state == "armed"


# ------------------------------------------------------------------ the real runner under the supervisor
DEPLOY_READY = ("[standing-start] config: SONIC_START_GATE_FILE=/g SONIC_STANDING_START_RAMP_S=0.5 SONIC_START_GATE_TIMEOUT_S=(unset)\n"
                "[standing-start] mode: standing start, INIT ramp 0.500000 s, gated\n[stop-gate] armed: /s\n[handover] v4 on\n"
                "[start-gate] loaded; NO rt/lowcmd until /g is touched AFTER this line\n")


def test_real_runner_refuses_a_deploy_without_the_stop_gate_line(tmp_path):
    """Audit 6: the deploy loaded but never printed '[stop-gate] armed' -> the plan does not start, the get-up is aborted (nothing sent)."""
    sup, ns = make()
    plans = P.load_all()
    sup.plans, sup.make_runner = plans, runner_factory(tmp_path, verbose=False)
    ns.link.q = np.asarray(plans["getup_back_i2w"].traj["q_ref"][0], float)
    ns.sonic.dir = str(tmp_path)
    to_lying(sup, ns)
    assert sup.handle({"op": "getup", "confirm_clear": True})["ok"]
    (tmp_path / "log1").write_text(DEPLOY_READY.replace("[stop-gate] armed: /s\n", ""))
    run(sup, ns, 0.3)
    assert sup.state == "LYING" and not ns.link.published and ns.sonic.terminated
    assert "stop-gate] armed" in sup.faults[-1]


def test_real_runner_exception_on_lying_robot_damps(tmp_path):
    """The robot code (ScriptedRunner, back plan) driven by the supervisor's tick on a fake link: RAMP publishes; an exception in the
    loop while the robot lies -> the runner's own exception path sends damping (kp 0, kd 8)."""
    sup, ns = make()
    plans = P.load_all()
    sup.plans = plans
    sup.make_runner = runner_factory(tmp_path, verbose=False)
    ns.link.q = np.asarray(plans["getup_back_i2w"].traj["q_ref"][0], float)
    ns.sonic.dir = str(tmp_path)
    to_lying(sup, ns)
    rep = sup.handle({"op": "getup", "confirm_clear": True})
    assert rep["ok"], rep
    (tmp_path / "log1").write_text(DEPLOY_READY)          # read by the runner's own deploy-log reader
    run(sup, ns, 0.3)
    assert sup.runner.phase == "RAMP" and sup.writer == "runner" and ns.link.published
    ns.link.raise_latest = True
    run(sup, ns, 0.06)
    last = ns.link.published[-1][1]
    assert np.all(last.kp == 0) and np.all(last.kd == 8.0) and sup.runner.phase == "DAMP"


def test_layout_overrides_sim_only_knob(tmp_path):
    from humanoid_arc_bme.behaviour.supervisor import runner_factory as rf
    plan = P.load_all()["getup_back_i2w"]
    link = FakeLinkForRunner()
    r = rf(tmp_path, verbose=False, layout_overrides={"safety": {"overrun_factor": 4}})(plan, link, "/tmp/g", "/tmp/l", None, 1)
    assert r.lay.safety.overrun_factor == 4.0 and plan.layout().safety.overrun_factor == 2.0
    with pytest.raises(ValueError):
        rf(tmp_path, verbose=False, layout_overrides={"safety": {"nope": 1}})(plan, link, "/tmp/g", "/tmp/l", None, 1)


def FakeLinkForRunner():
    from fakes import Clock, FakeLink
    return FakeLink(Clock())
