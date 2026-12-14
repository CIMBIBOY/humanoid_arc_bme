"""scripts/safety_bench.py against a local fake stack: `serve`'s operator runtime + web API with FakeRobotIO and the REAL GrootPlannerController
publishing on a loopback ZMQ PUB (the stack runs as a subprocess so S-7's kill -9 is real). Skipped without pyzmq / yaml."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("zmq")
pytest.importorskip("yaml")
pytest.importorskip("fastapi")

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "scripts" / "safety_bench.py"
sys.path.insert(0, str(ROOT / "scripts"))
import safety_bench as sb  # noqa: E402

LAUNCHER = textwrap.dedent('''
    import json, os, sys, time, signal, types
    from pathlib import Path
    from humanoid_arc_bme.onboard.runtime import cli
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController, ZmqPubTransport
    import shutil, yaml
    root, tmp, ep = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    cfg = Path(tmp) / f"cfg{os.getpid()}"
    shutil.copytree(root / "config", cfg)
    rc = yaml.safe_load((cfg / "robot_runtime.yaml").read_text())
    rc["deadman_action"] = os.environ.get("BENCH_DEADMAN", "inhibit")
    rc.setdefault("groot", {})["min_walk_speed"] = float(os.environ.get("BENCH_MIN_WALK", "0"))   # the fake config has no dead band
    (cfg / "robot_runtime.yaml").write_text(yaml.safe_dump(rc))
    burst = float(os.environ.get("BENCH_IDLE_BURST", "1.0"))
    a = types.SimpleNamespace(io="fake", iface=None, camera="none", config_dir=str(cfg), limits=str(cfg / os.environ.get("BENCH_LIMITS", "g1_limits_firstwalk.yaml")),
        models=None, shadow=None, autonomy=None, groot=True, token="t" * 24, lan=False, lan_plain_http_ack=False, port=0, foxglove=None,
        allow_lowcmd=False, log_root=tmp)
    rt, app, token = cli.build_operator(a)
    class Ctl(GrootPlannerController):
        def status(self):
            d = super().status()
            if os.environ.get("BENCH_REPORT_SC") == "1":
                d["start_control"] = self.start_control
            return d
    def mk():
        c = Ctl(ZmqPubTransport(ep), enabled=True, limits=rt.safety.limits, min_walk_speed=float(os.environ.get("BENCH_MIN_WALK", "0")), stand_on_disarm=os.environ.get("BENCH_STAND", "stream"),
                start_control=os.environ.get("BENCH_START_CONTROL") == "1")
        c.idle_burst_s = burst
        return c
    old = rt._built.pop("groot", None)          # cli may already have built its FakeTransport groot controller (default controller): replace it
    if old is not None:
        old.close()
    rt._factories["groot"] = mk
    # cli.build_operator set the supervisor ramp's start_floor from the config's walk hysteresis (start_speed 0.3, walk_start_floor: a walk
    # request below 0.3 starts AT 0.3, operator audit 2026-11-28). This fake stack replaces that controller by one WITHOUT dead band / hysteresis
    # (BENCH_MIN_WALK), so its ramp must not floor the start either: S-3 sends 0.1 m/s and checks the speed field never exceeds 0.1 m/s + 10 %.
    rt.sup.ramp.start_floor = 0.0
    ok, why = rt.select_controller("groot")
    assert ok, why
    hide = [k for k in os.environ.get("BENCH_HIDE_STATUS", "").split(",") if k]     # an older server that does not report these keys
    if hide:
        orig_status = rt.status
        def status():
            d = orig_status()
            for k in hide:
                d.pop(k, None)
                (d.get("controller_status") or {}).pop(k, None)
                d.get("supervisor", {}).pop(k, None)
            return d
        rt.status = status
    rt.start(); app.make_server(); app.start()
    print(json.dumps({"port": app.port, "token": token}), flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.2)
''')


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def stack(tmp_path):
    procs = []

    def start(**env):
        ep = f"tcp://127.0.0.1:{free_port()}"
        script = tmp_path / "launch.py"
        script.write_text(LAUNCHER)
        e = {**os.environ, "PYTHONPATH": str(ROOT), **env}
        p = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp_path / "runs"), ep], stdout=subprocess.PIPE, text=True, env=e)
        procs.append(p)
        info = json.loads(p.stdout.readline())
        (tmp_path / "tok").write_text(info["token"])
        return p, f"http://127.0.0.1:{info['port']}", ep, tmp_path / "tok"

    yield start
    for p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()


def fake_proc(root, pid, comm, argv0):
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "comm").write_text(comm + "\n")
    (d / "cmdline").write_bytes(argv0.encode() + b"\0--zmq-host\0127.0.0.1\0")


def run_bench(url, ep, tok, out, *extra, timeout=240, assume=True, env=None):
    # ISOLATION: the deploy guard must never see the host's real processes (another sim job may run a real g1_deploy_onnx_ref here):
    # every run uses an empty FAKE /proc unless the test is about the process scan (then it passes its own --proc-root).
    fake = []
    if "--proc-root" not in extra:
        root = Path(out).parent / "fake_proc_empty"
        if not root.exists():
            fake_proc(root, 1, "init", "/sbin/init")
        fake = ["--proc-root", str(root)]
    cmd = [sys.executable, str(BENCH), "--base-url", url, "--zmq", ep, "--token-file", str(tok), "--out", str(out), "--save-messages",
           "--countdown-s", "0", "--s1-seconds", "2", "--s2-seconds", "2", *(["--assume-start-control-false"] if assume else []), *fake, *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    assert out.exists(), p.stdout + p.stderr
    doc = json.loads(out.read_text())
    assert doc["args"]["proc_root"] != "/proc" or "--proc-root" in extra, "test ran against the host's real /proc"
    return p, doc


def by_id(doc):
    return {t["id"]: t for t in doc["tests"]}


def test_pure_helpers():
    m = sb.Msg(1.0, "planner", {"mode": 0, "movement": (0.0, 0.0, 0.0), "speed": -1.0})
    assert not m.moving and not m.ub
    assert sb.Msg(1.0, "planner", {"mode": 1, "movement": (1.0, 0.0, 0.0)}).moving
    assert sb.Msg(1.0, "planner", {"mode": 0, "movement": (0.0, 0.1, 0.0), "upper_body_position": (0.0,) * 17}).moving
    assert sb.Msg(1.0, "planner", {"mode": 0, "movement": (0, 0, 0), "upper_body_position": (0.0,) * 17}).ub
    ms = [sb.Msg(i * 0.05, "planner", {"mode": 0, "movement": (0, 0, 0)}) for i in range(21)]
    s = sb.stream_stats(ms)
    assert abs(s["rate_hz"] - 20) < 1e-6 and s["n"] == 21
    assert sb.mode_runs(ms) == "planner:0x20"
    assert sb.mode_runs([]) == "(no messages)"


def test_fallback_decoder_matches_repo_decoder():
    from humanoid_arc_bme.onboard.runtime.groot_controller import build_command_message, build_planner_message, decode_message
    for msg in (build_command_message(False, True, True), build_planner_message(1, (1, 0, 0), (1, 0, 0), 0.1, -1.0)):
        assert sb._fallback_decode(msg) == decode_message(msg)


def test_refuses_without_token_and_nonlocal(tmp_path):
    p = subprocess.run([sys.executable, str(BENCH), "--token", "x", "--base-url", "http://10.0.0.5:8080"], capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if k != "G1_RUNTIME_TOKEN"})
    assert p.returncode == 2 and "loopback" in p.stderr
    p = subprocess.run([sys.executable, str(BENCH)], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "G1_RUNTIME_TOKEN"})
    assert p.returncode == 2


def test_full_bench_passes_burst_and_never_moves_without_flag(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_STAND="burst")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--idle-after-stop", "burst")
    t = by_id(doc)
    assert "SONIC DEPLOY MUST NOT BE RUNNING" in p.stdout
    assert t["S-3"]["status"] == "SKIP"
    assert [t[i]["status"] for i in ("S-1", "S-2", "S-4", "S-5", "S-6")] == ["PASS"] * 5, p.stdout
    assert t["S-7"]["status"] == "SKIP"
    assert p.returncode == 3                                   # S-3 skipped: incomplete, not a failure
    assert t["S-6"]["measurements"]["deadman_action_seen"] == "inhibit"
    assert not any(m[2] not in (0, None) or (m[3] and any(m[3])) for m in doc["messages"] if m[1] == "planner")   # no motion ever requested
    assert doc["sniffer"]["stop_flag_messages"] == 0
    assert 0.8 <= t["S-4"]["measurements"]["STOP_burst_s"] <= 1.25
    assert t["S-4"]["measurements"]["STOP_idle_after_stop_seen"] == "burst"
    assert "token" not in json.dumps(doc["args"]) or doc["args"].get("token") is None


def test_motion_tests_and_kill(stack, tmp_path):
    proc, url, ep, tok = stack()
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--deploy-not-running", "--allow-kill", "--serve-pid", str(proc.pid))
    t = by_id(doc)
    assert all(t[i]["status"] == "PASS" for i in t), p.stdout
    assert p.returncode == 0
    assert t["S-3"]["measurements"]["release_to_zero_s"] <= 0.3
    assert 0.0 < t["S-3"]["measurements"]["max_speed_mps"] <= 0.11
    assert t["S-6"]["measurements"]["deadman_action_seen"] == "inhibit" and t["S-6"]["measurements"]["first_idle_s"] <= 0.4
    assert any("motion accepted again" in c["name"] and c["ok"] for c in t["S-6"]["checks"])
    assert any("late heartbeat held=true: no motion" in c["name"] and c["ok"] for c in t["S-6"]["checks"])
    assert t["S-4"]["measurements"]["moving_before_stop"] is True
    assert proc.wait(5) == -signal.SIGKILL


def test_kill_needs_matching_pid(stack, tmp_path):
    proc, url, ep, tok = stack()
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-7", "--allow-kill", "--serve-pid", "999999")
    assert by_id(doc)["S-7"]["status"] == "FAIL" and proc.poll() is None and p.returncode == 1


def test_short_burst_is_detected(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_STAND="burst", BENCH_IDLE_BURST="0.2", BENCH_DEADMAN="disarm")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-4,S-5,S-6", "--idle-after-stop", "burst")
    t = by_id(doc)
    assert t["S-4"]["status"] == "FAIL" and t["S-6"]["status"] == "FAIL" and p.returncode == 1


def test_stream_mode(stack, tmp_path):
    proc, url, ep, tok = stack()
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-1,S-2,S-4,S-6", "--idle-after-stop", "stream")
    t = by_id(doc)
    assert [t[i]["status"] for i in t] == ["PASS"] * 4, p.stdout
    assert t["S-4"]["measurements"]["STOP_idle_after_stop_seen"] == "stream"
    p2, doc2 = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-4", "--idle-after-stop", "burst")     # burst expected, stream seen: FAIL
    assert by_id(doc2)["S-4"]["status"] == "FAIL"
    p3, doc3 = run_bench(url, ep, tok, tmp_path / "r3.json", "--tests", "S-4", "--idle-after-stop", "either")
    assert by_id(doc3)["S-4"]["status"] == "PASS"


def test_either_accepts_burst(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_STAND="burst")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-4,S-5")
    t = by_id(doc)
    assert t["S-4"]["status"] == "PASS" and t["S-5"]["status"] == "PASS"
    assert t["S-5"]["measurements"]["STOP_idle_after_stop_seen"] == "burst"
    p2, doc2 = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-4", "--idle-after-stop", "stream")
    assert by_id(doc2)["S-4"]["status"] == "FAIL"


def test_deadman_disarm_mode(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_DEADMAN="disarm")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-6", "--idle-after-stop", "stream")
    t = by_id(doc)["S-6"]
    assert t["status"] == "PASS" and t["measurements"]["deadman_action_seen"] == "disarm", p.stdout
    assert t["measurements"]["last_heartbeat_to_disarm_s"] <= 0.4
    p2, doc2 = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-6", "--deadman-action", "inhibit")   # stack is disarm: mismatch
    assert by_id(doc2)["S-6"]["status"] == "FAIL"


def test_inhibit_mismatch_detected(stack, tmp_path):
    proc, url, ep, tok = stack()
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-6", "--deadman-action", "disarm")
    assert by_id(doc)["S-6"]["status"] == "FAIL"


def test_dead_band_speed(stack, tmp_path):
    """The real config has min_walk_speed 0.3: 0.1 m/s is sent as IDLE (S-3 fails, warning), 0.35 m/s (day1 limits) works."""
    proc, url, ep, tok = stack(BENCH_MIN_WALK="0.3", BENCH_LIMITS="g1_limits_day1.yaml")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-3,S-4", "--deploy-not-running", "--s3-speed", "0.35", "--idle-after-stop", "stream")
    t = by_id(doc)
    assert t["S-3"]["status"] == "PASS" and t["S-4"]["status"] == "PASS", p.stdout
    assert "below the walking dead band" not in p.stdout
    assert 0.3 <= t["S-3"]["measurements"]["max_speed_mps"] <= 0.385
    p2, doc2 = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-3", "--deploy-not-running")
    assert "below the walking dead band" in p2.stdout and by_id(doc2)["S-3"]["status"] == "FAIL"
    p3 = subprocess.run([sys.executable, str(BENCH), "--token", "x", "--s3-speed", "0.9"], capture_output=True, text=True)
    assert p3.returncode == 2


# ------------------------------------------------------------------------------------------------ deploy guard / start_control refusals
HAVE_SS = shutil.which("ss") is not None


def no_arming(doc):
    """Nothing was armed and no command message (start-control) was published."""
    assert not any(e["event"] == "armed" for e in doc["events"])
    assert not any(m[1] == "command" for m in doc["messages"])


def test_scan_processes_fake_proc(tmp_path):
    fake_proc(tmp_path, 10, "bash", "/bin/bash")
    assert sb.scan_processes(str(tmp_path)) == ([], True)
    fake_proc(tmp_path, 4242, "g1_deploy_onnx_", "/opt/gear_sonic_deploy/build/g1_deploy_onnx_ref")
    fake_proc(tmp_path, 4243, "python3", "/usr/bin/python3")
    hits, ok = sb.scan_processes(str(tmp_path))
    assert ok and hits == [(4242, "g1_deploy_onnx_")]
    assert sb.scan_processes(str(tmp_path / "nope")) == ([], False)


def test_deploy_guard_unit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    a = SimpleNamespace(zmq=f"tcp://127.0.0.1:{free_port()}", i_confirm_deploy_stopped=False)
    if HAVE_SS:        # nothing connected: our own sniffer is not visible -> cannot show the port is clean
        g = sb.deploy_guard(a, wait_own_s=0.2, proc_root=str(tmp_path))
        assert not g["ok"] and any("own sniffer" in x for x in g["problems"])
    fake_proc(tmp_path, 4242, "g1_deploy_onnx_", "g1_deploy_onnx_ref")
    g = sb.deploy_guard(a, wait_own_s=0.1, proc_root=str(tmp_path))
    assert not g["ok"] and any("deploy process running" in x for x in g["problems"])
    a.i_confirm_deploy_stopped = True                                   # the flag never overrides a positive finding
    assert not sb.deploy_guard(a, wait_own_s=0.1, proc_root=str(tmp_path))["ok"]
    # tools missing: no ss, no pgrep, no /proc -> only the explicit flag lets it pass
    monkeypatch.setattr(shutil, "which", lambda n: None)
    empty = tmp_path / "empty"
    empty.mkdir()
    a.i_confirm_deploy_stopped = False
    g = sb.deploy_guard(a, wait_own_s=0.1, proc_root=str(empty / "none"))
    assert not g["ok"] and g["needs_confirm"] and not g["problems"]
    a.i_confirm_deploy_stopped = True
    assert sb.deploy_guard(a, wait_own_s=0.1, proc_root=str(empty / "none"))["ok"]


@pytest.mark.skipif(not HAVE_SS, reason="needs ss")
def test_refuses_with_another_subscriber(stack, tmp_path):
    import zmq
    proc, url, ep, tok = stack()
    ctx = zmq.Context()
    fake_deploy = ctx.socket(zmq.SUB)                       # stands in for the SONIC deploy's SUB connection
    fake_deploy.setsockopt(zmq.SUBSCRIBE, b"")
    fake_deploy.connect(ep)
    try:
        time.sleep(0.5)
        p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-1,S-2,S-3", "--deploy-not-running")
    finally:
        fake_deploy.close(0)
        ctx.term()
    assert p.returncode == 2 and "REFUSED" in p.stderr + p.stdout
    t = by_id(doc)
    assert t["S-1"]["status"] == "PASS" and t["S-2"]["status"] == "FAIL" and t["S-3"]["status"] == "FAIL"
    assert "another client is connected" in json.dumps(t["S-2"]["checks"])
    no_arming(doc)


def test_refuses_with_deploy_process(stack, tmp_path):
    proc, url, ep, tok = stack()
    root = tmp_path / "fakeproc"
    fake_proc(root, 4242, "g1_deploy_onnx_", "/x/g1_deploy_onnx_ref")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-2,S-4", "--proc-root", str(root))
    assert p.returncode == 2 and "deploy process running" in p.stderr
    assert all(t["status"] == "FAIL" for t in doc["tests"])
    no_arming(doc)


def test_missing_tools_need_explicit_flag(stack, tmp_path):
    proc, url, ep, tok = stack()
    env = {**os.environ, "PATH": "/nonexistent"}
    empty = tmp_path / "noproc"                                         # no ss, no pgrep, unreadable /proc
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-2", "--proc-root", str(empty), env=env)
    assert p.returncode == 2 and "--i-confirm-deploy-stopped" in p.stderr
    no_arming(doc)
    p, doc = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-2", "--proc-root", str(empty), "--i-confirm-deploy-stopped", env=env)
    assert p.returncode == 0 and by_id(doc)["S-2"]["status"] == "PASS"
    assert "vouching" in p.stdout or "YOU are vouching" in p.stdout


def test_start_control_true_refuses_motion(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_START_CONTROL="1", BENCH_REPORT_SC="1")
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-3", "--deploy-not-running")
    t = by_id(doc)["S-3"]
    assert p.returncode == 2 and t["status"] == "FAIL" and "start_control is TRUE" in json.dumps(t["checks"])
    assert not any(m[1] == "planner" and (m[2] or (m[3] and any(m[3]))) for m in doc["messages"])
    assert not any(e["event"] == "armed" for e in doc["events"])
    p, doc = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-3", "--deploy-not-running", "--allow-start-control")
    assert by_id(doc)["S-3"]["status"] == "PASS" and p.returncode == 0
    # S-2 (no motion) still arms: the deploy is verified stopped; it shows start=1
    p, doc = run_bench(url, ep, tok, tmp_path / "r3.json", "--tests", "S-2")
    assert by_id(doc)["S-2"]["status"] == "PASS" and any(m[1] == "command" and m[7] for m in doc["messages"])


def test_start_control_unknown_needs_assumption_and_observed_start(stack, tmp_path):
    proc, url, ep, tok = stack(BENCH_HIDE_STATUS="start_control")        # status omits start_control (an older server)
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-3", "--deploy-not-running", assume=False)
    assert p.returncode == 2 and "--assume-start-control-false" in json.dumps(by_id(doc)["S-3"]["checks"])
    assert not any(e["event"] == "armed" for e in doc["events"])
    p, doc = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-3", "--deploy-not-running")
    assert by_id(doc)["S-3"]["status"] == "PASS" and "WARNING: --assume-start-control-false" in p.stdout
    # an unreported start_control that is really true: S-2's ARM shows command start=1, the motion step in the same run is refused
    proc2, url2, ep2, tok2 = stack(BENCH_START_CONTROL="1", BENCH_HIDE_STATUS="start_control")
    p, doc = run_bench(url2, ep2, tok2, tmp_path / "r3.json", "--tests", "S-2,S-3", "--deploy-not-running")
    t = by_id(doc)
    assert t["S-2"]["status"] == "PASS" and t["S-3"]["status"] == "FAIL" and p.returncode == 2
    assert not any(m[1] == "planner" and (m[2] or (m[3] and any(m[3]))) for m in doc["messages"])


def test_start_control_reported_false_runs_without_assumption(stack, tmp_path):
    proc, url, ep, tok = stack()                                         # the server reports start_control=false
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-3", "--deploy-not-running", assume=False)
    assert by_id(doc)["S-3"]["status"] == "PASS" and p.returncode == 0 and "WARNING: --assume-start-control-false" not in p.stdout
    proc2, url2, ep2, tok2 = stack(BENCH_START_CONTROL="1")             # reports true: refused
    p, doc = run_bench(url2, ep2, tok2, tmp_path / "r2.json", "--tests", "S-3", "--deploy-not-running", assume=False)
    assert p.returncode == 2 and "start_control is TRUE" in json.dumps(by_id(doc)["S-3"]["checks"])


class FakeSeqApi:
    """A server that knows heartbeat seq: older/equal seq is ignored (answer: zero target, not held). `broken` accepts everything."""

    def __init__(self, broken=False):
        self.last, self.broken, self.calls = 0, broken, []

    def status(self):
        return {"heartbeat_seq": self.last, "supervisor": {}}

    def call(self, method, path, body=None, auth=True, timeout=3.0):
        self.calls.append((path, body))
        if path == "/api/heartbeat":
            seq = body.get("seq", 0)
            if seq <= self.last and not self.broken:
                return 200, {"target": [0.0, 0.0, 0.0], "held": False, "need_neutral": False}
            self.last = seq
            return 200, {"target": [body["vx"], 0.0, 0.0] if body["held"] else [0.0, 0.0, 0.0], "held": body["held"], "need_neutral": False}
        return 200, {}


class QuietSniffer:
    def mark(self):
        return 0

    def since(self, mark, t_from=None, t_to=None):
        return []


def run_stale(api):
    from types import SimpleNamespace
    a = SimpleNamespace(s3_speed=0.1)
    hb = sb.Heartbeat(api, 10.0)                                          # not started: update/pause/resume work without the thread
    hb.seq = 7
    api.last = 7
    b = sb.Bench(a, api, QuietSniffer(), hb)
    r = sb.Result("S-6", "x")
    b.stale_seq_check(r, True)
    return r


def test_stale_seq_subcheck():
    r = run_stale(FakeSeqApi())
    assert all(c["ok"] for c in r.checks) and len(r.checks) == 3, r.checks
    r = run_stale(FakeSeqApi(broken=True))
    assert not all(c["ok"] for c in r.checks)                              # a server that takes the stale held=true heartbeat is caught


def test_stale_seq_skipped_when_server_has_no_seq():
    from types import SimpleNamespace

    class NoSeq(FakeSeqApi):
        def status(self):
            return {"supervisor": {}}
    b = sb.Bench(SimpleNamespace(s3_speed=0.1), NoSeq(), QuietSniffer(), sb.Heartbeat(NoSeq(), 10.0))
    r = sb.Result("S-6", "x")
    b.stale_seq_check(r, True)
    assert not r.checks and "SKIPPED" in r.detail[0]


def test_stale_seq_on_real_stack_and_skip_note(stack, tmp_path):
    proc, url, ep, tok = stack()                                         # reports heartbeat_seq: the sub-check RUNS and passes
    p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-6", "--deploy-not-running")
    t = by_id(doc)["S-6"]
    m = t["measurements"]["stale_seq_check"]
    assert t["status"] == "PASS", p.stdout
    assert any("stale heartbeat" in c["name"] and "no motion" in c["name"] for c in t["checks"])
    assert m["moving_messages"] == 0 and m["stale_codes"] == [200] * 5 and m["heartbeat_seq_after"] >= m["highest_seq_sent"]
    proc2, url2, ep2, tok2 = stack(BENCH_HIDE_STATUS="heartbeat_seq")     # older server: skipped with a note ...
    p, doc = run_bench(url2, ep2, tok2, tmp_path / "r2.json", "--tests", "S-6", "--deploy-not-running")
    t = by_id(doc)["S-6"]
    assert t["status"] == "PASS" and str(t["measurements"]["stale_seq_check"]).startswith("skipped")
    p, doc = run_bench(url2, ep2, tok2, tmp_path / "r3.json", "--tests", "S-6", "--deploy-not-running", "--force-stale-seq-check")   # ... or forced
    assert by_id(doc)["S-6"]["status"] == "PASS" and by_id(doc)["S-6"]["measurements"]["stale_seq_check"]["moving_messages"] == 0


def test_default_runs_are_isolated_from_real_deploys(stack, tmp_path):
    """A REAL process named g1_deploy_onnx_ref (a copy of `sleep`) is visible in the real /proc: the bench refuses with the real /proc,
    while every normal test run (fake empty /proc, see run_bench) is not affected by it."""
    fake_deploy = tmp_path / "g1_deploy_onnx_ref"
    shutil.copy(shutil.which("sleep"), fake_deploy)
    d = subprocess.Popen([str(fake_deploy), "120"])
    try:
        time.sleep(0.3)
        assert any(h[0] == d.pid for h in sb.scan_processes("/proc")[0])
        proc, url, ep, tok = stack()
        p, doc = run_bench(url, ep, tok, tmp_path / "r.json", "--tests", "S-2", "--proc-root", "/proc")
        assert p.returncode == 2 and f"pid {d.pid}" in json.dumps(doc["tests"])
        no_arming(doc)
        p, doc = run_bench(url, ep, tok, tmp_path / "r2.json", "--tests", "S-2")          # default: the fake empty /proc
        assert p.returncode == 0 and by_id(doc)["S-2"]["status"] == "PASS" and doc["args"]["proc_root"].endswith("fake_proc_empty")
    finally:
        d.kill()
        d.wait()


def test_pgrep_x_is_not_used():
    assert "pgrep" not in BENCH.read_text().replace("NOT pgrep -x", "")


def clients(*locals_, pid=None):
    return [{"local": l, "peer": "127.0.0.1:5556", "pid": pid} for l in locals_]


def test_guard_identifies_own_sniffer_without_pids(monkeypatch):
    """Fake ss: pids hidden. Own sniffer = the one end that appeared after the baseline; its local port is pinned."""
    from types import SimpleNamespace
    a = SimpleNamespace(zmq="tcp://127.0.0.1:5556", i_confirm_deploy_stopped=False, ss_path="ss")
    empty = Path(__file__).parent / "_no_such_proc"
    seq = {"v": []}
    monkeypatch.setattr(sb, "port_clients", lambda port, ss="ss": list(seq["v"]))
    st = sb.new_guard_state(5556)
    assert st["baseline"] == []
    seq["v"] = clients("127.0.0.1:40001")
    g = sb.deploy_guard(a, st, wait_own_s=0.3, proc_root=str(empty))
    assert st["own"] == "127.0.0.1:40001" and not g["problems"] and g["needs_confirm"]            # only /proc unreadable -> flag needed
    seq["v"] = clients("127.0.0.1:40001", "127.0.0.1:40002")                                       # the deploy connects later
    g = sb.deploy_guard(a, st, wait_own_s=0.3, proc_root=str(empty))
    assert any("another client" in x and "40002" in x for x in g["problems"]) and not g["ok"]
    seq["v"] = clients("127.0.0.1:40002")                                                          # our own end vanished, a stranger remains
    assert not sb.deploy_guard(a, st, wait_own_s=0.3, proc_root=str(empty))["ok"]
    # sniffer not connected yet / never: refused, NOT assumed
    seq["v"] = []
    st2 = sb.new_guard_state(5556)
    g = sb.deploy_guard(a, st2, wait_own_s=0.3, proc_root=str(empty))
    assert not g["ok"] and any("own sniffer is not connected" in x for x in g["problems"])
    # a client already there before the sniffer connected: never taken for ours
    seq["v"] = clients("127.0.0.1:40009")
    st3 = sb.new_guard_state(5556)
    g = sb.deploy_guard(a, st3, wait_own_s=0.3, proc_root=str(empty))
    assert not g["ok"] and st3["own"] is None
    # two new ends at once, no pids: ambiguous -> refused
    seq["v"] = []
    st4 = sb.new_guard_state(5556)
    seq["v"] = clients("127.0.0.1:40011", "127.0.0.1:40012")
    g = sb.deploy_guard(a, st4, wait_own_s=0.3, proc_root=str(empty))
    assert not g["ok"] and any("cannot tell" in x for x in g["problems"])


def test_guard_pid_crosscheck(monkeypatch, tmp_path):
    from types import SimpleNamespace
    a = SimpleNamespace(zmq="tcp://127.0.0.1:5556", i_confirm_deploy_stopped=True, ss_path="ss")
    root = Path(__file__).parent / "_no_such_proc"
    rows = {"v": []}
    monkeypatch.setattr(sb, "port_clients", lambda port, ss="ss": list(rows["v"]))
    st = sb.new_guard_state(5556)
    rows["v"] = clients("127.0.0.1:40001", pid=os.getpid()) + clients("127.0.0.1:40002", pid=12345)     # pids visible: ours is picked by pid
    g = sb.deploy_guard(a, st, wait_own_s=0.3, proc_root=str(root))
    assert st["own"] == "127.0.0.1:40001" and any("40002" in x for x in g["problems"]) and not g["ok"]
    # a fake ss executable (the --ss-path hook) is honoured
    fake_ss = tmp_path / "fake_ss.sh"
    fake_ss.write_text("#!/bin/sh\necho '0 0 127.0.0.1:40500 127.0.0.1:5556 users:((\"x\",pid=777,fd=3))'\n")
    fake_ss.chmod(0o755)
    monkeypatch.undo()
    assert sb.port_clients(5556, str(fake_ss)) == [{"local": "127.0.0.1:40500", "peer": "127.0.0.1:5556", "pid": 777}]
