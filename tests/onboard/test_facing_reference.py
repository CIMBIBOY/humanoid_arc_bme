"""Safety review BLOCKER-1 / MEDIUM-6 / LOW-1: the deploy's facing is absolute in the frame fixed at the policy's first start."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard.runtime import groot_controller as G


def _state(yaw):
    return SimpleNamespace(imu=SimpleNamespace(quat=(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))), joint_names=(), joint_pos=())


def _facing(tx):
    f = [d for k, d in tx.decoded() if k == "planner"][-1]["facing"]
    return math.atan2(f[1], f[0])


def _ctl(tx, **kw):
    return G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0, **kw)


def test_rearm_keeps_the_current_heading_no_turn_back(tmp_path):
    tx = G.FakeTransport()
    c = _ctl(tx, facing_state_path=str(tmp_path / "f.json"))
    c.confirm_deploy_restarted()                                   # first use: the operator restarted the deploy
    c.on_arm(0.0, _state(0.4))                                     # the policy starts at IMU yaw 0.4: deploy frame
    yaw = 0.4
    for k in range(1, 41):                                         # turn ~1 rad (the IMU follows)
        c.step(0.05 * k, 0.05, _state(yaw), (0.0, 0.0, 0.5))
        yaw += 0.025
    c.stop(2.1)
    turned = _facing(tx)
    assert turned == pytest.approx(1.0, abs=0.05)
    c.on_arm(3.0, _state(yaw))                                     # re-arm: no reset to 0
    c.step(3.05, 0.05, _state(yaw), (0.0, 0.0, 0.0))
    assert _facing(tx) == pytest.approx(yaw - 0.4, abs=1e-6)       # the CURRENT heading in the deploy frame
    d = json.load(open(tmp_path / "f.json"))
    assert d["yaw0"] == pytest.approx(0.4)


def test_serve_restart_recovers_the_reference_from_the_file(tmp_path):
    p = str(tmp_path / "f.json")
    c = _ctl(G.FakeTransport(), facing_state_path=p)
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _state(0.4))
    tx2 = G.FakeTransport()
    c2 = _ctl(tx2, facing_state_path=p)                            # a new serve process, the deploy still running
    assert c2.ready()[0]
    c2.on_arm(0.0, _state(1.9))
    c2.step(0.05, 0.05, _state(1.9), (0.0, 0.0, 0.0))
    assert _facing(tx2) == pytest.approx(1.5, abs=1e-6)


def test_missing_reference_refuses_until_the_deploy_restart_is_confirmed(tmp_path):
    c = _ctl(G.FakeTransport(), facing_state_path=str(tmp_path / "none.json"))
    ok, why = c.ready()
    assert not ok and "restart the SONIC deploy, then ARM" in why
    with pytest.raises(RuntimeError):
        c.on_arm(0.0, _state(0.0))
    c.confirm_deploy_restarted()
    assert c.ready()[0]


def test_without_a_state_file_or_imu_the_facing_is_never_reset_on_rearm():
    tx = G.FakeTransport()
    c = _ctl(tx)
    c.on_arm(0.0, None)
    for k in range(1, 21):
        c.step(0.05 * k, 0.05, None, (0.0, 0.0, 0.5))
    c.stop(1.1)
    before = _facing(tx)
    c.on_arm(2.0, None)
    c.step(2.05, 0.05, None, (0.0, 0.0, 0.0))
    assert _facing(tx) == pytest.approx(before, abs=1e-6) and abs(before) > 0.4


def test_facing_target_lead_is_limited_by_the_measured_heading(tmp_path):
    tx = G.FakeTransport()
    c = _ctl(tx, facing_state_path=str(tmp_path / "f.json"))
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _state(0.0))
    for k in range(1, 61):                                         # commanded 0.5 rad/s for 3 s, but the robot does not turn
        c.step(0.05 * k, 0.05, _state(0.0), (0.0, 0.0, 0.5))
    assert _facing(tx) == pytest.approx(0.5, abs=1e-6)             # at most 0.5 rad ahead of the measured heading


def test_hysteresis_state_is_reset_on_rearm_and_stand_hold():
    c = _ctl(G.FakeTransport(), walk_hysteresis={"enabled": True, "start_speed": 0.3, "continue_speed": 0.1})
    c.on_arm(0.0, None)
    c._cmd = (0.35, 0.0, 0.0)
    c._planner_msg()
    assert c._walking
    c.stop(0.1)
    assert not c._walking
    c.on_arm(0.2, None)
    c._cmd = (0.2, 0.0, 0.0)
    assert G.decode_message(c._planner_msg())[1]["mode"] == G.MODE_IDLE   # from standing 0.2 does not start


# ------------------------------------------------------------------------------------------------------------------- review P4
def _st(yaw, stamp=0.0):
    s = _state(yaw)
    s.stamp = stamp
    return s


def _deploy_ctl(tx, path, dep):
    return G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0, facing_state_path=path, deploy_identity=lambda: dep["id"])


def test_a_restarted_deploy_refuses_arm_until_serve_is_told(tmp_path):
    p = str(tmp_path / "f.json")
    dep = {"id": (100, 5000)}
    c = _deploy_ctl(G.FakeTransport(), p, dep)
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _st(0.4))
    c.stop(1.0)
    dep["id"] = (222, 9000)                                         # 'O' / a crash: a NEW deploy process (new pid and start time)
    with pytest.raises(RuntimeError, match="restart serve with --deploy-restarted"):
        c.on_arm(2.0, _st(1.4, 2.0))
    c2 = _deploy_ctl(G.FakeTransport(), p, dep)                     # a new serve with the stale file: refused too
    with pytest.raises(RuntimeError, match="restarted"):
        c2.on_arm(0.0, _st(1.4))
    c2.confirm_deploy_restarted()                                   # restart confirmed: accepted, new frame
    c2.on_arm(0.0, _st(1.4))
    assert c2._yaw0 == pytest.approx(1.4) and c2._deploy_id == (222, 9000)


def test_deploy_restarted_flag_reused_while_the_same_deploy_runs_is_refused(tmp_path):
    p = str(tmp_path / "f.json")
    dep = {"id": (100, 5000)}
    c = _deploy_ctl(G.FakeTransport(), p, dep)
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _st(0.4))
    c2 = _deploy_ctl(G.FakeTransport(), p, dep)                     # serve restarted from shell history WITH --deploy-restarted
    c2.confirm_deploy_restarted()
    assert json.load(open(p))["yaw0"] is None                       # the old file is cleared at once
    with pytest.raises(RuntimeError, match="same process as before"):
        c2.on_arm(0.0, _st(1.0))
    dep["id"] = None
    c3 = _deploy_ctl(G.FakeTransport(), str(tmp_path / "g.json"), dep)
    c3.confirm_deploy_restarted()
    with pytest.raises(RuntimeError, match="deploy not found"):
        c3.on_arm(0.0, _st(1.0))


def test_no_or_stale_imu_refuses_arm_with_a_facing_file(tmp_path):
    c = _deploy_ctl(G.FakeTransport(), str(tmp_path / "f.json"), {"id": (1, 2)})
    c.confirm_deploy_restarted()
    with pytest.raises(RuntimeError, match="no fresh IMU"):
        c.on_arm(0.0, None)
    with pytest.raises(RuntimeError, match="no fresh IMU"):
        c.on_arm(5.0, _st(0.0, stamp=4.0))                          # 1 s old


@pytest.mark.parametrize("offset", [1.0, 2.5])
def test_a_wrong_yaw0_cannot_spin_the_robot(tmp_path, offset):
    """probe_spin: the deploy turns toward the facing at <= 0.5 rad/s; yaw0 off by `offset`. Must end bounded (saturation fault)."""
    tx = G.FakeTransport()
    c = _deploy_ctl(tx, str(tmp_path / "f.json"), {"id": (1, 2)})
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _st(0.0))
    c._yaw0 = -offset                                               # the wrong frame (what a restarted deploy without the check gave)
    robot, t, turned = 0.0, 0.0, 0.0
    for _ in range(400):                                            # 20 s
        t += 0.05
        c.step(t, 0.05, _st(robot, t), (0.0, 0.0, 0.0))
        f = _facing(tx)
        # the deploy's frame is the TRUE one (yaw0 0): it turns the robot toward the facing it was sent
        err = math.remainder(f - robot, 2 * math.pi)
        d = max(-0.025, min(0.025, err))
        robot += d
        turned += abs(d)
        if c.fault():
            break
    assert c.fault() and "saturated" in c.fault() and c.stand_hold
    assert turned <= 1.0 * 0.5 + 0.05                               # < 1 s of turning before the fault
    after = 0.0
    for _ in range(200):                                            # after the fault the facing is frozen: the turn ends
        t += 0.05
        c.pump(t)
        err = math.remainder(_facing(tx) - robot, 2 * math.pi)
        d = max(-0.025, min(0.025, err))
        robot += d
        after += abs(d)
    assert after + turned <= offset + 0.05 and abs(math.remainder(_facing(tx) - robot, 2 * math.pi)) < 0.05   # one bounded turn, then stands
    # (the identity check at ARM is what keeps a wrong frame from being used at all; this is the defence behind it)


def test_stop_before_the_first_arm_sends_nothing(tmp_path):
    """probe_stop_first: serve restarted while the deploy runs; STOP (or a fault, or an unauthenticated /api/stop) before any ARM."""
    tx = G.FakeTransport()
    c = _deploy_ctl(tx, str(tmp_path / "f.json"), {"id": (1, 2)})
    c.stop(0.0)
    c.emergency_stop(0.1)
    c.damp(0.2)
    for k in range(20):
        c.pump(0.3 + 0.05 * k)
    assert tx.sent == [] and not c.stand_hold


def _fake_proc(tmp_path, procs):
    root = tmp_path / "proc"
    for pid, argv, start in procs:
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        fields = ["S"] + ["0"] * 18 + [str(start)] + ["0"] * 10
        (d / "stat").write_text(f"{pid} ({Path_name(argv[0])}) " + " ".join(fields))
    return str(root)


def Path_name(a):
    return a.rsplit("/", 1)[-1][:15]


def test_find_deploy_matches_the_executable_not_an_argument(tmp_path):
    root = _fake_proc(tmp_path, [
        (101, ["sleep", "100", "/home/u/gear_sonic_deploy/g1_deploy_onnx_ref"], 11),              # the path only in an argument
        (102, ["python3", "guarded_run.py", "--deploy-dir", "/w/GR00T/gear_sonic_deploy"], 12),   # a launcher
        (103, ["tail", "-f", "/w/gear_sonic_deploy/log.txt"], 13),
    ])
    assert G.find_deploy(proc=root) is None
    root2 = _fake_proc(tmp_path / "b", [(104, ["sleep", "5", "g1_deploy_onnx_ref"], 14),
                                         (105, ["/opt/gear_sonic_deploy/build/g1_deploy_onnx_ref", "--input-type", "zmq_manager"], 4242)])
    assert G.find_deploy(proc=root2) == (105, 4242)


def test_cli_refuses_an_unknown_deploy_identity(tmp_path):
    import shutil
    import yaml
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    from humanoid_arc_bme.onboard.runtime.cli import build_operator
    from tests.onboard.test_web import Args
    cfg = tmp_path / "cfg"
    shutil.copytree(CONFIG_DIR, cfg)
    rc = yaml.safe_load((cfg / "robot_runtime.yaml").read_text())
    rc["groot"]["deploy_identity"] = "pid"
    (cfg / "robot_runtime.yaml").write_text(yaml.safe_dump(rc))
    a = Args(tmp_path)
    a.groot, a.config_dir = True, str(cfg)
    with pytest.raises(SystemExit, match="deploy_identity"):
        build_operator(a)


# ---- auto_deploy_restart (2026-12-15): a restarted deploy needs no --deploy-restarted -------------------------------------------------
def _auto_ctl(path, dep, start_wall=lambda d: (30.0, 1000.0), **kw):
    return G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, clock=lambda: 0.0, facing_state_path=path,
                                    deploy_identity=lambda: dep["id"], deploy_age=start_wall, auto_deploy_restart=True, **kw)


def test_auto_restart_first_use_without_a_file(tmp_path):
    dep = {"id": (100, 5000)}
    c = _auto_ctl(str(tmp_path / "f.json"), dep)
    assert c.ready()[0]
    c.on_arm(0.0, _st(0.4))
    assert c._yaw0 == pytest.approx(0.4) and c._deploy_id == (100, 5000) and c.last_auto_restart is not None


def test_auto_restart_after_the_deploy_was_restarted(tmp_path):
    p = str(tmp_path / "f.json")
    dep = {"id": (100, 5000)}
    c = _auto_ctl(p, dep, start_wall=lambda d: (30.0, 1e12))
    c.on_arm(0.0, _st(0.4))
    c.stop(1.0)
    dep["id"] = (222, 9000)                                         # a NEW deploy
    c.on_arm(2.0, _st(1.4, 2.0))                                    # no flag, no refusal
    assert c._yaw0 == pytest.approx(1.4) and c._deploy_id == (222, 9000)


def test_auto_restart_accepts_a_deploy_older_than_ten_minutes_but_never_the_same_process(tmp_path):
    p = str(tmp_path / "f.json")
    dep = {"id": (100, 5000)}
    c = _auto_ctl(p, dep, start_wall=lambda d: (3600.0, 1.0))      # started an hour ago, before the file's stamp: still a new deploy
    c.on_arm(0.0, _st(0.4))
    c.stop(1.0)
    dep["id"] = (222, 9000)
    c.on_arm(2.0, _st(1.4, 2.0))
    assert c._deploy_id == (222, 9000)
    c.stop(3.0)
    c.confirm_deploy_restarted()                                    # a second confirm for the SAME deploy (flag from shell history)
    with pytest.raises(RuntimeError, match="same process"):
        c.on_arm(4.0, _st(1.4, 4.0))


def test_auto_restart_off_keeps_the_old_refusal(tmp_path):
    p = str(tmp_path / "f.json")
    dep = {"id": (100, 5000)}
    c = _deploy_ctl(G.FakeTransport(), p, dep)
    c.confirm_deploy_restarted()
    c.on_arm(0.0, _st(0.4))
    c.stop(1.0)
    dep["id"] = (222, 9000)
    with pytest.raises(RuntimeError, match="--deploy-restarted"):
        c.on_arm(2.0, _st(1.4, 2.0))
