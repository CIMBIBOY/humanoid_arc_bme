"""getup_scripted.py: the scripted player on the current runner (Opus review 2026-12-11, section 2)."""
import json
import signal
import subprocess
import sys

import numpy as np
import pytest

import getup_runner as g
from conftest import RUNNER_DIR, SUPINE, UPRIGHT, concat, lying, quat_pitch, segment, standing

SCRIPTED = RUNNER_DIR.parent / "scripted"
if not (SCRIPTED / "player_core.py").exists():
    pytest.skip("scripted/player_core.py not present", allow_module_level=True)
import getup_scripted as gs  # noqa: E402

V8 = SCRIPTED / "traj" / "getup_v8.npz"
V9 = SCRIPTED / "traj" / "getup_v9.npz"
SCR_LAYOUT = RUNNER_DIR / "layout_scripted_g1.yaml"


def make_traj(T=150, floor_rows=0, stance_lim=10.0, q_floor=None):
    """Synthetic plan: `floor_rows` rows at q_floor (bal 0, no envelope = 180), then SONIC's default pose (bal 1)."""
    q = np.tile(g.SONIC_DEFAULT, (T, 1))
    if floor_rows:
        q[:floor_rows] = q_floor if q_floor is not None else g.SONIC_DEFAULT
    bal = np.r_[np.zeros(floor_rows), np.ones(T - floor_rows)]
    lim = np.where(bal > 0, stance_lim, 180.0)
    return {"q_ref": q, "kp": np.tile(g.SONIC_KP, (T, 1)), "kd": np.tile(g.SONIC_KD, (T, 1)), "bal": bal,
            "com_b": np.zeros((T, 3)), "e_ref": np.zeros((T, 2)), "phase": (bal > 0).astype(int),
            "phase_names": ["floor", "stand"], "tilt_lim": lim, "dt": 0.02, "kx": 0.0, "kv": 0.0, "ky": 0.0, "kvy": 0.0,
            "max_shift": 0.0, "T": T, "t_end": T * 0.02}


@pytest.fixture
def slay():
    return g.load_layout(SCR_LAYOUT)


def srun(trace, lay, traj, keys=None, handover=False, **kw):
    gs.ScriptedRunner.traj = traj
    link = g.ReplayLink(trace, keys=keys, can_command=True)
    r = gs.ScriptedRunner(lay, None, link, live=True, handover=handover, verbose=False, **kw)
    code = r.run()
    return r, link, code


def damped_after(link, t0):
    return [t for t, c in link.published if t > t0 and np.all(c.kp == 0)]


def test_layout_pins_v9(slay):
    assert slay.scripted["traj_sha256"] == gs.sha256_file(V9) == "8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c"
    assert slay.scripted["floor_tilt_max_deg"] == 110.0 and slay.scripted["floor_tilt_max_retry_deg"] == 135.0
    assert slay.done.tilt_deg == 3.0 and slay.done.hold_s == 0.5


@pytest.mark.parametrize("path", [V8, V9])
def test_v8_v9_pass_checks(path):
    tr, probs, sha = gs.load_checked(path)
    assert probs == [] and tr["T"] == 1124
    assert float(tr.get("retry_fwd_z", 0.3)) == (0.0 if path == V9 else 0.3)


def test_standing_plan_done_then_policy_hold(slay):
    r, link, code = srun(standing(0, 7.0), slay, make_traj())
    ph = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert ph == ["RAMP", "POLICY", "POLICY_HOLD"] and code == 0
    assert 4.99 <= r.done_t <= 5.1                     # plan ends at 2 s ramp + 3 s
    assert not damped_after(link, 0.1)


@pytest.mark.parametrize("case", ["stale_016", "tick_frozen", "dq_spike", "two_keys", "tilt35_once", "plan_tilt", "nan_quat"])
def test_upright_single_faults_never_damp(slay, case):
    """The Opus review's list of single faults that damped an upright robot in the stale base: none may damp here."""
    traj = make_traj(T=400)
    keys = None
    if case == "stale_016":
        tr = concat(standing(0, 4.0), standing(4.16, 3.0))
    else:
        tr = concat(standing(0, 7.0))
        m = (tr["t"] >= 4.0) & (tr["t"] < 4.01)
        if case == "tick_frozen":
            mm = (tr["t"] >= 4.0) & (tr["t"] < 4.16)
            tr["tick"][mm] = tr["tick"][mm][0]
        elif case == "dq_spike":
            tr["dq"][m, 20] = 30.0                     # one raw sample far above the wrist's limit
        elif case == "two_keys":
            keys = [(4.0, "x"), (4.0, "x")]
        elif case == "tilt35_once":
            tr["quat"][m] = quat_pitch(35)
        elif case == "plan_tilt":
            tr["quat"][(tr["t"] >= 4.0) & (tr["t"] < 4.5)] = quat_pitch(15)   # beyond the 10 deg stance envelope
        elif case == "nan_quat":
            tr["quat"][m] = np.nan
    r, link, _ = srun(tr, slay, traj, keys=keys)
    assert not damped_after(link, 0.1), (case, r.events)
    assert r.phase in ("POLICY", "POLICY_HOLD", "ESTOP_HOLD"), (case, r.phase)
    if case == "dq_spike":
        assert r.fault is None                         # one raw sample: not even a fault (two in a row needed)


def test_sigterm_and_ctrl_c_do_not_damp_upright():
    import queue
    from types import SimpleNamespace
    keys = SimpleNamespace(q=queue.SimpleQueue(), hup=False)
    h = g.make_signal_handlers(SimpleNamespace(phase="POLICY_HOLD"), keys)
    h[signal.SIGTERM](0, None)
    h[signal.SIGINT](0, None)
    assert [keys.q.get_nowait() for _ in range(2)] == ["x", "x"]


def test_floor_fall_check(slay):
    """Floor rows have no trajectory envelope (180); the finite floor limit (100 deg) catches a roll past flat -> damping."""
    lq = lying(0, 1.0)["q"][0]
    traj = make_traj(T=600, floor_rows=600, q_floor=lq)
    ok, _, _ = srun(concat(lying(0, 6.0)), slay, traj)
    assert ok.fault is None and ok.phase == "POLICY"
    tr = concat(lying(0, 4.0), segment(4.0, 2.0, lq, quat_pitch(-120)))
    r, link, _ = srun(tr, slay, traj)
    assert r.fault == "plan_deviation" and r.phase == "DAMP"
    assert any("on the floor" in m for _t, m in r.events)


def test_wrist_end_stop(slay):
    """Decision (README): a wrist pushed > 0.10 rad past its range on the floor is a joint_range fault -> damping (the robot
    is at most at sitting height; damping unloads the wrist). Up to 0.10 rad past (MuJoCo reached 0.05): no fault."""
    lq = lying(0, 1.0)["q"][0]
    traj = make_traj(T=600, floor_rows=600, q_floor=lq)
    hi = g.JOINT_RANGE[20, 1]
    for over, fault in ((0.08, None), (0.12, "joint_range")):
        tr = concat(lying(0, 6.0))
        tr["q"][tr["t"] >= 4.0, 20] = hi + over
        r, _, _ = srun(tr, slay, traj)
        assert r.fault == fault, (over, r.events)


def test_velocity_fault_needs_two_ticks(lay):
    from conftest import run
    tr = concat(lying(0, 5.0))
    m = (tr["t"] >= 3.0) & (tr["t"] < 3.02)            # 20 ms: one tick
    tr["dq"][m, 3] = 40.0
    r, _, _ = run(tr, lay)
    assert r.fault is None
    m = (tr["t"] >= 3.0) & (tr["t"] < 3.05)            # 50 ms: two or more ticks
    tr["dq"][m, 3] = 40.0
    r, _, _ = run(tr, lay)
    assert r.fault == "joint_velocity" and r.phase == "DAMP"


class FakeStarter:
    def __init__(self, connected=True):
        self.conn, self.opened, self.cancelled = connected, [], False

    def connected(self):
        return self.conn

    def gate_opened(self):
        self.opened.append(True)

    def cancel_start(self):
        self.cancelled = True

    def request_stop(self):
        self.stops = getattr(self, "stops", 0) + 1

    def summary(self):
        return {"opened": len(self.opened), "cancelled": self.cancelled}


def test_scripted_gate_with_starter(slay, tmp_path):
    st = FakeStarter()
    tr = concat(standing(0, 7.0), foreign=[5.10])
    r, link, code = srun(tr, slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=st)
    assert code == 0 and r.gate_t is not None and st.opened == [True] and not st.cancelled
    assert not [t for t, _c in link.published if t >= r.gate_t - 1e-9]


def test_gate_waits_for_zmq_peer(slay, tmp_path):
    st = FakeStarter(connected=False)
    r, _, _ = srun(concat(standing(0, 7.0)), slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=st)
    assert r.gate_t is None and not (tmp_path / "gate").exists() and st.opened == []
    assert any("no ZMQ peer" in m for _t, m in r.events)


def test_gate_failure_cancels_start(slay, tmp_path):
    st = FakeStarter()
    r, _, _ = srun(concat(standing(0, 7.0)), slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=st)
    assert r.gate_failed and st.cancelled


def _cli(tmp_path, *args, layout_extra=None):
    import yaml
    d = yaml.safe_load(open(SCR_LAYOUT))
    if layout_extra is not None:
        d["scripted"] = layout_extra
    lp = tmp_path / "l.yaml"
    lp.write_text(yaml.safe_dump(d))
    return subprocess.run([sys.executable, str(RUNNER_DIR / "getup_scripted.py"), "--traj", str(V9), *args, "--layout", str(lp)],
                          capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)


@pytest.mark.parametrize("pin, ramp, want", [("ok", False, "terminal on stdin"), ("none", False, "pins no trajectory"),
                                             ("wrong", False, "not the layout's"), ("wrong", True, "not the layout's")])
def test_cli_trajectory_pin(tmp_path, pin, ramp, want):
    sha = gs.sha256_file(V9)
    extra = {"ok": {"traj_sha256": sha}, "none": {}, "wrong": {"traj_sha256": "0" * 64}}[pin]
    args = ["run", "--iface", "lo", "--allow-lowcmd"] + (["--ramp-only"] if ramp else [])
    out = _cli(tmp_path, *args, layout_extra=extra)
    assert out.returncode == 1 and want in out.stdout, out.stdout + out.stderr


def test_cli_no_envelope_flag_refused(tmp_path):
    out = _cli(tmp_path, "check", "--no-envelope-ok")
    assert out.returncode == 1 and "does not exist" in out.stdout


def test_cli_gate_refuses_running_deploy_order(tmp_path, monkeypatch):
    """Start order: runner first. With the gate, `run` refuses when a deploy already runs (tested through main())."""
    monkeypatch.setattr(g, "sonic_running", lambda: True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    gs.ScriptedRunner.traj = gs.load_checked(V9)[0]
    code = g.main(["run", "--layout", str(SCR_LAYOUT), "--iface", "lo", "--allow-lowcmd", "--sonic-gate-file",
                   str(tmp_path / "gate"), "--sonic-log", str(tmp_path / "s.log")], runner_cls=gs.ScriptedRunner,
                  policy_loader=lambda lay: None, refusal=lambda lay: None)
    assert code == 1


def test_cli_check_v8(tmp_path):
    out = _cli(tmp_path, "check")
    assert out.returncode == 0 and "sha256 " + gs.sha256_file(V9) in out.stdout, out.stdout + out.stderr


def test_freeze_stops_plan_clock_and_resumes_at_that_row(slay):
    """ESTOP_HOLD (stale lowstate) freezes the plan at the fault row; the resume continues there, not N s later."""
    T = 400
    traj = make_traj(T=T)
    traj["q_ref"][:, 3] = g.SONIC_DEFAULT[3] + np.linspace(0, 0.1, T)   # a slowly moving knee target marks the row
    tr = concat(standing(0, 3.0), standing(3.5, 3.0))                   # 0.5 s gap at 3.0 (plan t = 1.0 s, row ~50)
    r, link, _ = srun(tr, slay, traj)
    ph = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert "ESTOP_HOLD" in ph and r.phase == "POLICY_HOLD"
    assert r.player.freeze_i is not None and 45 <= r.player.freeze_i <= 60



def _retry_traj(T=900, retry_row=734, retry_max=2):
    lq = lying(0, 1.0)["q"][0]
    tr = make_traj(T=T, floor_rows=T, q_floor=lq)
    tr.update(retry_row=retry_row, retry_max=retry_max, retry_fwd_z=0.0)
    return tr, lq


@pytest.mark.parametrize("tilt, row_t, retry_max, fault", [
    (125.0, 8.0, 2, None),               # failed push lying curled before the retry window: allowed (up to 135)
    (140.0, 8.0, 2, "plan_deviation"),   # past 135 even before the retry window: damping
    (125.0, 8.0, 0, "plan_deviation"),   # no retry in the plan: the 110 limit
    (125.0, 18.0, 2, "plan_deviation"),  # after the retry window (row 784 = 15.7 s after the policy start): 110
])
def test_floor_limit_lets_the_retry_happen(slay, tilt, row_t, retry_max, fault):
    """Plan rows run from the policy start (2 s ramp). row_t = seconds after the policy start when the robot tilts."""
    traj, lq = _retry_traj(retry_max=retry_max)
    t1 = 2.0 + row_t
    tr = concat(lying(0, t1), segment(t1, 1.0, lq, quat_pitch(-tilt)))
    gs.ScriptedRunner.traj = traj
    link = g.ReplayLink(tr, can_command=True)
    r = gs.ScriptedRunner(slay, None, link, live=True, handover=False, verbose=False)
    r.player.retry_fwd_z = 2.0          # the player's retry never fires here (the runner's on-back test uses 0.0)
    r.run()
    assert r.fault == fault, (tilt, row_t, retry_max, r.events[-3:])
    if fault:
        assert r.phase == "DAMP"


def test_floor_limit_back_to_110_when_retries_used(slay):
    traj, lq = _retry_traj()
    gs.ScriptedRunner.traj = traj
    link = g.ReplayLink(concat(lying(0, 12.0), segment(12.0, 1.0, lq, quat_pitch(-125))), can_command=True)
    r = gs.ScriptedRunner(slay, None, link, live=True, handover=False, verbose=False)
    r.player.retries = r.player.retry_max                   # both retries used up
    r.run()
    assert r.fault == "plan_deviation"


def test_curled_failed_push_reaches_the_retry_under_the_runner(slay):
    """The Isaac failure mode: lying curled on the back at ~120 deg (pelvis x axis up) from row ~545 on. Under the runner
    it must reach the retry window (rows 734-784) and the player must restart the plan (v9: retry_fwd_z 0.0), no fault."""
    traj, lq = _retry_traj()
    traj["retry_fwd_z"] = 0.0
    t1 = 2.0 + 545 * 0.02
    tr = concat(lying(0, t1), segment(t1, 6.0, lq, quat_pitch(-120)))
    r, link, _ = srun(tr, slay, traj)
    assert r.fault is None and r.player.retries >= 1 and r.phase == "POLICY", r.events[-3:]


def test_last_retry_from_a_curl_is_not_damped(slay):
    """Sonnet finding: on the LAST retry the player increments retries before the runner checks the limit; the restarted
    plan must still get the retry limit while the robot is curled (until it first comes below 110 deg)."""
    traj, lq = _retry_traj()
    traj["retry_fwd_z"] = 0.0
    gs.ScriptedRunner.traj = traj
    t1 = 2.0 + 545 * 0.02
    link = g.ReplayLink(concat(lying(0, t1), segment(t1, 8.0, lq, quat_pitch(-120))), can_command=True)
    r = gs.ScriptedRunner(slay, None, link, live=True, handover=False, verbose=False)
    r.player.retries = r.player.retry_max - 1           # one retry left: the next one is the last
    r.run()
    assert r.player.retries == r.player.retry_max and r.fault is None and r.phase == "POLICY", r.events[-3:]


def test_rolled_onto_front_gets_the_110_limit(slay):
    """Pelvis x axis pointing DOWN at 125 deg (rolled past flat towards the front): no retry would pick it up -> damped."""
    traj, lq = _retry_traj()
    t1 = 2.0 + 545 * 0.02
    tr = concat(lying(0, t1), segment(t1, 1.0, lq, quat_pitch(125)))
    r, _, _ = srun(tr, slay, traj)
    assert r.fault == "plan_deviation" and r.phase == "DAMP"


def test_frozen_plan_gets_the_110_limit(slay):
    traj, lq = _retry_traj()
    gs.ScriptedRunner.traj = traj
    link = g.ReplayLink(concat(lying(0, 12.0), segment(12.0, 1.0, lq, quat_pitch(-125))), can_command=True)
    r = gs.ScriptedRunner(slay, None, link, live=True, handover=False, verbose=False)
    r.player.freeze_i = 300
    r.player.t0 = 2.0
    r.run()
    assert r.fault == "plan_deviation"


@pytest.mark.parametrize("quat", [
    [0.4354, 0.4592, 0.6793, -0.3716],   # Isaac run_v9 k5 at its damping tick (tilt 110.2, pelvis x-axis z -0.93)
    [0.4884, 0.3685, 0.7343, -0.2940],   # Isaac run_v9 k8 (tilt 110.5, x-axis z -0.93)
])
def test_isaac_run_v9_rolled_failures_stay_damped(slay, quat):
    """Isaac run_v9 k5/k8: the push rolled the robot onto its side (rows ~330-350) and over onto its front (x-axis z
    -0.9). The player's retry needs x-axis z > 0 and could never pick it up, so the 110 deg limit is correct there."""
    traj, lq = _retry_traj()
    q = np.array(quat) / np.linalg.norm(quat)
    assert g.quat_to_rot(q)[2, 0] < -0.9
    t1 = 2.0 + 543 * 0.02
    r, _, _ = srun(concat(lying(0, t1), segment(t1, 1.0, lq, q)), slay, traj)
    assert r.fault == "plan_deviation" and r.phase == "DAMP"


# ---- S6: soft faults on the floor are noted within a finite budget (the plan's retry window keeps its chance); hard faults still damp
def _floor_burst(slay, ms, field="dq", joint=3, value=40.0, reposition=None):
    tr = concat(lying(0, 6.0))
    m = (tr["t"] >= 3.0) & (tr["t"] < 3.0 + ms / 1000.0)
    tr[field][m, joint] = value
    lq = lying(0, 1.0)["q"][0]
    return srun(tr, slay, make_traj(T=400, floor_rows=300, q_floor=lq), **({} if reposition is None else {"reposition": reposition}))


def test_s6_short_velocity_burst_on_the_floor_is_noted_not_damped(slay):
    r, link, _ = _floor_burst(slay, 200)                       # 10 ticks of an over-limit velocity on a lying robot
    assert r.fault is None and any(why == "joint_velocity" for _t, why in r.notes)
    assert not damped_after(link, 3.0)


def test_s6_persistent_velocity_fault_on_the_floor_still_damps(slay):
    r, link, _ = _floor_burst(slay, 800)                       # 40 ticks > the 25-tick budget
    assert r.fault == "joint_velocity" and damped_after(link, 3.0)
    assert min(damped_after(link, 3.0)) - 3.0 <= 0.6 + 1e-6    # damped when the budget runs out, not later


def test_s6_hard_faults_are_never_softened(slay):
    r, link, _ = _floor_burst(slay, 100, field="temp", joint=3, value=120.0)
    assert r.fault is not None and damped_after(link, 3.0)


def test_s6_upright_robot_is_not_covered_by_the_floor_budget(slay):
    tr = concat(standing(0, 6.0))
    m = (tr["t"] >= 3.0) & (tr["t"] < 3.2)
    tr["dq"][m, 3] = 40.0
    r, link, _ = srun(tr, slay, make_traj())
    assert not damped_after(link, 3.0)                         # upright: noted only (never damp an upright robot), unchanged
    assert r.floor_soft_fault(4.0, "joint_velocity") is False


def test_s6_rl_runner_keeps_the_strict_table():
    assert g.Runner.floor_soft_faults is False and gs.ScriptedRunner.floor_soft_faults is True
