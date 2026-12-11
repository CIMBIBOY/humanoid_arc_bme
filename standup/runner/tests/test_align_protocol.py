"""Alignment with handover/PROTOCOL.md (agent 2, final 04:10): provisional-policy refusal, hash pin, no upright damping."""
import json
import subprocess
import sys

import numpy as np
import pytest

import getup_runner as g
from conftest import RUNNER_DIR, concat, lying, make_tiny_onnx, run, standing


def _layout_with(tmp_path, onnx_path, **extra):
    import yaml
    d = yaml.safe_load(open(RUNNER_DIR / "layout_standup_g1.yaml"))
    d["policy"] = str(onnx_path)
    d.update(extra)
    lp = tmp_path / "layout.yaml"
    lp.write_text(yaml.safe_dump(d))
    return lp


def test_policy_clearance_reads_meta(tmp_path):
    p = tmp_path / "standup.onnx"
    p.write_bytes(b"x")
    assert g.policy_clearance(p)["provisional"] is True                        # no meta file: not cleared
    m = tmp_path / "standup_meta.json"
    for bad in [json.dumps({"checkpoint_note": "r2 iter 693 PROVISIONAL: stands in Isaac"}), "{not json", "[1, 2]",
                json.dumps({"checkpoint_note": "r5", "provisional": True}), json.dumps({"status": "not robust"})]:
        m.write_text(bad)
        assert g.policy_clearance(p)["provisional"] is True, bad
    m.write_text(json.dumps({"checkpoint_note": "r5 iter 900: MuJoCo 10/10"}))
    assert g.policy_clearance(p)["provisional"] is False


def test_current_policy_is_refused_for_s3(lay):
    """The ONNX in policy/onnx at the time of writing is agent 1's provisional r2 export (0/9 in agent 2's full chain)."""
    meta = lay.policy_path.with_name("standup_meta.json")
    if not lay.policy_path.exists():
        pytest.skip("the policy ONNX is not in this checkout (policy/onnx/standup.onnx was not imported)")
    if not meta.exists():
        pytest.skip("no policy meta file present")
    if "provisional" not in meta.read_text().lower():
        pytest.skip("the policy has been replaced by a non-provisional export")
    assert g.policy_refusal(lay) is not None


@pytest.mark.parametrize("case", ["provisional", "unpinned", "wrong_pin", "pinned", "ramp_only"])
def test_cli_run_policy_refusal(tmp_path, case):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import hashlib
    lay0 = g.load_layout(RUNNER_DIR / "layout_standup_g1.yaml")
    onnx_path = tmp_path / "standup.onnx"
    make_tiny_onnx(onnx_path, lay0.obs_dim(), lay0.n_act)
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    note = "PROVISIONAL" if case in ("provisional", "ramp_only") else "cleared r5"
    (tmp_path / "standup_meta.json").write_text(json.dumps({"checkpoint_note": note}))
    pin = {"unpinned": None, "wrong_pin": "0" * 64}.get(case, sha)
    lp = _layout_with(tmp_path, onnx_path, **({"policy_sha256": pin} if pin else {}))
    cmd = [sys.executable, str(RUNNER_DIR / "getup_runner.py"), "run", "--layout", str(lp), "--iface", "lo", "--allow-lowcmd"]
    if case == "ramp_only":
        cmd.append("--ramp-only")
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    txt = out.stdout + out.stderr
    want = {"provisional": "not cleared", "unpinned": "no policy_sha256", "wrong_pin": "pins"}.get(case)
    assert out.returncode == 1, txt
    if want:
        assert "REFUSED" in out.stdout and want in out.stdout, txt
    else:   # past the policy check: stops at the next refusal (no terminal on stdin)
        assert "terminal on stdin" in out.stdout and "not cleared" not in out.stdout, txt


def test_upright_robot_is_never_damped_without_d(lay):
    """Every non-operator fault on a robot that has stood (and is not down) keeps the policy or freezes; no kp = 0 command."""
    tr = concat(lying(0, 3.0), standing(3.0, 4.0))
    tr["temp"][tr["t"] >= 4.0, 3] = 90.0                     # hot knee
    t = tr["t"]
    tr["buttons"][(t >= 5.0) & (t < 5.1)] = g.BTN_B
    r, link, _ = run(tr, lay, keys=[(4.5, "x"), (5.5, "x"), (6.0, "x")])
    assert r.phase == "POLICY_HOLD" and r.fault == "key"
    assert any(reason == "motor_temp" for _t, reason in r.notes)
    assert not [ts for ts, c in link.published if ts > 3.0 and np.all(c.kp == 0)]


def test_stop_during_rise_still_damps(lay):
    """Before the robot has stood (lying or part way up) a stop damps, as before: it is low and a freeze cannot hold it."""
    r, link, _ = run(concat(lying(0, 5.0)), lay, keys=[(3.0, "x")])
    assert r.phase == "DAMP" and r.fault == "key"


def test_soft_fault_while_upright_keeps_hand_over(lay, tmp_path):
    """An overrun-like or temperature fault on an upright robot before the gate is noted; done and the gate still happen."""
    from test_done_replay import full_trace
    tr = full_trace(foreign=[5.6])
    tr["temp"][(tr["t"] >= 5.2) & (tr["t"] < 5.3), 3] = 90.0
    link = g.ReplayLink(tr, can_command=True)
    r = g.Runner(lay, g.__dict__.get("ZeroPolicy") or __import__("conftest").ZeroPolicy(), link, live=True, verbose=False,
                 gate_file=str(tmp_path / "gate"))
    assert r.run() == 0 and r.gate_t is not None and r.phase in ("RELEASED", "FINISHED")
    assert any(reason == "motor_temp" for _t, reason in r.notes)


def test_getup_timeout_upright_is_noted_lying_damps(lay):
    lay.safety.getup_timeout_s = 3.0
    r, _, _ = run(concat(lying(0, 8.0)), lay)
    assert r.fault == "getup_timeout" and r.phase == "DAMP"
    tr = concat(lying(0, 3.0), standing(3.0, 4.0))
    tr["q"][tr["t"] >= 3.0, 3] += 0.3                                         # stands, but never passes the leg check
    r, link, _ = run(tr, lay)
    assert r.phase == "POLICY" and any(reason == "getup_timeout" for _t, reason in r.notes)
    assert lay.safety.__class__().getup_timeout_s == 60.0                     # PROTOCOL section 4


def test_down_after_done_no_handover_is_a_fault(lay):
    from conftest import quat_pitch, segment
    tr = concat(lying(0, 3.0), standing(3.0, 1.5), segment(4.5, 1.5, g.SONIC_DEFAULT, quat_pitch(80)))
    r, _, code = run(tr, lay, handover=False)
    assert r.phase == "DAMP" and r.fault == "down" and code == 2


def test_gate_open_time_limit_and_exception_stay_silent(lay, tmp_path):
    from conftest import ZeroPolicy
    from test_done_replay import full_trace
    link = g.ReplayLink(full_trace(foreign=[5.58]), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "g"), max_seconds=5.53)
    assert r.run() == 0 and not [t for t, _c in link.published if t >= r.gate_t - 1e-9]

    class Flaky(g.ReplayLink):
        def poll_keys(self):
            if r2.phase == "GATE_OPEN":
                raise RuntimeError("broke in the gate window")
            return super().poll_keys()
    link = Flaky(full_trace(foreign=[5.58]), can_command=True)
    r2 = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "g2"))
    try:
        r2.run()
    except RuntimeError:
        pass
    assert r2.gate_t is not None and not [t for t, _c in link.published if r2.gate_t - 1e-9 <= t <= 5.58]


def test_nonfinite_upright_freezes_then_policy_resumes(lay):
    from conftest import ZeroPolicy

    class Glitch(ZeroPolicy):
        def __call__(self, obs):
            a = super().__call__(obs)
            return np.full_like(a, np.nan) if 30 <= self.calls_after_stand() < 32 else a

        def calls_after_stand(self):
            return self.calls - self.stand_calls if self.stand_calls is not None else -1
    pol = Glitch()
    pol.stand_calls = None
    tr = concat(lying(0, 3.0), standing(3.0, 4.0))
    link = g.ReplayLink(tr, can_command=True)
    r = g.Runner(lay, pol, link, live=True, verbose=False, handover=False)
    orig = r.tick

    def tick(t):
        if pol.stand_calls is None and t >= 4.0:
            pol.stand_calls = pol.calls
        orig(t)
    r.tick = tick
    r.run()
    ph = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert "ESTOP_HOLD" in ph and ph[-1] == "POLICY_HOLD" and r.phase == "POLICY_HOLD", ph
    assert not [t for t, c in link.published if t > 3.0 and np.all(c.kp == 0)]


def test_finished_check_matches_agent2(lay):
    """Same synthetic samples through the runner's check and agent 2's handover_common.FinishedCheck (height excluded: the
    two use different FK code; both near 0.757 m at the default pose)."""
    import importlib.util
    p = RUNNER_DIR.parent / "handover" / "handover_common.py"
    if not p.exists():
        pytest.skip("handover_common.py not present")
    sys.path.insert(0, str(p.parent))
    try:
        spec = importlib.util.spec_from_file_location("handover_common", p)
        hc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hc)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"handover_common not importable here: {e!r}")
    from types import SimpleNamespace
    from conftest import quat_pitch
    rng = np.random.default_rng(1)
    for trial in range(6):
        a, b = g.FinishedCheck(lay.done), hc.FinishedCheck()
        tilt0, dq0 = [1.0, 2.9, 3.2, 2.0, 2.0, 2.0][trial], [0.1, 0.1, 0.1, 0.32, 0.25, 0.1][trial]
        res_a, res_b = [], []
        for k in range(60):
            t = k * 0.02
            q = g.SONIC_DEFAULT + rng.uniform(-0.05, 0.05, 29)
            dq = np.r_[np.full(15, dq0), np.full(14, 0.2)] * (1 + 0.05 * np.sin(k))
            quat = quat_pitch(tilt0)
            gyro = np.array([0.1, 0, 0])
            h_a = g.estimate_height(q, quat)[0]
            res_a.append(a.update(t, SimpleNamespace(q=q, dq=dq, gyro=gyro), h_a, g.tilt_deg(quat)))
            res_b.append(b.update(t, q, dq, quat, gyro))
        assert res_a == res_b, (trial, a.last, b.last)
