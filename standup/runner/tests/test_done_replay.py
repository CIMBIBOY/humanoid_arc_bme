"""Done detection on synthetic traces, the full replay flow (ramp -> policy -> done -> blend -> hold -> SONIC takes over), logs."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import getup_runner as g
from conftest import RUNNER_DIR, UPRIGHT, concat, lying, make_tiny_onnx, quat_pitch, run, segment, standing


def det(lay):
    return g.FinishedCheck(lay.done)


def feed(d, t0, dur, height, tilt, gyro=0.0, dqmax=0.0, dqarm=0.0, legerr=0.0, hz=50):
    """PROTOCOL section 2 check fed with synthetic samples (dq is low-passed inside the check)."""
    from types import SimpleNamespace
    res = []
    for k in range(int(dur * hz)):
        t = t0 + k / hz
        h = height(t) if callable(height) else height
        q = g.SONIC_DEFAULT.copy()
        q[3] += legerr
        dq = np.r_[np.full(15, dqmax), np.full(14, dqarm)]
        s = SimpleNamespace(q=q, dq=dq, gyro=np.array([gyro, 0, 0]))
        res.append(d.update(t, s, h, tilt))
    return res


def test_done_after_hold_time(lay):
    assert (lay.done.tilt_deg, lay.done.gyro_rad_s, lay.done.dq_legs_rad_s, lay.done.dq_arms_rad_s, lay.done.height_m,
            lay.done.leg_err_rad, lay.done.hold_s) == (3.0, 0.25, 0.3, 0.6, 0.70, 0.15, 0.5)      # PROTOCOL.md section 2
    d = det(lay)
    r = feed(d, 0.0, 2.0, 0.75, 2.5)
    first = r.index(True) / 50
    assert 0.48 <= first <= 0.52


@pytest.mark.parametrize("kw", [dict(tilt=3.5), dict(gyro=0.3), dict(dqmax=0.35), dict(dqarm=0.7), dict(height=0.69),
                                dict(legerr=0.16)])
def test_not_done(lay, kw):
    args = dict(height=0.75, tilt=2.0)
    args.update(kw)
    assert not any(feed(det(lay), 0.0, 3.0, **args))


@pytest.mark.parametrize("kw", [dict(tilt=2.9), dict(gyro=0.24), dict(dqmax=0.29), dict(dqarm=0.59), dict(height=0.71),
                                dict(legerr=0.14)])
def test_done_just_inside(lay, kw):
    args = dict(height=0.75, tilt=2.0)
    args.update(kw)
    assert any(feed(det(lay), 0.0, 3.0, **args))


def test_joint_speed_is_low_passed(lay):
    """One 20 ms spike of 1 rad/s does not reset the check (a raw limit never passed in agent 2's sim: jitter); a steady
    0.4 rad/s does block it."""
    d = det(lay)
    feed(d, 0.0, 0.3, 0.75, 2.0)
    feed(d, 0.3, 0.02, 0.75, 2.0, dqmax=1.0)      # filtered: 0.2 rad/s
    r = feed(d, 0.32, 0.5, 0.75, 2.0)
    assert any(r) and 0.32 + r.index(True) / 50 <= 0.52
    assert not any(feed(det(lay), 0.0, 3.0, 0.75, 2.0, dqmax=0.4))


def test_brief_wobble_resets_timer(lay):
    d = det(lay)
    feed(d, 0.0, 0.4, 0.75, 2.0)
    feed(d, 0.4, 0.1, 0.75, 5.0)        # 0.1 s at 5 deg
    r = feed(d, 0.5, 1.5, 0.75, 2.0)
    first = 0.5 + r.index(True) / 50
    assert first >= 1.0 - 1e-6


def full_trace(foreign=None):
    # lying 3 s, rising (pitch 90 -> 0, joints lying -> default) 2 s, standing 6 s
    a = lying(0, 3.0)
    n = 1000
    s = np.linspace(0, 1, n)
    rise = segment(3.0, 2.0, np.zeros(29), UPRIGHT)
    rise["q"] = (1 - s)[:, None] * a["q"][0] + s[:, None] * g.SONIC_DEFAULT
    rise["quat"] = np.array([quat_pitch(-90 * (1 - x)) for x in s])
    rise["gyro"][:, 1] = math.radians(90) / 2.0
    b = standing(5.0, 6.0)
    return concat(a, rise, b, foreign=foreign)


def test_full_flow_handover(lay, tmp_path):
    tr = full_trace(foreign=[8.5])
    log = tmp_path / "log.npz"
    link = g.ReplayLink(tr, can_command=True)
    from conftest import ZeroPolicy
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, log_path=log)
    code = r.run()
    phases = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert phases[:4] == ["RAMP", "POLICY", "HOLD_FOR_SONIC", "RELEASED"], r.events
    assert code == 0 and r.fault is None
    # ramp: kp rises monotonically from 0 to the layout gains in 2 s, kd from 8 to the layout kd, targets = start pose
    ramp = [(t, c) for t, c in link.published if t < 2.0]
    kps = np.array([c.kp[3] for _t, c in ramp])
    assert kps[0] < 0.05 * lay.kp[3] and np.all(np.diff(kps) > 0)
    assert ramp[0][1].kd[3] == pytest.approx(8.0, abs=0.3)
    assert all(np.allclose(c.q, ramp[0][1].q) for _t, c in ramp)
    # done: after the PROTOCOL check holds 0.5 s (stands still from t = 5.0)
    assert 5.5 <= r.done_t <= 5.55
    # hold for SONIC: the policy keeps driving with its own gains (ZeroPolicy -> default pose targets)
    hold = [c for t, c in link.published if r.done_t + 0.5 < t < 8.5]
    assert hold and all(np.allclose(c.kp, lay.kp) and np.allclose(c.q, g.SONIC_DEFAULT, atol=1e-6) for c in hold)
    # nothing after SONIC's first message
    assert not [t for t, _c in link.published if t > 8.5 + 1e-9]
    # log: arrays, meta, and it is a valid replay file
    z = np.load(log)
    meta = json.loads(str(z["meta"]))
    assert meta["exit_code"] == 0 and len(z["t"]) == len(z["q"]) > 400
    assert z["sent"].sum() == len(link.published)
    g.ReplayLink(str(log))


def test_no_handover_keeps_policy_at_done(lay):
    from conftest import ZeroPolicy
    pol = ZeroPolicy()
    link = g.ReplayLink(full_trace(), keys=[(9.0, "x")], can_command=True)
    r = g.Runner(lay, pol, link, live=True, verbose=False, handover=False)
    r.run()
    phases = [m.split()[1] for _t, m in r.events if m.startswith("-> ")]
    assert phases[:3] == ["RAMP", "POLICY", "POLICY_HOLD"]
    after = [c for t, c in link.published if r.done_t + 0.05 < t < 9.0]
    assert after and all(np.allclose(c.kp, lay.kp) for c in after)
    assert r.phase == "POLICY_HOLD"             # a key in POLICY_HOLD is only noted: never damp an upright robot by itself
    assert any("noted" in m for _t, m in r.events)
    link = g.ReplayLink(full_trace(), keys=[(9.0, "x"), (9.5, "d")], can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, handover=False)
    r.run()
    assert r.phase == "DAMP"                    # only the explicit 'd' damps


def test_foreign_writer_in_policy_hold_releases(lay):
    r, link, code = run(full_trace(foreign=[8.0]), lay, handover=False)
    assert r.phase in ("RELEASED", "FINISHED") and code == 0
    assert not [t for t, _c in link.published if t > 8.0 + 1e-9]


def test_tiny_onnx_and_cli_replay(lay, tmp_path):
    pytest.importorskip("onnxruntime")
    onnx_path = tmp_path / "standup.onnx"
    make_tiny_onnx(onnx_path, lay.obs_dim(), lay.n_act)
    pol = g.OnnxPolicy(onnx_path, lay.obs_dim(), lay.n_act)
    assert pol(np.zeros(lay.obs_dim(), np.float32)).shape == (29,)
    with pytest.raises(g.LayoutError, match="input width"):
        g.OnnxPolicy(onnx_path, lay.obs_dim() + 1, lay.n_act)
    tm = g.time_policy(pol, lay.obs_dim(), n=50)
    assert tm["p99_ms"] < 6.0
    # CLI end to end: layout copy pointing at the tiny model, replay file, scheduled key
    import yaml
    d = yaml.safe_load(open(RUNNER_DIR / "layout_standup_g1.yaml"))
    d["policy"] = str(onnx_path)
    lp = tmp_path / "layout.yaml"
    lp.write_text(yaml.safe_dump(d))
    rp = tmp_path / "trace.npz"
    np.savez(rp, **full_trace(foreign=[8.5]))
    out = subprocess.run([sys.executable, str(RUNNER_DIR / "getup_runner.py"), "replay", "--layout", str(lp), "--replay", str(rp),
                          "--log", str(tmp_path / "cli.npz")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "HOLD_FOR_SONIC" in out.stdout and "RELEASED" in out.stdout and "BLEND" not in out.stdout
    out = subprocess.run([sys.executable, str(RUNNER_DIR / "getup_runner.py"), "replay", "--layout", str(lp), "--replay", str(rp),
                          "--keys", "1.0:x", "--log", str(tmp_path / "cli2.npz")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 2 and "-> DAMP" in out.stdout


def test_precheck(lay):
    from conftest import PRONE, ZeroPolicy
    tr = concat(lying(0, 1.0))
    link = g.ReplayLink(tr)
    r = g.Runner(lay, ZeroPolicy(), link, live=False, verbose=False)
    assert r.precheck(link.latest(), 500.0) == []
    assert any("rate" in b for b in r.precheck(link.latest(), 50.0))
    st = g.ReplayLink(concat(standing(0, 1.0)))
    assert any("not lying" in b for b in g.Runner(lay, ZeroPolicy(), st, live=False).precheck(st.latest()))
    pr = g.ReplayLink(concat(segment(0, 1.0, np.zeros(29), PRONE)))
    assert any("not face up" in b for b in g.Runner(lay, ZeroPolicy(), pr, live=False).precheck(pr.latest()))
    hot = concat(lying(0, 1.0, temp=80))
    hl = g.ReplayLink(hot)
    assert any("temperature" in b for b in g.Runner(lay, ZeroPolicy(), hl, live=False).precheck(hl.latest()))
    fr = g.ReplayLink(concat(lying(0, 1.0), foreign=[0.5]))
    fr.clock = 0.9
    assert any("rt/lowcmd" in b for b in g.Runner(lay, ZeroPolicy(), fr, live=False).precheck(fr.latest(), foreign_since=0))
    assert g.Runner(lay, ZeroPolicy(), fr, live=False).precheck(fr.latest(), foreign_since=None) == []


def test_gate_protocol_order_stop_then_touch(lay, tmp_path):
    """PROTOCOL.md: gate check 0.5 s -> stop publishing -> touch -> SONIC's first rt/lowcmd -> released; nothing sent after
    the touch (never two writers)."""
    from conftest import ZeroPolicy
    gate = tmp_path / "gate"
    link = g.ReplayLink(full_trace(foreign=[5.55]), can_command=True)   # SONIC writes 30 ms after the touch
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(gate))
    assert r.run() == 0
    assert gate.exists()
    hold_t = [t for t, m in r.events if m.startswith("-> HOLD_FOR_SONIC")][0]
    assert hold_t < r.gate_t <= hold_t + 0.03     # the check already held 0.5 s at done
    assert not [t for t, _c in link.published if t >= r.gate_t - 1e-9]     # silent from the gate tick on
    assert [m.split()[1] for _t, m in r.events if m.startswith("-> ")][:5] == ["RAMP", "POLICY", "HOLD_FOR_SONIC", "GATE_OPEN", "RELEASED"]


def test_gate_no_sonic_takes_back_over(lay, tmp_path):
    from conftest import ZeroPolicy
    gate = tmp_path / "gate"
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(gate))
    r.run()
    assert r.gate_failed and r.phase == "HOLD_FOR_SONIC"
    before = [t for t, _c in link.published if t < r.gate_t]
    gap = [t for t, _c in link.published if t > r.gate_t]
    assert gap and 0.08 - 1e-6 <= gap[0] - before[-1] <= 0.081           # silence <= 80 ms from our last command
    assert all(np.allclose(c.kp, lay.kp) for t, c in link.published if t > r.gate_t)
    assert any("NO rt/lowcmd from SONIC" in m for _t, m in r.events)


def test_gate_check_thresholds_block(lay, tmp_path):
    from conftest import ZeroPolicy
    tr = full_trace()
    tr["q"][tr["t"] >= 5.0, 3] += 0.2          # knees 0.2 rad off SONIC's default: leg_err > 0.15
    link = g.ReplayLink(tr, can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate"))
    r.run()
    assert r.gate_t is None and not (tmp_path / "gate").exists()


CFG = "[standing-start] config: SONIC_START_GATE_FILE=/tmp/g SONIC_STANDING_START_RAMP_S=0.5 SONIC_START_GATE_TIMEOUT_S=(unset)\n"
MODE = "[standing-start] mode: standing start, INIT ramp 0.500000 s, gated\n"
LOADED = "[start-gate] loaded; NO rt/lowcmd until /tmp/g is touched AFTER this line\n"


def gated_runner(lay, tmp_path, trace, name="gate", **kw):
    from conftest import ZeroPolicy
    link = g.ReplayLink(trace, can_command=True)
    log = tmp_path / f"{name}.log"
    log.write_text("loading models...\n")
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / name), sonic_log=str(log), **kw)
    return r, link, log, tmp_path / (name + ".status")


def test_gate_waits_for_sonic_loaded_line(lay, tmp_path):
    from conftest import ZeroPolicy
    log = tmp_path / "sonic.log"
    log.write_text("loading models...\n")
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate"), sonic_log=str(log))
    r.run()
    assert r.gate_t is None and any("no config / gated mode / loaded lines" in m for _t, m in r.events)
    log.write_text(CFG + MODE + LOADED)                     # OLD lines (before the runner started)
    (tmp_path / "gate2.status").write_text("loaded\npose-ok\n")
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate2"), sonic_log=str(log))
    r.run()
    assert r.gate_t is None                       # lines written before the runner started do not count
    (tmp_path / "gate3.status").write_text("loaded\npose-ok\n")
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate3"), sonic_log=str(log))
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)              # written after start
    r.run()
    assert r.gate_t is not None


@pytest.mark.parametrize("lines, why", [
    (CFG + LOADED, "missing mode line"),
    (CFG + "[standing-start] mode: stock\n" + LOADED, "stock mode"),
    (CFG + "[standing-start] mode: standing start, INIT ramp 0.500000 s\n" + LOADED, "not gated"),
    (MODE + LOADED, "missing config line"),
])
def test_gate_needs_config_and_gated_mode_lines(lay, tmp_path, lines, why):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    st.write_text("loaded\npose-ok\n")
    with open(log, "a") as f:
        f.write(lines)
    r.run()
    assert r.gate_t is None and not (tmp_path / "gate").exists(), why


@pytest.mark.parametrize("status, opens", [("loaded\npose-ok\n", True), ("pose-ok\npose-bad: joint 2 is 2.4 rad\n", False),
                                           ("pose-bad: x\npose-ok\n", True), ("loaded\n", False), (None, False)])
def test_gate_needs_last_status_line_pose_ok(lay, tmp_path, status, opens):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    if status is not None:
        st.write_text(status)
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)
    r.run()
    assert (r.gate_t is not None) == opens


def test_deploy_config_error_before_gate(lay, tmp_path):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    st.write_text("config-error: invalid SONIC_STANDING_START_RAMP_S='5' (need 0.5 .. 3)\n")
    with open(log, "a") as f:
        f.write(CFG + "[standing-start] ERROR: invalid SONIC_STANDING_START_RAMP_S='5' (need 0.5 .. 3) -> exiting (2), NO command was sent\n")
    r.run()
    assert r.gate_t is None and r.phase == "HOLD_FOR_SONIC" and r.sonic_exit == 2
    assert any("deploy exited (2)" in m for _t, m in r.events)


def test_fake_deploy_exits_3_right_after_gate_get_up_resumes_at_once(lay, tmp_path):
    """Patch v3: pose refused at the gate -> exit 3, NOTHING sent. The runner must take back over at once (not after the
    80 ms silence limit), with the get-up's own command, and never touch the gate again."""
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    st.write_text("loaded\npose-ok\n")
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)
    gate = tmp_path / "gate"
    orig = r.maybe_open_gate

    def fake_deploy(*a):                     # the deploy reacts to the touch within ms: refuses and exits 3
        opened = orig(*a)
        if opened:
            with open(st, "a") as f:
                f.write("refused: pose at the start: joint 3 is 1.2 rad from default (limit 1.0)\n")
            with open(log, "a") as f:
                f.write("[standing-start] ERROR: pose at the start: joint 3 is 1.2 rad from default (limit 1.0) -> exiting (3), "
                        "NO command was sent\n")
        return opened
    r.maybe_open_gate = fake_deploy
    r.run()
    assert gate.exists() and r.gate_failed and r.phase == "HOLD_FOR_SONIC" and r.sonic_exit == 3
    before = [t for t, _c in link.published if t < r.gate_t]
    after = [t for t, _c in link.published if t > r.gate_t]
    assert after and after[0] - before[-1] <= 0.041               # back within one or two ticks, not 80 ms
    assert all(np.allclose(c.kp, lay.kp) for t, c in link.published if t > r.gate_t)   # the get-up's gains, no damping
    assert [m for _t, m in r.events if m.startswith("-> GATE_OPEN")].__len__() == 1    # never touched again
    assert any("exited (3)" in m for _t, m in r.events)


def test_gate_never_in_dry_run_and_status_file(lay, tmp_path):
    import json as _json
    from conftest import ZeroPolicy
    st = tmp_path / "status.json"
    link = g.ReplayLink(full_trace(), can_command=False)
    r = g.Runner(lay, ZeroPolicy(), link, live=False, verbose=False, gate_file=str(tmp_path / "gate"), status_file=str(st))
    r.run()
    assert not (tmp_path / "gate").exists()
    d = _json.loads(st.read_text())
    assert d["phase"] == r.phase and d["publishing"] is False
    link = g.ReplayLink(full_trace(foreign=[5.55]), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "g3"), status_file=str(st))
    r.run()
    d = _json.loads(st.read_text())
    assert d["phase"] in ("RELEASED", "FINISHED") and d["publishing"] is False and d["gate_touched"] and d["done"]
    assert d["fault"] is None and d["gate_failed"] is False and "wall_time" in d
    assert set(d["finished_check"]) >= {"tilt", "gyro", "dq_legs", "dq_arms", "height", "leg_err", "good"}


def test_ramp_only_freezes_start_pose(lay):
    from conftest import ZeroPolicy
    link = g.ReplayLink(concat(lying(0, 5.0)), keys=[(4.0, "d")], can_command=True)
    pol = ZeroPolicy()
    r = g.Runner(lay, pol, link, live=True, verbose=False, ramp_only=True)
    code = r.run()
    assert code == 0 and pol.calls == 0     # the policy never ran
    held = [c for t, c in link.published if 2.05 < t < 4.0]
    assert held and all(np.allclose(c.q, link.d["q"][0], atol=1e-9) and np.allclose(c.kp, lay.kp) for c in held)
    assert all(np.all(c.kp == 0) for t, c in link.published if t > 4.01)   # 'd' -> damping


def test_summary(lay, tmp_path):
    from conftest import ZeroPolicy
    log = tmp_path / "s.npz"
    link = g.ReplayLink(full_trace(foreign=[8.5]), can_command=True)
    g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, log_path=log).run()
    txt = g.summarize_log(log)
    assert "HOLD_FOR_SONIC" in txt and "largest predicted torques" in txt and "exit 0" in txt


def test_fault_in_gate_window_is_held_back(lay, tmp_path):
    from conftest import ZeroPolicy
    # key 10 ms after the touch, SONIC writes 40 ms after: nothing is sent, SONIC takes over (exit 0)
    link = g.ReplayLink(full_trace(foreign=[5.58]), can_command=True, keys=[(5.55, "x")])
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "g"))
    assert r.run() == 0
    assert not [t for t, _c in link.published if t >= r.gate_t - 1e-9]
    assert any("during the gate window: held back" in m for _t, m in r.events)
    # same key, SONIC never writes: the key acts when the window closes (standing -> policy keeps balancing)
    link = g.ReplayLink(full_trace(), can_command=True, keys=[(5.55, "x")])
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "g2"))
    r.run()
    assert r.phase == "POLICY_HOLD" and r.fault == "key"


def test_gate_touch_failure_keeps_balancing(lay, tmp_path):
    from conftest import ZeroPolicy
    link = g.ReplayLink(full_trace(), can_command=True)
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "missing_dir" / "gate"))
    r.run()
    assert r.gate_failed and r.phase == "HOLD_FOR_SONIC"
    ts = [t for t, _c in link.published]
    assert max(np.diff(ts)) < 0.021                # never a silent tick


def _refusing(r, st, log, status=True, logline=True):
    orig = r.maybe_open_gate

    def fake_deploy(*a):
        opened = orig(*a)
        if opened:
            if status:
                with open(st, "a") as f:
                    f.write("refused: pose at the start: rt/lowstate is 60 ms old\n")
            if logline:
                with open(log, "a") as f:
                    f.write("[standing-start] ERROR: pose at the start -> exiting (3), NO command was sent\n")
        return opened
    r.maybe_open_gate = fake_deploy


def test_exit3_seen_only_in_log(lay, tmp_path):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    st.write_text("loaded\npose-ok\n")
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)
    _refusing(r, st, log, status=False)
    r.run()
    after = [t for t, _c in link.published if t > r.gate_t]
    assert r.gate_failed and r.sonic_exit == 3 and after and after[0] - r.gate_t <= 0.041


def test_exit3_with_held_back_key_never_damps(lay, tmp_path):
    from conftest import ZeroPolicy
    tr = full_trace()
    link = g.ReplayLink(tr, can_command=True, keys=[(5.55, "x")])          # key inside the gate window
    log = tmp_path / "gate.log"
    log.write_text("")
    st = tmp_path / "gate.status"
    r = g.Runner(lay, ZeroPolicy(), link, live=True, verbose=False, gate_file=str(tmp_path / "gate"), sonic_log=str(log))
    st.write_text("loaded\npose-ok\n")
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)
    _refusing(r, st, log)
    r.run()
    assert r.phase == "POLICY_HOLD" and r.fault == "key"
    assert not [t for t, c in link.published if t > 2.0 and np.all(c.kp == 0)]   # the take-back and the key never damp
    first = [c for t, c in link.published if t > r.gate_t][0]
    assert np.allclose(first.kp, lay.kp)


def test_partial_log_line_across_reads(lay, tmp_path):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    with open(log, "a") as f:
        f.write(CFG + "[standing-start] mode: standing start, INIT ra")
    r._read_sonic_log()
    assert r.sonic_mode is None
    with open(log, "a") as f:
        f.write("mp 0.500000 s, gated\n" + LOADED)
    r._read_sonic_log()
    assert r.sonic_mode_ok and r.sonic_loaded and r.deploy_failed() is None


def test_gate_not_touched_when_deploy_pid_gone(lay, tmp_path):
    r, link, log, st = gated_runner(lay, tmp_path, full_trace())
    st.write_text("loaded\npose-ok\n")
    with open(log, "a") as f:
        f.write(CFG + MODE + LOADED)
    r.deploy_pids = [2 ** 22 + 12345]                                        # no such process
    r.run()
    assert r.gate_t is None and any("is gone" in m for _t, m in r.events)
