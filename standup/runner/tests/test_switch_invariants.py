"""Invariants of the get-up -> SONIC switch (2026-12-11 switch review; findings in handover/SWITCH_REVIEW.md).

Tests that pass state a property that holds. `xfail(strict=True)` tests state a property that SHOULD hold and does not today: they
turn into a failure (XPASS) when the gap is fixed, so the marker has to be removed then. No robot, no Isaac, no deploy binary.
"""
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

import getup_runner as g
from conftest import RUNNER_DIR, concat, quat_pitch, standing

STANDUP = RUNNER_DIR.parent
SCRIPTED = STANDUP / "scripted"
HANDOVER = STANDUP / "handover"
PATCH = HANDOVER / "sonic_standing_start_v3.patch"
PROTOCOL = HANDOVER / "PROTOCOL.md"
PLAN = RUNNER_DIR / "ROBOT_TEST_PLAN.md"
SCR_LAYOUT = RUNNER_DIR / "layout_scripted_g1.yaml"
UPSTREAM = Path(os.environ.get("GR00T_WBC_DIR", "/var/lib/sim-cache/work/GR00T-WholeBodyControl")) / "gear_sonic_deploy"
HPP = UPSTREAM / "src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp"

if not (SCRIPTED / "player_core.py").exists():
    pytest.skip("scripted/player_core.py not present", allow_module_level=True)
import getup_scripted as gs  # noqa: E402
from test_scripted import FakeStarter, make_traj, srun  # noqa: E402


@pytest.fixture
def slay():
    return g.load_layout(SCR_LAYOUT)


# ----------------------------------------------------------------------------------------------- (a) one writer at a time
class _Run:
    def __init__(self, stdout):
        self.returncode, self.stdout = 0, stdout


def test_sonic_running_sees_the_deploy_binary_and_fails_closed(monkeypatch):
    import subprocess as sp
    deploy = "4242 /home/u/GR00T-WholeBodyControl/gear_sonic_deploy/target/release/g1_deploy_onnx_ref --input-type zmq_manager real"
    monkeypatch.setattr(sp, "run", lambda *a, **k: _Run(deploy + "\n"))
    assert g.sonic_running() is True
    monkeypatch.setattr(sp, "run", lambda *a, **k: _Run("17 pgrep -af g1_deploy|gear_sonic\n"))
    assert g.sonic_running() is False
    monkeypatch.setattr(sp, "run", lambda *a, **k: type("R", (), {"returncode": 2, "stdout": ""})())
    assert g.sonic_running() is None             # pgrep failed: main() treats "not False" as "a deploy may run": refuse


def test_sonic_running_does_not_see_itself_or_its_ancestors(monkeypatch):
    """S7 (fixed): the scripted runner's own command line (and its parent shell's) has gear_sonic / g1_deploy in a --sonic-log path; it
    must not count as a running deploy. By pid, not by name: a real deploy with the same words still counts."""
    import subprocess as sp
    me = os.getpid()
    parent = os.getppid()
    own = f"{me} python3 getup_scripted.py --traj t.npz run --sonic-log /home/u/gear_sonic_deploy/sonic.log"
    shell = f"{parent} bash -c python3 getup_scripted.py run --sonic-log /home/u/gear_sonic_deploy/sonic.log"
    monkeypatch.setattr(sp, "run", lambda *a, **k: _Run(own + "\n" + shell + "\n"))
    assert g.sonic_running() is False
    other = "4242 /home/u/gear_sonic_deploy/target/release/g1_deploy_onnx_ref --input-type zmq_manager real"
    monkeypatch.setattr(sp, "run", lambda *a, **k: _Run(own + "\n" + other + "\n"))
    assert g.sonic_running() is True


def test_late_sonic_after_takeback_means_at_most_a_short_overlap_then_release(slay, tmp_path):
    """SONIC's first command arrives 120 ms after the touch: the runner took back at 80 ms from its last command, then sees the
    foreign writer and stops. Writers overlap only for the ticks in between, and nothing is sent after the release."""
    r0, _, _ = srun(concat(standing(0, 8.0)), slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate0"), starter=FakeStarter())
    st = FakeStarter()
    tr = concat(standing(0, 8.0), foreign=[r0.gate_t + 0.12])
    r, link, code = srun(tr, slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=st)
    assert r.gate_failed and st.cancelled
    takeback = [t for t, _c in link.published if t > r.gate_t]
    # the overlap = the take-back tick to the tick that sees SONIC: 4 commands here (5.12 .. 5.18 with SONIC at 5.14+), then none
    assert 1 <= len(takeback) <= 5 and max(takeback) <= r0.gate_t + 0.12 + 0.021, takeback
    rel = [t for t, m in r.events if "RELEASED" in m][0]
    assert not [t for t, _c in link.published if t > rel + 1e-9]


def test_after_release_the_runner_is_silent_whatever_happens(slay, tmp_path):
    """RELEASED is terminal for COMMANDS: if the robot falls after SONIC's first command the runner sends nothing (not even damping).
    Since S2 it is no longer blind: the fall is an alarm (exit 5), see test_post_release.py."""
    fell = quat_pitch(80.0)
    a = standing(0, 6.0)
    b = standing(6.0, 6.0)
    b["quat"][:] = fell
    r0, _, _ = srun(concat(standing(0, 12.0)), slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate0"), starter=FakeStarter())
    tr = concat(a, b, foreign=[r0.gate_t + 0.03])
    r, link, code = srun(tr, slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=FakeStarter())
    rel = [t for t, m in r.events if "RELEASED" in m][0]
    assert rel < 6.0 and not [t for t, _c in link.published if t > rel + 1e-9]
    assert r.fault == "post_release_fall" and code == 5 and r.sent_after_release == 0


# ----------------------------------------------------------------------------------------------- (b) the gate is the same everywhere
def _hc():
    import importlib.util
    import sys
    sys.path.insert(0, str(HANDOVER))
    try:
        spec = importlib.util.spec_from_file_location("handover_common", HANDOVER / "handover_common.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"handover_common not importable here ({e!r}); set ARC_BME_DIR")


def test_gate_values_runner_layout_harness_docs_agree(slay):
    """ONE source (gate_spec.GATE): runner defaults, both layouts, the harness thresholds and the generated docs tables agree."""
    import gate_spec as gsp
    G = gsp.GATE
    d = g.DoneCfg()
    hc = _hc()
    th = hc.THRESH
    lay2 = g.load_layout(RUNNER_DIR / "layout_standup_g1.yaml")
    want = (G.tilt_deg, G.gyro_rad_s, G.dq_legs_rad_s, G.dq_arms_rad_s, G.height_m, G.leg_err_rad, G.waist_err_rad, G.arm_err_rad, G.hold_s)
    assert want == (3.0, 0.25, 0.3, 0.6, 0.70, 0.15, 0.15, 0.30, 0.5)
    for cfg in (d, slay.done, lay2.done):
        assert (cfg.tilt_deg, cfg.gyro_rad_s, cfg.dq_legs_rad_s, cfg.dq_arms_rad_s, cfg.height_m, cfg.leg_err_rad, cfg.waist_err_rad,
                cfg.arm_err_rad, cfg.hold_s) == want
        assert cfg.dq_lowpass == G.dq_lowpass == 0.2
    assert (th["tilt_deg_max"], th["gyro_max"], th["dq_max"], th["dq_max_arms"], th["height_min"], th["leg_err_max"], th["waist_err_max"],
            th["arm_err_max"], th["hold_s"]) == want
    for rel in gsp.DOCS:                      # the docs tables ARE the generated text
        assert gsp.docs_block(STANDUP / rel) == gsp.markdown_table(), rel + ": run gate_spec.py --update-docs"
    # the tolerance rule stated in gate_spec: dq limit x the shortest ramp
    assert G.leg_err_rad == pytest.approx(G.dq_legs_rad_s * gsp.RAMP_S_MIN) == pytest.approx(G.waist_err_rad)
    assert G.arm_err_rad == pytest.approx(G.dq_arms_rad_s * gsp.RAMP_S_MIN)
    assert G.leg_err_rad < 1.0 and G.waist_err_rad < 1.0 and G.arm_err_rad < 1.0      # inside the deploy's own 1 rad refusal


def test_tilt_height_and_check_agree_numerically_runner_vs_harness(slay):
    hc = _hc()
    rng = np.random.default_rng(3)
    for _ in range(200):
        quat = quat_pitch(rng.uniform(-8, 8))
        a = rng.normal(size=3) * 0.02
        q = g.SONIC_DEFAULT.copy()
        q[:12] += rng.uniform(-0.05, 0.05, 12)
        assert abs(g.tilt_deg(quat) - hc.tilt_deg(quat)) < 1e-9
        # b4 resolved: the harness uses the runner's FK (one implementation; test_fk_truth_mujoco.py: within 7 mm of the true height)
        assert g.estimate_height(q, quat)[0] == hc.fk_pelvis_height(q, quat)


def test_pose_check_constants_of_the_patch_match_the_docs():
    p = PATCH.read_text()
    assert "SS_FRESH{50}" in p and "worst_err > 1.0" in p and "tries = ss_gate_.empty() ? 50 : 10" in p
    txt = PROTOCOL.read_text()
    assert "1 rad" in txt and "50 ms" in txt and "20 ms" in txt


@pytest.mark.parametrize("joint, off, opens", [(15, 0.9, False), (15, 0.35, False), (22, -0.35, False), (15, 0.25, True),
                                              (12, 0.3, False), (14, 0.2, False), (14, 0.10, True), (19, 0.31, False)])
def test_gate_checks_arm_and_waist_angles(slay, tmp_path, joint, off, opens):
    """SWITCH_REVIEW S1 (fixed): arm tolerance 0.30 rad, waist 0.15 rad (gate_spec). 0.9 rad is what the patch would still accept."""
    tr = concat(standing(0, 7.0))
    tr["q"][:, joint] += off
    r, link, code = srun(tr, slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=FakeStarter())
    assert (r.gate_t is not None) == opens, (joint, off, r.done_det.last)
    if not opens:
        assert not (tmp_path / "gate").exists()


def test_gate_blocking_message_names_the_arm(slay):
    import gate_spec as gsp
    v = {"tilt": 1.0, "gyro": 0.0, "dq_legs": 0.0, "dq_arms": 0.0, "height": 0.75, "leg_err": 0.0, "waist_err": 0.0, "arm_err": 0.5}
    assert gsp.blocking(slay.done.spec(), v) == ["arm_err 0.500"]


def test_silence_limit_matches_protocol_text():
    """b3 resolved: 0.08 s from the runner's LAST command (= 60 ms after the touch). Not 0.1 s: measured from the touch that is 0.12 s of
    silence, longer than the 0.1 s the simulator holds a last command (gate_spec.py)."""
    assert g.HandoverCfg().sonic_wait_s == pytest.approx(0.08)
    txt = PROTOCOL.read_text()
    assert "80 ms after the runner's LAST command" in txt and "gate + 0.1 s" not in txt


# ----------------------------------------------------------------------------------------------- (c) timing budget
def test_latency_budget_from_the_code():
    """Gate touch -> deploy's first rt/lowcmd, worst case from the code, against the runner's silence limit."""
    p = PATCH.read_text()
    assert "std::this_thread::sleep_for(std::chrono::milliseconds(2))" in p            # gate poll period
    gate_poll = 0.002
    recheck = 10 * 0.002                                                               # gated retry of a stale sample: 10 x 2 ms
    writer = 0.002                                                                     # LowCommandWriter 500 Hz
    # upstream: control 20 ms, DDS latency unmeasured (assume <= 5 ms)
    worst_to_first_cmd = gate_poll + recheck + writer + 0.005
    cfg = g.HandoverCfg()
    runner_tick = 0.02
    budget_from_touch = cfg.sonic_wait_s - runner_tick          # the limit runs from our LAST command, one tick before the touch
    assert worst_to_first_cmd < budget_from_touch               # 29 ms < 60 ms
    assert budget_from_touch == pytest.approx(0.06)


def test_silence_window_is_four_ticks(slay, tmp_path):
    """The take-back happens when 80 ms have passed since the last command: with a 20 ms tick that is the 4th tick after the touch."""
    st = FakeStarter()
    r, link, _ = srun(concat(standing(0, 7.0)), slay, make_traj(), handover=True, gate_file=str(tmp_path / "gate"), starter=st)
    before = [t for t, _c in link.published if t < r.gate_t]
    after = [t for t, _c in link.published if t > r.gate_t]
    assert after[0] - before[-1] == pytest.approx(0.08, abs=1e-6)


# ----------------------------------------------------------------------------------------------- (e) trajectory pin
def test_trajectory_hashes_match_the_layout_pin_and_docs():
    import hashlib
    sha = lambda f: hashlib.sha256((SCRIPTED / "traj" / f).read_bytes()).hexdigest()  # noqa: E731
    pin = yaml.safe_load(open(SCR_LAYOUT))["scripted"]["traj_sha256"]
    assert sha("getup_v9.npz") == pin == "8000e3d24e260611eafb67f30fb10106fb75e51ea11ef750e2e7e88a7a45982c"
    assert sha("getup_v8.npz") == "d37309ee7e652f95364973d8f3416780bdf9d14b4ba718eea9d2eb2b688a3296"
    txt = (SCRIPTED / "README.md").read_text() + (RUNNER_DIR / "layout_scripted_g1.yaml").read_text()
    assert pin in txt
    assert not (SCRIPTED / "traj" / "getup.npz").exists()      # S8: no alias; the one name is getup_v9.npz


def test_no_default_or_command_points_at_the_missing_alias_S8():
    """S8: docs, layout and plugin used `traj/getup.npz`, which does not exist. Any remaining mention must say so (history lines in
    STATUS/CAMPAIGN/SWITCH_REVIEW are allowed); no code default and no run command may use it, and robot-day commands name getup_v9."""
    import re
    plugin = (SCRIPTED / "handover_plugin.py").read_text()
    assert "traj/getup.npz" not in plugin and "getup_v9.npz" in plugin
    assert "getup_v8.npz" not in (RUNNER_DIR / "getup_scripted.py").read_text()
    for f in (SCRIPTED / "SCRIPTED_README_FOR_ROBOT_DAY.md",):
        for line in f.read_text().splitlines():
            if "python3" in line and "--traj" in line:
                assert "getup_v9.npz" in line and "getup_runner_scripted" not in line, line
    for f in (STANDUP / "README.md", RUNNER_DIR / "ROBOT_TEST_PLAN.md", RUNNER_DIR / "layout_scripted_g1.yaml", SCRIPTED / "README.md"):
        for line in f.read_text().splitlines():
            if re.search(r"(?<!_v\d)getup\.npz", line) and not re.search(r"no `?(traj/)?getup\.npz|alias", line):
                pytest.fail(f"{f.name}: {line}")


def test_runner_refuses_other_trajectory_hash(tmp_path):
    tr, probs, sha = gs.load_checked(SCRIPTED / "traj" / "getup_v8.npz")
    assert not probs and sha != yaml.safe_load(open(SCR_LAYOUT))["scripted"]["traj_sha256"]


# ----------------------------------------------------------------------------------------------- (f) tables
def _hpp_tables():
    txt = HPP.read_text()
    arm = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
    w = 10 * 2.0 * 3.1415926535

    def arr(name):
        body = re.search(name + r" = \{(.*?)\};", txt, re.S).group(1)
        return [ln.split("//")[0].strip().rstrip(",") for ln in body.split("\n") if ln.split("//")[0].strip()]

    def ev(tok, kind):
        m = re.match(r"([\d.]+) \* (\w+)", tok)
        mult = float(m.group(1)) if m else 1.0
        a = arm[(m.group(2) if m else tok).split("_", 1)[1]]
        return mult * (a * w * w if kind == "kp" else 4.0 * a * w)

    return (np.array([float(t) for t in arr("default_angles")]), np.array([ev(t, "kp") for t in arr("kps")]),
            np.array([ev(t, "kd") for t in arr("kds")]))


@pytest.mark.skipif(not HPP.exists(), reason="upstream policy_parameters.hpp not present (git sparse-checkout add gear_sonic_deploy)")
def test_default_pose_kp_kd_order_equal_upstream_everywhere(slay):
    import sys
    sys.path.insert(0, str(STANDUP / "policy"))
    from standup import robot_params as P
    q0, kp, kd = _hpp_tables()
    hc = _hc()
    y = yaml.safe_load(open(SCR_LAYOUT))
    y2 = yaml.safe_load(open(RUNNER_DIR / "layout_standup_g1.yaml"))
    for name, v in (("runner", g.SONIC_DEFAULT), ("robot_params", P.DEFAULT_ANGLES), ("handover_common", hc.SONIC_DEFAULT),
                    ("layout scripted", y["default_pose"]), ("layout standup", y2["default_pose"]), ("layout object", slay.default)):
        assert np.allclose(v, q0, atol=1e-9), name
    for name, a, b in (("runner kp", g.SONIC_KP, kp), ("runner kd", g.SONIC_KD, kd), ("robot_params kp", P.KP, kp), ("robot_params kd", P.KD, kd),
                       ("handover_common kp", hc.SONIC_KP, kp), ("handover_common kd", hc.SONIC_KD, kd)):
        assert np.allclose(a, b, rtol=1e-6), name
    for name, a, b in (("layout kp", y["kp"], kp), ("layout kd", y["kd"], kd)):      # yaml values are rounded to 2-3 decimals
        assert np.allclose(a, b, rtol=2e-4, atol=2e-3), name
    assert list(g.MOTOR_JOINTS) == list(P.JOINTS) == y["joint_order"] == y2["joint_order"]
    assert np.allclose(g.EFFORT, P.EFFORT) and np.allclose(g.VELOCITY, P.VELOCITY)


def test_joint_ranges_runner_vs_player_core():
    import sys
    sys.path.insert(0, str(SCRIPTED))
    import player_core as pc
    diff = [i for i in range(29) if np.abs(g.JOINT_RANGE[i] - pc.JOINT_RANGE[i]).max() > 1e-6]
    # known: the player keeps waist roll / pitch to the kinematics URDF's +-0.2618 (narrower than the deploy xml's +-0.52): the safe direction
    assert [g.MOTOR_JOINTS[i] for i in diff] == ["waist_roll_joint", "waist_pitch_joint"]
    assert all(pc.JOINT_RANGE[i, 0] >= g.JOINT_RANGE[i, 0] and pc.JOINT_RANGE[i, 1] <= g.JOINT_RANGE[i, 1] for i in diff)


@pytest.mark.skipif(not (UPSTREAM / "g1/g1_29dof.xml").exists(), reason="upstream g1_29dof.xml not present")
def test_runner_ranges_and_effort_equal_upstream_model_xml():
    import xml.etree.ElementTree as ET
    root = ET.parse(UPSTREAM / "g1/g1_29dof.xml").getroot()
    rng = {j.get("name"): [float(x) for x in j.get("range").split()] for j in root.iter("joint") if j.get("range")}
    assert np.allclose(np.array([rng[n] for n in g.MOTOR_JOINTS]), g.JOINT_RANGE, atol=1e-4)
