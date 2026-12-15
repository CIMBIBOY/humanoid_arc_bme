"""scripted/fall_guard.py: the fall-protection supervisor. Pure numpy; no MuJoCo, no robot.

 - armed + quiet: never outputs, also on real standing data of the 2026-12-11/12 get-up runs (after the SONIC hand-over / stand);
 - fires on a synthetic fall (lean about the feet, in all four directions), within a bounded latency, with a sane command
   (joint ranges, 10 rad/s clamp, gains within the SONIC-scale bounds), direction estimate and landed classification;
 - disarmed (a get-up plan runs): never fires, whatever the data; arm() re-enables it;
 - the module itself imports no MuJoCo.
"""
import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
if not (SCRIPTED / "fall_guard.py").exists():
    pytest.skip("scripted/fall_guard.py not present", allow_module_level=True)
sys.path.insert(0, str(SCRIPTED))
import fall_guard as fg  # noqa: E402
from player_core import JOINT_RANGE, MAX_RATE  # noqa: E402

LOGS = Path(__file__).resolve().parents[2] / "robot_logs" / "2026-12-11"
STAND_Q = np.array([-0.3, 0, 0, 0.62, -0.36, 0] * 2 + [0, 0, -0.03] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])


def quat_lean(deg, direction_deg):
    """pelvis quaternion (w,x,y,z) for a lean of `deg` toward heading-frame direction `direction_deg` (0 fwd, 90 left)."""
    a = math.radians(direction_deg)
    # forward lean (z axis toward +x) = rotation about +y by +deg; left lean (z toward +y) = rotation about -x by deg
    axis = np.array([-math.sin(a), math.cos(a), 0.0])
    h = math.radians(deg) / 2
    return np.array([math.cos(h), *(math.sin(h) * axis)])


def synthetic_fall(direction_deg, lean_rate_deg_s=45.0, t_still=1.5, t_fall=1.2):
    """(t, q, dq, quat, gyro) rows at 50 Hz: quiet stand for t_still, then a rigid lean at a rising rate (a tipping body)."""
    rows = []
    n0, n1 = int(t_still / 0.02), int(t_fall / 0.02)
    th, w = 0.0, 0.0
    a = math.radians(direction_deg)
    for i in range(n0 + n1):
        if i >= n0:
            w = min(w + 0.02 * 60.0, lean_rate_deg_s * 3)   # deg/s, accelerating like a pendulum falling
            th += w * 0.02
        quat = quat_lean(th, direction_deg)
        gyro = math.radians(w) * np.array([-math.sin(a), math.cos(a), 0.0]) if i >= n0 else np.zeros(3)
        # body-frame rate of a rotation about the horizontal axis: rotate the world-frame vector by R^T (heading only matters little here)
        rows.append((i * 0.02, STAND_Q.copy(), np.zeros(29), quat, gyro))
    return rows


def run(guard, rows, until_fire=True):
    out = []
    for t, q, dq, quat, gyro in rows:
        o = guard.step(t, q, dq, quat, gyro)
        out.append((t, o))
        if o is not None and until_fire:
            break
    return out


def test_module_is_pure_numpy():
    tree = ast.parse((SCRIPTED / "fall_guard.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert not mods & {"mujoco", "torch", "gsim", "scipy"}, mods


@pytest.mark.parametrize("name,t0", [("getup_run_20261212_002637", 25.5), ("getup_run_20261212_001958", 23.3)])
def test_no_fire_on_real_standing_data(name, t0):
    p = LOGS / (name + ".npz")
    if not p.exists():
        pytest.skip("robot log not present")
    z = np.load(p, allow_pickle=True)
    t = z["t"] - z["t"][0]
    t1 = 47.3 if "001958" in name else 1e9      # 001958: the run ends in a damped lean-over at 48.2 s (a real fall, tested below)
    g = fg.FallGuard()
    n = 0
    for k in np.nonzero((t >= t0) & (t < t1))[0]:
        assert g.step(t[k], z["q"][k], z["dq"][k], z["quat"][k], z["gyro"][k]) is None, f"fired at {t[k]:.2f} s ({g.reason})"
        n += 1
    assert n > 400 and g.state == "armed" and g.e0 is not None


def test_fires_on_the_real_damped_lean_over():
    p = LOGS / "getup_run_20261212_001958.npz"
    if not p.exists():
        pytest.skip("robot log not present")
    z = np.load(p, allow_pickle=True)
    t = z["t"] - z["t"][0]
    g = fg.FallGuard()
    fired = None
    for k in np.nonzero(t >= 40.0)[0]:
        if g.step(t[k], z["q"][k], z["dq"][k], z["quat"][k], z["gyro"][k]) is not None:
            fired = t[k]
            break
    assert fired is not None and 47.3 < fired < 48.5      # the operator-damped robot leans over from 47.5 s


@pytest.mark.parametrize("direction", [0, 90, 180, 270, 45, 225])
def test_fires_on_synthetic_fall(direction):
    rows = synthetic_fall(direction)
    g = fg.FallGuard()
    out = run(g, rows)
    t_fire = out[-1][0]
    assert out[-1][1] is not None and g.state == "falling"
    assert 1.5 < t_fire < 2.5                                  # within 1 s of the fall start, never during the quiet stand
    d = (g.direction - direction + 180) % 360 - 180
    assert abs(d) < 35, f"direction {g.direction:.0f} vs {direction}"


def test_command_is_sane():
    rows = synthetic_fall(180)
    g = fg.FallGuard()
    prev = STAND_Q.copy()
    lo, hi = JOINT_RANGE[:, 0], JOINT_RANGE[:, 1]
    kp0, kd0 = fg.base_gains()
    started = False
    for t, q, dq, quat, gyro in rows:
        o = g.step(t, q, dq, quat, gyro, q_cmd=prev)
        if o is None:
            continue
        started = True
        assert np.all(np.isfinite(o["q"])) and np.all(o["q"] >= lo) and np.all(o["q"] <= hi)
        assert np.max(np.abs(o["q"] - prev)) <= MAX_RATE + 1e-9      # the 10 rad/s clamp
        assert np.all(o["kp"] >= 0) and np.all(o["kp"] <= kp0 * 1.25) and np.all(o["kd"] >= 0) and np.all(o["kd"] <= kd0 * 1.5)
        prev = o["q"]
    assert started


def test_disarmed_never_fires_and_rearm():
    rows = synthetic_fall(0)
    g = fg.FallGuard()
    g.disarm()
    assert g.state == "disarmed"
    assert all(o is None for _, o in run(g, rows, until_fire=False))
    g.arm()
    assert g.state == "armed"
    out = run(g, rows)
    assert out[-1][1] is not None


def test_small_lean_and_noise_do_not_fire():
    """a push the balancer handles: 3 deg lean and back, with IMU noise and joint noise."""
    rng = np.random.default_rng(3)
    g = fg.FallGuard()
    for i in range(500):
        t = i * 0.02
        th = 3.0 * math.sin(math.pi * min(1.0, max(0.0, (t - 3.0) / 1.5))) if t > 3.0 else 0.0
        quat = quat_lean(th + 0.1 * rng.standard_normal(), rng.uniform(0, 360) if th == 0 else 30.0)
        quat /= np.linalg.norm(quat)
        gyro = 0.02 * rng.standard_normal(3) + (np.radians(6.0) * np.array([0, 1, 0]) * (math.cos(math.pi * (t - 3.0) / 1.5) if 3.0 < t < 4.5 else 0.0))
        assert g.step(t, STAND_Q + 0.003 * rng.standard_normal(29), np.zeros(29), quat, gyro) is None


def test_classify_pose():
    # pelvis axes -> world: R[2, :] are the world-up components of the pelvis x, y, z axes
    def R_of(ax, ay, az):
        R = np.eye(3)
        R[2, :] = [ax, ay, az]
        return R
    assert fg.classify_pose(R_of(0, 0, 1)) == "upright"
    assert fg.classify_pose(R_of(1, 0, 0)) == "supine"
    assert fg.classify_pose(R_of(-1, 0, 0)) == "prone"
    assert fg.classify_pose(R_of(0, -1, 0)) == "side_L"
    assert fg.classify_pose(R_of(0, 1, 0)) == "side_R"


def _step_rows(lift, lean_deg, lean_dir=90.0, t_cal=1.0, t_step=1.0):
    """quiet stand (calibration), then the left leg is lifted by the joints (a step) while the body leans over the right foot."""
    rows = []
    q_lift = STAND_Q.copy()
    q_lift[0], q_lift[3], q_lift[4] = -0.3 - lift, 0.62 + 2.0 * lift, -0.36 - lift
    n0, n1 = int(t_cal / 0.02), int(t_step / 0.02)
    for i in range(n0 + n1):
        if i < n0:
            q, quat = STAND_Q.copy(), quat_lean(0.0, 0.0)
        else:
            a = min(1.0, (i - n0) / 15.0)                      # 0.3 s lift
            q = STAND_Q + a * (q_lift - STAND_Q)
            quat = quat_lean(lean_deg * a, lean_dir)
        rows.append((i * 0.02, q, np.zeros(29), quat, np.zeros(3)))
    return rows


def test_stepping_is_not_a_fall():
    """one-leg stance with the COM over the stance foot (lean 12 deg, capture point far outside the two-foot polygon): a step, no fire."""
    g = fg.FallGuard()
    out = run(g, _step_rows(0.35, 12.0), until_fire=False)
    assert g.stepping and all(o is None for _, o in out)


def test_tipping_while_stepping_still_fires_on_a_large_tilt():
    g = fg.FallGuard()
    out = run(g, _step_rows(0.35, 45.0))
    assert out[-1][1] is not None and g.reason in ("tilt(step)", "capture-point")


def test_alert_only_moves_the_shoulder_rolls():
    g = fg.FallGuard(cfg={"alert_roll": 0.7})
    prev = STAND_Q.copy()
    got = None
    for t, q, dq, quat, gyro in synthetic_fall(0, t_still=1.0, t_fall=0.5):
        o = g.step(t, q, dq, quat, gyro, q_cmd=prev)
        if o is not None and o.get("alert"):
            got = o
            break
    assert got is not None and g.state == "armed" and got["mask"].sum() == 2
    assert abs(got["q"][16]) > 0.2 and np.allclose(got["q"][~got["mask"]], prev[~got["mask"]])


def _after_fall(final_deg, direction=0.0, t_hold=8.0):
    """a synthetic fall that stops at `final_deg` and stays there at rest; yields (t, q, dq, quat, gyro)."""
    rows = []
    n0 = int(1.0 / 0.02)
    for i in range(n0):
        rows.append((i * 0.02, STAND_Q.copy(), np.zeros(29), quat_lean(0.0, direction), np.zeros(3)))
    th = 0.0
    for i in range(int(t_hold / 0.02)):
        t = (n0 + i) * 0.02
        w = 90.0 if th < final_deg else 0.0
        th = min(final_deg, th + w * 0.02)
        gyro = math.radians(w) * np.array([-math.sin(math.radians(direction)), math.cos(math.radians(direction)), 0.0])
        rows.append((t, STAND_Q.copy(), np.zeros(29), quat_lean(th, direction), gyro))
    return rows


def test_propped_is_settled_and_decided():
    """a fall that stops propped at 50 deg (not lying, not upright): no undefined state - settles softly, then 'done' with a get-up decision."""
    g = fg.FallGuard()
    states = []
    for t, q, dq, quat, gyro in _after_fall(50.0, direction=180.0):          # leaning back
        g.step(t, q, dq, quat, gyro)
        states.append(g.state)
    assert "settling" in states and states[-1] == "done"
    assert g.propped and g.pose == "supine" and g.next_getup == "back"
    g = fg.FallGuard()
    for t, q, dq, quat, gyro in _after_fall(50.0, direction=0.0):            # leaning forward
        g.step(t, q, dq, quat, gyro)
    assert g.state == "done" and g.pose == "prone" and g.next_getup == "face_down"


def test_upright_again_after_fire_hands_back():
    """the reflex did not end in a fall (robot upright again): the guard re-arms (output None) and says so."""
    g = fg.FallGuard()
    rows = _after_fall(20.0, direction=180.0, t_hold=1.0)
    for t, q, dq, quat, gyro in rows:
        g.step(t, q, dq, quat, gyro)
    assert g.state in ("falling", "settling")
    t = rows[-1][0]
    for i in range(400):
        t += 0.02
        o = g.step(t, STAND_Q.copy(), np.zeros(29), quat_lean(4.0, 180.0), np.zeros(3))
    assert g.state == "armed" and g.recovered and o is None


def test_shipped_spec_loads_and_fires():
    """the spec the behaviour supervisor loads (config/behaviour.yaml fall_guard.spec) gives a working guard: fires on a synthetic
    fall in the forward and left directions."""
    import json
    f = SCRIPTED / "fall_guard_spec_v3.json"
    spec = json.loads(f.read_text())
    for d in (0.0, 90.0):
        g = fg.FallGuard(cfg=spec.get("cfg"), poses=spec.get("poses"))
        out = run(g, synthetic_fall(d))
        assert out[-1][1] is not None and g.state == "falling"


def test_hand_q_is_off_by_default_and_opt_in_curl_is_rate_limited_and_in_range():
    """round 3: the Dex3 finger fist is an opt-in output key. Default: no 'hand_q' key (outputs identical to before). hand_curl > 0: 14 targets
    (left 7, right 7), moving towards curl x hand_fist by at most hand_rate per tick, mirrored sign for the right hand, inside the Dex3 joint ranges."""
    rows = synthetic_fall(180)
    g0 = fg.FallGuard()
    o0 = run(g0, rows)[-1][1]
    assert o0 is not None and "hand_q" not in o0
    g = fg.FallGuard(cfg={"hand_curl": 1.0})
    outs = []
    for t, q, dq, quat, gyro in rows:
        o = g.step(t, q, dq, quat, gyro)
        if o is not None:
            outs.append(o)
    assert len(outs) > 40
    hq = [o["hand_q"] for o in outs]
    assert all(h.shape == (14,) for h in hq)
    assert np.max(np.abs(hq[0])) <= g.cfg["hand_rate"] + 1e-12              # starts from the open hand
    for a, b in zip(hq[:-1], hq[1:]):
        assert np.max(np.abs(b - a)) <= g.cfg["hand_rate"] + 1e-12
    fist = np.asarray(fg.DEFAULT_HAND_FIST)
    assert np.allclose(hq[-1], fist, atol=1e-9)                              # reached after 40 ticks
    assert np.allclose(fist[7:], np.array([0.0, 0.7, -2.0, 1.5, 1.7, 1.5, 1.7]))   # right hand = sign-flipped left hand (model joint axes)
    # the arm / leg command is unchanged by the finger option
    assert np.allclose(outs[0]["q"], o0["q"]) and np.allclose(outs[0]["kp"], o0["kp"])
    # half curl scales the target
    gh = fg.FallGuard(cfg={"hand_curl": 0.5})
    oh = [o for o in (gh.step(*r) for r in rows) if o is not None]
    assert np.allclose(oh[-1]["hand_q"], 0.5 * fist, atol=1e-9)


def test_dex3_fist_is_within_the_joint_ranges():
    """the fist is inside the Dex3 model ranges (left: thumb_0 +-1.05, thumb_1 -0.72..1.05, thumb_2 0..2.09, middle/index_0 -1.83..0.19, _1 -2.09..0; right mirrored)."""
    f = np.asarray(fg.DEFAULT_HAND_FIST)
    lo_l = np.array([-1.0472, -0.724312, 0.0, -1.8326, -2.0944, -1.8326, -2.0944]); hi_l = np.array([1.0472, 1.0472, 2.0944, 0.191986, 0.0, 0.191986, 0.0])
    assert np.all(f[:7] >= lo_l) and np.all(f[:7] <= hi_l)
    lo_r = np.array([-1.0472, -1.0472, -2.0944, -0.191986, 0.0, -0.191986, 0.0]); hi_r = np.array([1.0472, 0.724312, 0.0, 1.8326, 2.0944, 1.8326, 2.0944])
    assert np.all(f[7:] >= lo_r) and np.all(f[7:] <= hi_r)


def _weight_shift_rows(lean_deg, measured_lag_s, t_cal=1.0, t_step=1.2, lift=0.35, gyro=(0.0, 0.0, 0.0)):
    """(t, q, dq, quat, gyro, q_cmd) at 50 Hz: quiet stand, then the standing controller COMMANDS the left leg up over 0.3 s while the body
    shifts its weight over the right foot (lean ramp, rigid); the joints follow the command `measured_lag_s` later."""
    q_lift = STAND_Q.copy()
    q_lift[0], q_lift[3], q_lift[4] = -0.3 - lift, 0.62 + 2.0 * lift, -0.36 - lift
    rows = []
    for i in range(int((t_cal + t_step) / 0.02)):
        t_s = max(0.0, i * 0.02 - t_cal)
        a_cmd, a_meas = min(1.0, t_s / 0.3), min(1.0, max(0.0, t_s - measured_lag_s) / 0.3)
        rows.append((i * 0.02, STAND_Q + a_meas * (q_lift - STAND_Q), np.zeros(29), quat_lean(lean_deg * a_cmd, 90.0),
                     np.asarray(gyro, float) if t_s >= 0.15 else np.zeros(3), STAND_Q + a_cmd * (q_lift - STAND_Q)))
    return rows


def _run_cmd(guard, rows, with_cmd):
    for t, q, dq, quat, gyro, q_cmd in rows:
        if guard.step(t, q, dq, quat, gyro, None, q_cmd if with_cmd else None) is not None:
            return t
    return None


def test_a_commanded_step_is_a_step_before_the_joints_have_moved():
    """Walk start in the Isaac chain (r9): the weight shift moves the capture point over the sole hull 0.1-0.2 s before the swing foot has
    lifted by the joints, and the guard fired at a tilt of 2 deg on a standing robot. The standing controller's own joint targets say 'step'."""
    rows = _weight_shift_rows(8.0, 0.3)
    g = fg.FallGuard()
    assert _run_cmd(g, rows, with_cmd=False) is not None and g.reason == "capture-point"      # without q_cmd: the old false fire
    g = fg.FallGuard()
    assert _run_cmd(g, rows, with_cmd=True) is None and g.stepping and g.state == "armed"


def _topple_with_targets(q_cmd_of):
    """synthetic_fall (a rigid topple from a quiet stand) with the standing controller's targets q_cmd_of(i); (fire time, guard)."""
    g = fg.FallGuard()
    for i, (t, q, dq, quat, gyro) in enumerate(synthetic_fall(0.0)):
        if g.step(t, q, dq, quat, gyro, None, q_cmd_of(i)) is not None:
            return t, g
    return None, g


def test_a_hit_with_a_commanded_step_still_fires_at_the_capture_point():
    """The same weight shift but with the body rotating fast (|gyro| 1.5 rad/s: a push, SONIC steps in reaction): not a planned step; the
    capture-point test must fire exactly when it does without q_cmd (the first version of the commanded-step rule delayed this by 0.2 s)."""
    rows = _weight_shift_rows(8.0, 0.3, gyro=(0.0, 1.5, 0.0))
    g_old, g_new = fg.FallGuard(), fg.FallGuard()
    t_old, t_new = _run_cmd(g_old, rows, with_cmd=False), _run_cmd(g_new, rows, with_cmd=True)
    assert t_old is not None and t_new == t_old and g_new.reason == g_old.reason


def test_steady_offset_and_slow_drift_of_the_standing_targets_are_not_a_step():
    """Measured in the sim: the targets of an idle stand are 1-5 cm off level and wander by a few mm per second. Neither is a commanded step:
    the capture-point test stays on, a rigid topple still fires (an absolute level made the guard step-blind for seconds)."""
    offset = STAND_Q.copy()
    offset[3] += 0.5                                           # left knee target 0.5 rad off: 3.4 cm height difference of the soles
    t_off, g = _topple_with_targets(lambda i: offset)
    assert t_off is not None and not g.stepping and g.reason in ("capture-point", "tilt", "impulse", "tilt-rate")
    t_drift, g = _topple_with_targets(lambda i: STAND_Q + (offset - STAND_Q) * min(1.0, i / 150.0))     # 3.4 cm over 3 s
    assert t_drift is not None and not g.stepping


def test_a_fast_commanded_lift_is_a_step_only_for_step_cmd_s():
    """A commanded lift that stays up is a step while it rises; after step_cmd_s the measured lift (or nothing) decides."""
    g = fg.FallGuard()
    q_up = STAND_Q.copy()
    q_up[0], q_up[3], q_up[4] = -0.65, 1.32, -0.71
    flags = []
    for i in range(200):                                       # 1 s quiet, then the targets jump up and stay (the joints stay down: stuck foot)
        g.step(i * 0.02, STAND_Q, np.zeros(29), quat_lean(0.0, 0.0), np.zeros(3), None, STAND_Q if i < 50 else q_up)
        flags.append(g.stepping)
    assert flags[50] and not flags[49] and not flags[-1]
