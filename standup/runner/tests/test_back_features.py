"""Opt-in Player features of the hands-free back get-up (hover, pace, roll fade, ready flag).

Plans without the keys (v9, candA9) must play bit-identically to the committed code (git HEAD of this branch)."""
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
sys.path.insert(0, str(SCRIPTED))
import balance as B  # noqa: E402
import player_core as PC  # noqa: E402

V9 = SCRIPTED / "traj" / "getup_v9.npz"
A9 = SCRIPTED / "traj" / "getup_candA9.npz"


def _quat(roll=0.0, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])


def _head_modules():
    root = subprocess.run(["git", "-C", str(SCRIPTED), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    mods = {}
    for name in ("balance", "player_core"):
        src = subprocess.run(["git", "-C", root, "show", f"HEAD:standup/scripted/{name}.py"], capture_output=True, text=True)
        if src.returncode:
            pytest.skip(f"cannot read HEAD:{name}.py")
        m = types.ModuleType(f"head_{name}")
        m.__file__ = str(SCRIPTED / f"{name}.py")
        sys.modules[f"head_{name}"] = m
        code = src.stdout.replace("from balance import", "from head_balance import")
        exec(compile(code, m.__file__, "exec"), m.__dict__)
        mods[name] = m
    return mods["player_core"]


@pytest.mark.parametrize("path", [V9, A9])
def test_plans_without_the_keys_play_bit_identically_to_head(path):
    old = _head_modules()
    tr_new, tr_old = PC.load_traj(path), old.load_traj(path)
    pn, po = PC.Player(tr_new), old.Player(tr_old)
    rng = np.random.default_rng(5)
    q0 = tr_new["q_ref"][0] + rng.normal(0, 0.05, 29)
    pn.start(q0, 0.0)
    po.start(q0, 0.0)
    for i in range(0, tr_new["T"] + 60, 2):
        t = i * tr_new["dt"]
        k = min(i, tr_new["T"] - 1)
        q = tr_new["q_ref"][k] + rng.normal(0, 0.03, 29)
        dq = rng.normal(0, 0.3, 29)
        quat = _quat(rng.normal(0, 0.1), rng.normal(0, 0.3))
        gyro = rng.normal(0, 0.2, 3)
        a, b = pn.step(t, q, dq, quat, gyro), po.step(t, q, dq, quat, gyro)
        assert np.array_equal(a["q"], b["q"]) and np.array_equal(a["kp"], b["kp"]) and a["row"] == b["row"] and a["done"] == b["done"], i


def test_leg_elevation_and_its_inverse():
    for pitch in (-1.5, -0.8, 0.0, 0.4):
        quat = _quat(0.0, pitch)
        for eps in (-0.1, 0.0, 0.5, 1.2):
            q = PC.hip_for_elevation(eps, quat)
            assert PC.leg_elevation(q, quat) == pytest.approx(eps, abs=1e-6)
    # standing: a hanging leg points down, horizontal at q = -pi/2
    assert PC.leg_elevation(0.0, _quat()) == pytest.approx(-math.pi / 2)
    assert PC.leg_elevation(-math.pi / 2, _quat()) == pytest.approx(0.0, abs=1e-9)


def test_hover_overrides_only_the_hip_pitch_between_its_rows():
    tr = PC.load_traj(A9)
    tr["hover_row0"], tr["hover_row1"], tr["hover_eps_land"] = np.array(80.0), np.array(120.0), np.array(0.1)
    pl = PC.Player(tr)
    q = tr["q_ref"][0].copy()
    pl.start(q, 0.0)
    quat = _quat(0.0, -1.0)
    base = PC.Player(PC.load_traj(A9))
    base.start(q, 0.0)
    for i in range(0, 160):
        t = i * 0.02
        a, b = pl.step(t, q, np.zeros(29), quat, np.zeros(3)), base.step(t, q, np.zeros(29), quat, np.zeros(3))
        if i < 80 or i > 135:
            assert np.array_equal(a["q"], b["q"]), i
        else:
            others = np.ones(29, bool)
            others[[0, 6]] = False
            assert np.array_equal(a["q"][others], b["q"][others]), i
    assert pl.hover_eps0 is not None


def test_roll_fade_scales_the_roll_term_by_the_knee_angle():
    tr = PC.load_traj(A9)
    tr["roll_fade_k0"], tr["roll_fade_k1"] = np.array(1.0), np.array(2.0)
    pl = PC.Player(tr)
    q = tr["q_ref"][600].copy()
    pl.start(q, 0.0)
    quat = _quat(-0.1)
    outs = {}
    for knee in (0.5, 1.5, 2.5):
        qq = q.copy()
        qq[3] = qq[9] = knee
        pl.bal.prev_roll = None
        pl.step(12.0, qq, np.zeros(29), quat, np.zeros(3))
        outs[knee] = pl.bal.roll_scale
    assert outs[0.5] == 0.0 and outs[1.5] == pytest.approx(0.5) and outs[2.5] == 1.0


def test_ready_flag_needs_done_still_and_upright():
    tr = PC.load_traj(V9)
    pl = PC.Player(tr)
    q = tr["q_ref"][-1].copy()
    pl.start(q, 0.0)
    t0 = tr["t_end"] + 0.5
    quat = _quat()
    res = [pl.step(t0 + 0.02 * k, q, np.zeros(29), quat, np.zeros(3))["ready"] for k in range(80)]
    assert not res[10] and res[-1]                      # still for 1 s -> ready
    pl2 = PC.Player(tr)
    pl2.start(q, 0.0)
    res = [pl2.step(t0 + 0.02 * k, q, np.zeros(29), quat, np.array([0.3, 0, 0]))["ready"] for k in range(80)]
    assert not any(res)                                 # gyro 0.3 rad/s: never
    pl3 = PC.Player(tr)
    pl3.start(q, 0.0)
    res = [pl3.step(t0 + 0.02 * k, q, np.zeros(29), _quat(0.0, 0.1), np.zeros(3))["ready"] for k in range(80)]
    assert not any(res)                                 # 5.7 deg tilt: never
    pl4 = PC.Player(tr)
    pl4.start(q, 0.0)
    assert not pl4.step(1.0, q, np.zeros(29), quat, np.zeros(3))["ready"]    # plan not done


def test_pace_slows_the_plan_when_the_com_runs_ahead_and_reverses_it():
    tr = PC.load_traj(A9)
    tr["pace_row0"], tr["pace_row1"] = np.array(470.0), np.array(800.0)
    pl = PC.Player(tr)
    q = tr["q_ref"][470].copy()
    pl.start(q, 0.0)
    pl.t0 = -470 * 0.02                      # start the clock at row 470
    quat = _quat(0.0, 0.0)
    # without a pitch the COM error equals the plan's e_ref only by chance; force a large forward error through e_ref
    tr["e_ref"] = tr["e_ref"].copy()
    tr["e_ref"][:, 0] = -0.4                 # COM error = e - e_ref = about +0.4 m ahead -> rho at its minimum
    rows = []
    for k in range(60):
        r = pl.step(0.0 + 0.02 * k, q, np.zeros(29), quat, np.zeros(3))
        rows.append(r["row"])
    assert pl.rho == pytest.approx(pl.pace_rho_min) and pl.t_off > 0
    assert min(rows) >= 470 - 1                # never before the window's first row
    # no error: the plan runs at full speed
    tr2 = PC.load_traj(A9)
    tr2["pace_row0"], tr2["pace_row1"] = np.array(470.0), np.array(800.0)
    tr2["e_ref"] = np.zeros_like(tr2["e_ref"])
    tr2["pace_dead"] = np.array(1.0)
    p2 = PC.Player(tr2)
    p2.start(q, 0.0)
    p2.t0 = -470 * 0.02
    for k in range(60):
        r = p2.step(0.02 * k, q, np.zeros(29), quat, np.zeros(3))
    assert p2.t_off == 0.0 and p2.rho == 1.0 and r["row"] == 470 + 59


def test_pace_stall_aborts_after_the_maximum_delay():
    tr = PC.load_traj(A9)
    tr["pace_row0"], tr["pace_row1"], tr["pace_max_delay"] = np.array(470.0), np.array(800.0), np.array(0.5)
    tr["e_ref"] = tr["e_ref"].copy()
    tr["e_ref"][:, 0] = -0.4
    pl = PC.Player(tr)
    q = tr["q_ref"][470].copy()
    pl.start(q, 0.0)
    pl.t0 = -480 * 0.02
    aborts = [pl.step(0.02 * k, q, np.zeros(29), _quat(), np.zeros(3))["abort"] for k in range(200)]
    assert any(a and "delayed" in a for a in aborts)


BACK_V1 = SCRIPTED / "traj" / "getup_back_v1.npz"
LAYOUT_V1 = Path(__file__).resolve().parents[1] / "layout_scripted_g1_back_v1.yaml"


def test_back_v1_plan_validates_and_layout_pins_its_sha():
    import hashlib
    import re
    tr = PC.load_traj(BACK_V1)
    assert PC.validate(tr, need_envelope=True) == []
    for key in ("pace_row0", "pace_stall_s", "roll_fade_k0", "hover_row0", "retry_row"):
        assert key in tr
    sha = hashlib.sha256(BACK_V1.read_bytes()).hexdigest()
    assert re.search(r"traj_sha256: ([0-9a-f]{64})", LAYOUT_V1.read_text()).group(1) == sha


def test_back_v1_player_runs_a_full_plan_without_error():
    tr = PC.load_traj(BACK_V1)
    p = PC.Player(tr)
    q0 = tr["q_ref"][0].copy()
    p.start(q0, 0.0)
    quat = np.array([0.7071, 0.0, -0.7071, 0.0])   # lying on the back
    for k in range(60):
        r = p.step(k * 0.02, q0, np.zeros(29), quat, np.zeros(3))
    assert np.all(np.isfinite(r["q"]))


BACK_V2 = SCRIPTED / "traj" / "getup_back_v2.npz"
LAYOUT_V2 = Path(__file__).resolve().parents[1] / "layout_scripted_g1_back_v2.yaml"
V1_SHA = "44667633709a04ea72e310a910ab54b22ff74413ed1f7a30d5536a836399caf9"


def test_v1_plan_file_is_untouched():
    import hashlib
    assert hashlib.sha256(BACK_V1.read_bytes()).hexdigest() == V1_SHA


def test_back_v2_plan_validates_and_layout_pins_its_sha():
    import hashlib
    import re
    if not BACK_V2.exists():
        pytest.skip("getup_back_v2.npz not built")
    tr = PC.load_traj(BACK_V2)
    assert PC.validate(tr, need_envelope=True) == []
    for key in ("pace_row0", "pace_stall_s", "roll_fade_k0", "hover_row0", "retry_row"):
        assert key in tr                                    # v2 keeps every v1 safety/feedback key
    sha = hashlib.sha256(BACK_V2.read_bytes()).hexdigest()
    assert re.search(r"traj_sha256: ([0-9a-f]{64})", LAYOUT_V2.read_text()).group(1) == sha
    v1 = PC.load_traj(BACK_V1)
    assert tr["q_ref"].shape == v1["q_ref"].shape
    # arms only move within a sane band around v1, the legs differ only by the small COM-compensation ankle correction and the earlier waist
    legs = [i for i in range(12)]
    assert np.abs(tr["q_ref"][:, legs] - v1["q_ref"][:, legs]).max() < 0.2
    assert np.abs(tr["q_ref"][-1] - v1["q_ref"][-1]).max() < 0.35        # stand pose (done gate: arm err 0.3) is nearly the same
