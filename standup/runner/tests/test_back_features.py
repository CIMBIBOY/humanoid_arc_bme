"""Opt-in Player features the shipped plans use (pace, roll fade, ready flag), on the shipped plans themselves
(getup_back_i2w, getup_front_f3w) and their layouts' sha256 pins."""
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTED))
import player_core as PC  # noqa: E402

I2W = SCRIPTED / "traj" / "getup_back_i2w.npz"
PLANS = [(I2W, RUNNER / "layout_scripted_g1_back_i2w.yaml"),
         (SCRIPTED / "traj" / "getup_front_f3w.npz", RUNNER / "layout_scripted_g1_front_f3w.yaml")]


def _quat(roll=0.0, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])


@pytest.mark.parametrize("plan, layout", PLANS)
def test_shipped_plan_validates_carries_the_feedback_keys_and_its_layout_pins_its_sha(plan, layout):
    tr = PC.load_traj(plan)
    assert PC.validate(tr, need_envelope=True) == []
    for key in ("pace_row0", "pace_stall_s", "roll_fade_k0", "k_roll", "retry_row"):
        assert key in tr
    sha = hashlib.sha256(plan.read_bytes()).hexdigest()
    assert re.search(r"traj_sha256: ([0-9a-f]{64})", layout.read_text()).group(1) == sha


@pytest.mark.parametrize("plan, layout", PLANS)
def test_shipped_plan_player_runs_without_error(plan, layout):
    tr = PC.load_traj(plan)
    p = PC.Player(tr)
    q0 = tr["q_ref"][0].copy()
    p.start(q0, 0.0)
    quat = np.array([0.7071, 0.0, -0.7071, 0.0])   # lying on the back
    for k in range(60):
        r = p.step(k * 0.02, q0, np.zeros(29), quat, np.zeros(3))
    assert np.all(np.isfinite(r["q"]))


def test_removed_hover_keys_are_refused():
    tr = PC.load_traj(I2W)
    tr["hover_row0"], tr["hover_row1"] = np.array(80.0), np.array(120.0)
    assert any("hover" in p for p in PC.validate(tr))


def test_roll_fade_scales_the_roll_term_by_the_knee_angle():
    tr = PC.load_traj(I2W)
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
    tr = PC.load_traj(I2W)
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
    tr = PC.load_traj(I2W)
    tr["pace_row0"], tr["pace_row1"] = np.array(470.0), np.array(800.0)
    tr["pace_stall_s"] = np.array(0.0)      # the plan's stall retry (jump back to pace_back_row) is off: this tests the clock rate alone
    tr["pace_back_row"] = np.array(470.0)   # the clock never goes before min(pace_row0, pace_back_row)
    pl = PC.Player(tr)
    q = tr["q_ref"][470].copy()
    pl.start(q, 0.0)
    pl.t0 = -470 * 0.02                      # start the clock at row 470
    quat = _quat(0.0, 0.0)
    # force a large forward COM error through e_ref
    tr["e_ref"] = tr["e_ref"].copy()
    tr["e_ref"][:, 0] = -0.4                 # COM error = e - e_ref = about +0.4 m ahead -> rho at its minimum
    rows = []
    for k in range(60):
        r = pl.step(0.0 + 0.02 * k, q, np.zeros(29), quat, np.zeros(3))
        rows.append(r["row"])
    assert pl.rho == pytest.approx(pl.pace_rho_min) and pl.t_off > 0
    assert min(rows) >= 470 - 1                # never before the window's first row (= pace_back_row here)
    # no error: the plan runs at full speed
    tr2 = PC.load_traj(I2W)
    tr2["pace_row0"], tr2["pace_row1"] = np.array(470.0), np.array(800.0)
    tr2["e_ref"] = np.zeros_like(tr2["e_ref"])
    tr2["pace_dead"] = np.array(1.0)
    tr2["pace_stall_s"] = np.array(0.0)
    p2 = PC.Player(tr2)
    p2.start(q, 0.0)
    p2.t0 = -470 * 0.02
    for k in range(60):
        r = p2.step(0.02 * k, q, np.zeros(29), quat, np.zeros(3))
    assert p2.t_off == 0.0 and p2.rho == 1.0 and r["row"] == 470 + 59


def test_pace_stall_aborts_after_the_maximum_delay():
    tr = PC.load_traj(I2W)
    tr["pace_row0"], tr["pace_row1"], tr["pace_max_delay"] = np.array(470.0), np.array(800.0), np.array(0.5)
    tr["pace_stall_s"] = np.array(0.0)
    tr["e_ref"] = tr["e_ref"].copy()
    tr["e_ref"][:, 0] = -0.4
    pl = PC.Player(tr)
    q = tr["q_ref"][470].copy()
    pl.start(q, 0.0)
    pl.t0 = -480 * 0.02
    aborts = [pl.step(0.02 * k, q, np.zeros(29), _quat(), np.zeros(3))["abort"] for k in range(200)]
    assert any(a and "delayed" in a for a in aborts)
