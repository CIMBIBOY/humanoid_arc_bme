"""Leg-length roll term (scripted/balance.py Balancer.roll_offsets, plan keys k_roll / k_roll_d).

With the keys the term lengthens the leg on the low side and keeps hip+knee+ankle pitch per leg (soles parallel to the pelvis).
Both shipped plans (getup_back_i2w, getup_front_f3w) carry the keys."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
sys.path.insert(0, str(SCRIPTED))
import balance as B  # noqa: E402
import player_core as PC  # noqa: E402

I2W = SCRIPTED / "traj" / "getup_back_i2w.npz"


def _quat_roll(roll, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])   # roll about x, then pitch about y (w, x, y, z)


def test_low_left_side_lengthens_the_left_leg_and_keeps_the_soles_parallel():
    b = B.Balancer(k_roll=1.5, k_roll_d=0.0)
    d = b.roll_offsets(_quat_roll(-0.1))            # left side low
    s = 1.5 * -0.1
    assert d[3] == pytest.approx(s) and d[9] == pytest.approx(-s)          # left knee extends, right knee flexes
    assert d[0] == pytest.approx(-s / 2) and d[4] == pytest.approx(-s / 2)
    assert d[6] == pytest.approx(s / 2) and d[10] == pytest.approx(s / 2)
    for h, k, a in ((0, 3, 4), (6, 9, 10)):
        assert d[h] + d[k] + d[a] == pytest.approx(0.0)
    others = np.ones(29, bool)
    others[[0, 3, 4, 6, 9, 10]] = False
    assert not d[others].any()


def test_roll_term_is_capped_and_uses_the_rate():
    b = B.Balancer(k_roll=6.0, k_roll_d=1.0)
    assert abs(b.roll_offsets(_quat_roll(-0.5))[3]) == pytest.approx(B.ROLL_CAP)
    b = B.Balancer(k_roll=0.0, k_roll_d=1.0)
    b.roll_offsets(_quat_roll(0.0))
    d = b.roll_offsets(_quat_roll(-0.02))           # rolling toward the left: rate term also lengthens the left leg
    assert d[3] < 0 < d[9]


def test_roll_term_is_independent_of_forward_pitch():
    d0 = B.Balancer(k_roll=1.5).roll_offsets(_quat_roll(-0.1, 0.0))
    d1 = B.Balancer(k_roll=1.5).roll_offsets(_quat_roll(-0.1, 0.6))     # 34 deg forward, as in the lift
    assert d1[3] == pytest.approx(d0[3], abs=1e-9)


def test_player_reads_the_keys_and_validate_bounds_them():
    tr = PC.load_traj(I2W)
    tr["k_roll"], tr["k_roll_d"] = np.array(1.5), np.array(0.2)
    pl = PC.Player(tr)
    assert pl.bal.k_roll == 1.5 and pl.bal.k_roll_d == 0.2
    assert not [p for p in PC.validate(tr) if "roll gain" in p]
    tr["k_roll"] = np.array(-1.5)
    assert any("roll gain k_roll" in p for p in PC.validate(tr))
    tr["k_roll"], tr["k_roll_d"] = np.array(1.5), np.array(2.0)
    assert any("roll gain k_roll_d" in p for p in PC.validate(tr))
