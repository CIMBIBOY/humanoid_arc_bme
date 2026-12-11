"""Leg-length roll term (scripted/balance.py Balancer.roll_offsets, plan keys k_roll / k_roll_d).

Plans without the keys must play bit-identically to the code before the term existed; with the keys the term lengthens
the leg on the low side and keeps hip+knee+ankle pitch per leg (soles parallel to the pelvis)."""
import importlib.util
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


def _quat_roll(roll, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])   # roll about x, then pitch about y (w, x, y, z)


def _old_modules():
    """balance.py and player_core.py as on origin/main before the roll term (git show), loaded as separate modules."""
    root = subprocess.run(["git", "-C", str(SCRIPTED), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    base = subprocess.run(["git", "-C", root, "merge-base", "HEAD", "origin/main"], capture_output=True, text=True).stdout.strip()
    if not base:
        pytest.skip("no origin/main to compare with")
    mods = {}
    for name in ("balance", "player_core"):
        src = subprocess.run(["git", "-C", root, "show", f"{base}:standup/scripted/{name}.py"], capture_output=True, text=True)
        if src.returncode:
            pytest.skip(f"cannot read {name}.py at {base}")
        if name == "balance" and "k_roll" in src.stdout:
            pytest.skip("the merge base already has the roll term")
        m = types.ModuleType(f"old_{name}")
        m.__file__ = str(SCRIPTED / f"{name}.py")
        sys.modules[f"old_{name}"] = m
        code = src.stdout.replace("from balance import", "from old_balance import").replace("import balance", "import old_balance as balance")
        exec(compile(code, m.__file__, "exec"), m.__dict__)
        mods[name] = m
    return mods["player_core"]


def test_plan_without_keys_plays_bit_identically_to_the_old_code():
    old = _old_modules()
    tr_new, tr_old = PC.load_traj(V9), old.load_traj(V9)
    assert "k_roll" not in tr_new
    pn, po = PC.Player(tr_new), old.Player(tr_old)
    rng = np.random.default_rng(3)
    q0 = tr_new["q_ref"][0] + rng.normal(0, 0.05, 29)
    pn.start(q0, 0.0)
    po.start(q0, 0.0)
    for i in range(0, tr_new["T"] + 60, 3):          # whole plan, past its end (balancer always on), noisy states
        t = i * tr_new["dt"]
        k = min(i, tr_new["T"] - 1)
        q = tr_new["q_ref"][k] + rng.normal(0, 0.03, 29)
        dq = rng.normal(0, 0.3, 29)
        quat = _quat_roll(rng.normal(0, 0.08), rng.normal(0, 0.1))
        gyro = rng.normal(0, 0.2, 3)
        a, b = pn.step(t, q, dq, quat, gyro), po.step(t, q, dq, quat, gyro)
        assert np.array_equal(a["q"], b["q"]) and np.array_equal(a["kp"], b["kp"]) and a["abort"] == b["abort"], i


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
    tr = PC.load_traj(V9)
    tr["k_roll"], tr["k_roll_d"] = np.array(1.5), np.array(0.2)
    pl = PC.Player(tr)
    assert pl.bal.k_roll == 1.5 and pl.bal.k_roll_d == 0.2
    assert not [p for p in PC.validate(tr) if "roll gain" in p]
    tr["k_roll"] = np.array(-1.5)
    assert any("roll gain k_roll" in p for p in PC.validate(tr))
    tr["k_roll"], tr["k_roll_d"] = np.array(1.5), np.array(2.0)
    assert any("roll gain k_roll_d" in p for p in PC.validate(tr))
