"""Opt-in waist-roll feedback in player_core.Player (fb_row / fb_k / fb_kd / fb_cap): plans without the keys are unchanged."""
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTED = Path(__file__).resolve().parents[2] / "scripted"
sys.path.insert(0, str(SCRIPTED))
import player_core as pc  # noqa: E402


def traj(T=60, **extra):
    q = np.zeros((T, 29))
    tr = {"q_ref": q, "kp": np.full((T, 29), 20.0), "kd": np.full((T, 29), 1.0), "bal": np.zeros(T), "com_b": np.zeros((T, 3)),
          "e_ref": np.zeros((T, 2)), "phase": np.zeros(T, int), "phase_names": ["a"], "tilt_lim": np.full(T, 180.0), "dt": 0.02,
          "kx": 0.0, "kv": 0.0, "ky": 0.0, "kvy": 0.0, "max_shift": 0.0, "T": T, "t_end": T * 0.02}
    tr.update(extra)
    return tr


def quat_roll(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), np.sin(a), 0.0, 0.0])      # about the pelvis x axis


def run(tr, quats):
    pl = pc.Player(tr)
    pl.start(np.zeros(29), 0.0)
    out = []
    for i, qt in enumerate(quats):
        out.append(pl.step(i * 0.02, np.zeros(29), np.zeros(29), qt, np.zeros(3))["q"].copy())
    return np.array(out)


def test_without_keys_nothing_changes():
    quats = [quat_roll(5 * np.sin(i / 5)) for i in range(60)]
    a = run(traj(), quats)
    b = run(traj(fb_k=3.0, fb_kd=0.2), quats)             # gains without fb_row: still off
    assert np.array_equal(a, b)
    assert np.abs(a[:, pc.WAIST_ROLL]).max() == 0.0


def test_feedback_moves_only_the_waist_roll_on_flagged_rows():
    T = 60
    fb = np.zeros(T)
    fb[20:40] = 1.0
    tr = traj(fb_row=fb, fb_k=2.0, fb_kd=0.0, fb_cap=0.2)
    out = run(tr, [quat_roll(5.0)] * T)
    assert np.abs(out[:20]).max() == 0.0 and np.abs(out[40:]).max() == 0.0
    wr = out[20:40, pc.WAIST_ROLL]
    assert np.all(np.abs(wr) > 0.1) and np.all(np.abs(wr) <= 0.2 + 1e-9)       # 2.0 * 0.087 rad = 0.17
    other = np.delete(out[20:40], pc.WAIST_ROLL, axis=1)
    assert np.abs(other).max() == 0.0
    out2 = run(traj(fb_row=fb, fb_k=-2.0, fb_kd=0.0, fb_cap=0.2), [quat_roll(5.0)] * T)
    assert np.allclose(out2[20:40, pc.WAIST_ROLL], -wr)


def test_validate_checks_the_keys():
    T = 60
    assert pc.validate(traj(fb_row=np.zeros(T), fb_k=1.0, fb_kd=0.1)) == []
    assert any("fb_row" in p for p in pc.validate(traj(fb_row=np.zeros(T + 1))))
    assert any("fb_row" in p for p in pc.validate(traj(fb_row=np.full(T, 2.0))))
    assert any("fb_k" in p for p in pc.validate(traj(fb_row=np.zeros(T), fb_k=9.0)))


def test_per_joint_weights():
    T = 60
    vec = np.zeros(29)
    vec[1] = 1.0
    vec[7] = -0.5          # hip rolls
    out = run(traj(fb_row=np.ones(T), fb_k=1.0, fb_kd=0.0, fb_cap=0.2, fb_vec=vec), [quat_roll(5.0)] * T)
    r = out[10, [1, 7]]
    assert r[0] > 0.05 and np.isclose(r[1], -0.5 * r[0], atol=1e-9) and out[10, pc.WAIST_ROLL] == 0.0
    assert any("fb_vec" in p for p in pc.validate(traj(fb_row=np.zeros(T), fb_vec=np.zeros(5))))
