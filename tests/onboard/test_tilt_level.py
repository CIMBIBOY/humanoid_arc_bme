from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.nav.tilt_level import PIVOT, TorsoLeveler, _rot, floor_slope_deg

NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def quat(axis, a):
    q = [np.cos(a / 2), 0.0, 0.0, 0.0]
    q[1 + axis] = np.sin(a / 2)
    return tuple(q)


def seen_by(world, R):
    """World points as a torso rotated by R (torso -> world, about the pelvis) sees them."""
    return (world - PIVOT) @ R + PIVOT


def floor():
    x, y = np.meshgrid(np.arange(0.4, 3.0, 0.05), np.arange(-1.0, 1.0, 0.05))
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def level(points, q, joints, now=1.0):
    lev = TorsoLeveler(clock=lambda: now)
    lev.update(now, SimpleNamespace(joint_names=NAMES, joint_pos=joints, imu=SimpleNamespace(quat=q)))
    return lev(points)


def test_tilted_torso_floor_comes_back_flat():
    pitch, roll, wr, wp = np.radians([6.0, -7.0, 12.0, 2.0])
    pelvis = _rot(1, pitch) @ _rot(0, roll)
    torso = pelvis @ _rot(0, wr) @ _rot(1, wp)
    q = (np.cos(pitch / 2) * np.cos(roll / 2), np.cos(pitch / 2) * np.sin(roll / 2),
         np.sin(pitch / 2) * np.cos(roll / 2), -np.sin(pitch / 2) * np.sin(roll / 2))
    raw = seen_by(floor(), torso)
    assert np.abs(raw[:, 2]).max() > 0.2 and floor_slope_deg(raw) > 5      # this floor would be flagged
    out = level(raw, q, (0.0, wr, wp))
    assert np.abs(out[:, 2]).max() < 0.02, np.abs(out[:, 2]).max()


def test_nose_down_pitch_raises_the_floor_ahead_and_is_undone():
    raw = seen_by(floor(), _rot(1, np.radians(8)))
    far = floor()[:, 0] > 2.0
    assert raw[far, 2].min() > 0.2                                         # sign: leaning forward, the floor ahead looks higher
    assert np.abs(level(raw, quat(1, np.radians(8)), (0, 0, 0))[:, 2]).max() < 0.02


def test_heading_is_kept_and_level_torso_changes_nothing():
    p = np.array([[2.0, 0.3, 0.5]])
    assert np.allclose(level(p, quat(2, 1.0), (0.4, 0.0, 0.0)), p, atol=1e-9)


def test_without_a_fresh_state_the_scan_is_untouched():
    lev = TorsoLeveler(clock=lambda: 5.0)
    p = floor()
    assert lev(p) is p
    lev.update(1.0, SimpleNamespace(joint_names=NAMES, joint_pos=(0, 0, 0), imu=SimpleNamespace(quat=quat(1, 0.2))))
    assert lev(p) is p
