"""manipulation/contact: the torque-residual contact estimate of the Dex3, on synthetic closes (air: the torque follows the finger angle;
object: the fingers stall short of the command and the torque rises by a load)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from humanoid_arc_bme.onboard.manipulation.contact import (FINGERS, AirBaseline, CalibrationError, Close, ContactEstimator,
                                                          ContactProfile, calibrate)
from humanoid_arc_bme.onboard.manipulation.dex3 import Dex3Hand

HAND = Dex3Hand("right")
HZ = 50.0
SIGN = np.sign(HAND.closed_pose - HAND.open_pose)
STIFF = np.array([0.30, 0.25, 0.20, 0.30, 0.20, 0.30, 0.20])       # N m per rad of the empty hand's spring
BIAS = np.array([0.05, -0.03, 0.02, -0.04, 0.03, 0.06, -0.02])


def free_torque(q):
    return SIGN * (STIFF * np.abs(q - HAND.open_pose)) + BIAS


def close(rng, load=None, stall=0.6, noise=0.01, T=100, hold_s=1.0, release=None):
    """One close: the command goes open -> closed in 1 s then stays; the fingers follow it on air, or stop at closure `stall` on the object
    (`load`: per finger N m of extra torque ramped in over 0.2 s; fingers not in `load` close freely, the object does not touch them)."""
    n_close, n_hold = int(HZ), int(hold_s * HZ)
    t = np.arange(n_close + n_hold) / HZ
    r_cmd = np.minimum(t, 1.0)[:, None]
    cmd = HAND.open_pose + r_cmd * (HAND.closed_pose - HAND.open_pose)
    q = cmd.copy()
    tau = np.zeros_like(q)
    for k, (f, idx) in enumerate(FINGERS.items()):
        for j in idx:
            if load is not None and load[k] > 0.0:
                r = np.minimum(r_cmd[:, 0], stall)
                q[:, j] = HAND.open_pose[j] + r * (HAND.closed_pose[j] - HAND.open_pose[j])
    for i in range(len(t)):
        tau[i] = free_torque(q[i])
        if load is not None:
            ramp = np.clip((t[i] - stall) / 0.2, 0.0, 1.0)
            for k, idx in enumerate(FINGERS.values()):
                tau[i, list(idx)] += SIGN[list(idx)] * load[k] * ramp * (0.0 if release is not None and t[i] >= release[0] else 1.0)
    return Close(t, q + rng.normal(0, 1e-3, q.shape), tau + rng.normal(0, noise, tau.shape), cmd)


def fleet(seed=0, n=5, **kw):
    rng = np.random.default_rng(seed)
    return [close(rng, **kw) for _ in range(n)]


LOAD = (0.35, 0.30, 0.40)                                          # thumb, middle, index: a mug in a three-finger grasp


@pytest.fixture(scope="module")
def profile():
    return calibrate(fleet(0, 5), fleet(1, 5, load=LOAD))


def test_baseline_reproduces_the_free_torque_and_clamps_outside_the_recorded_range():
    base = AirBaseline.from_closes(fleet(0, 5))
    for r in (0.1, 0.5, 0.9):
        q = HAND.open_pose + r * (HAND.closed_pose - HAND.open_pose)
        assert np.abs(base.tau_free(q) - free_torque(q)).max() < 0.02
    assert np.all(np.isfinite(base.tau_free(HAND.closed_pose * 1.5)))
    assert base.residual(HAND.open_pose, free_torque(HAND.open_pose)).max() < 0.03


def test_thresholds_sit_midway_between_the_classes(profile):
    th = profile.thresholds
    assert 0.0 < th.r_off < th.r_on and th.r_pull > 0.0
    assert 0.02 < th.r_on < min(LOAD)                                # above the air noise, below the weakest load
    assert 0.02 < th.short_rad < (1 - 0.6) * 1.0                     # between "reached the command" and "stopped at 60 %"
    air = max(float(profile.baseline.residual(c.q, c.tau).max()) for c in fleet(2, 5))
    assert air < th.r_off                                            # unseen air closes stay below the lower threshold


def test_calibration_refuses_overlapping_classes_and_unusable_data():
    with pytest.raises(CalibrationError, match="r_on: the classes overlap"):
        calibrate(fleet(0, 5, noise=0.05), fleet(1, 5, load=(0.08, 0.08, 0.08), noise=0.05))     # the load is the size of the air noise
    with pytest.raises(CalibrationError, match="at least 3"):
        calibrate(fleet(0, 2), fleet(1, 5, load=LOAD))
    stuck = fleet(0, 4)
    flat = [Close(c.t, np.tile(c.q[0], (len(c.t), 1)), c.tau, c.cmd) for c in stuck]
    with pytest.raises(CalibrationError, match="did not move"):
        AirBaseline.from_closes(flat)
    with pytest.raises(CalibrationError):
        Close(np.arange(5) / HZ, np.zeros((5, 7)), np.zeros((5, 7)), np.zeros((5, 7)))
    rng = np.random.default_rng(3)
    with pytest.raises(CalibrationError, match="short_rad"):                     # loaded, but the fingers still reach the command: no "stopped short"
        calibrate(fleet(0, 5), [close(rng, load=LOAD, stall=1.0) for _ in range(5)])


def run(est, c, speed=0.0, start=0):
    events = []
    for i in range(start, len(c.t)):
        s = est.update(c.t[i], c.q[i], c.tau[i], c.cmd[i], speed)
        events += list(s.events)
    return events, s


def test_a_grasp_is_confirmed_once_on_the_object_and_never_on_air(profile):
    est = ContactEstimator("right", profile)
    for c in fleet(5, 20):
        est.reset()
        assert run(est, c)[0] == []                                              # 20 empty closes: no event
    for c in fleet(6, 10, load=LOAD):
        est.reset()
        ev, s = run(est, c)
        assert ev == ["grasp_confirmed"] and s.confirmed and sum(s.loaded.values()) == 3


def test_one_loaded_finger_is_not_a_grasp_but_two_are(profile):
    est = ContactEstimator("right", profile)
    rng = np.random.default_rng(7)
    assert run(est, close(rng, load=(0.0, 0.0, 0.4)))[0] == []                   # only the index touches (a push, not a grasp)
    est.reset()
    assert run(est, close(rng, load=(0.0, 0.35, 0.4)))[0] == ["grasp_confirmed"]


def test_slip_is_loss_of_load_while_the_fingers_keep_closing(profile):
    est = ContactEstimator("right", profile)
    rng = np.random.default_rng(8)
    c = close(rng, load=LOAD, hold_s=2.0)
    run(est, c)                                                                  # confirmed during the hold
    assert est._confirmed
    # the object slides out while the arm carries it: load gone, fingers close on
    t0 = c.t[-1]
    events = []
    for i in range(1, 30):
        r = min(0.6 + 0.02 * i, 1.0)
        q = HAND.open_pose + r * (HAND.closed_pose - HAND.open_pose)
        events += list(est.update(t0 + i / HZ, q, free_torque(q), HAND.closed_pose, hand_speed_mps=0.4).events)
    assert events == ["slip"] and not est._confirmed


def test_pull_needs_a_still_arm(profile):
    rng = np.random.default_rng(9)
    for speed, want in ((0.0, ["pull"]), (0.4, [])):
        est = ContactEstimator("right", profile)
        c = close(rng, load=LOAD, hold_s=2.0)
        run(est, c, speed=speed)
        t0, events = c.t[-1], []
        for i in range(1, 20):                                                   # the person takes the mug: the load falls within 0.2 s, fingers stay
            frac = max(0.0, 1.0 - i / 10.0)
            q = c.q[-1]
            tau = c.tau[-1] - SIGN * np.repeat(LOAD, [3, 2, 2]) * (1.0 - frac)
            events += list(est.update(t0 + i / HZ, q, tau, HAND.closed_pose, speed).events)
        assert events == want
    est = ContactEstimator("right", profile)
    held = close(rng, load=LOAD, hold_s=4.0)
    ev, _ = run(est, held)                                                       # a steady hold with the arm still: confirmed, then nothing
    assert ev == ["grasp_confirmed"]


def test_bad_samples_are_ignored_and_the_profile_round_trips(profile, tmp_path):
    est = ContactEstimator("right", profile)
    s = est.update(0.0, [np.nan] * 7, np.zeros(7), np.zeros(7))
    assert s.events == () and not s.confirmed
    assert est.update(0.1, np.zeros(3), np.zeros(7), np.zeros(7)).events == ()
    p = tmp_path / "contact.json"
    profile.save(p)
    back = ContactProfile.load(p)
    assert back.thresholds == profile.thresholds and np.allclose(back.baseline.tau_grid, profile.baseline.tau_grid)
    assert set(json.load(open(p))) == {"baseline", "thresholds"}
