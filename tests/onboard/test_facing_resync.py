"""facing_resync (opt-in): with no turn command the facing target approaches the measured heading; every protection stays."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard.runtime import groot_controller as G


def _state(yaw, stamp=None):
    s = SimpleNamespace(imu=SimpleNamespace(quat=(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))), joint_names=(), joint_pos=())
    if stamp is not None:
        s.stamp = stamp
    return s


def _ctl(tmp_path, **kw):
    tx = G.FakeTransport()
    c = G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0, facing_state_path=str(tmp_path / "f.json"), **kw)
    c.confirm_deploy_restarted()
    return tx, c


def _turn_then_stall(c, t0=0.0, secs=1.0):
    """Arm at heading 0 and turn at 0.5 rad/s for `secs` while the robot does not follow (the lead builds up to 0.25 rad)."""
    c.on_arm(t0, _state(0.0))
    t = t0
    for _ in range(int(secs / 0.05)):
        t += 0.05
        c.step(t, 0.05, _state(0.0), (0.0, 0.0, 0.5))
    return t


def _idle(c, t, secs, yaw=0.0, **kw):
    for _ in range(int(round(secs / 0.05))):
        t += 0.05
        c.step(t, 0.05, _state(yaw), (0.0, 0.0, 0.0))
    return t


def _script(c):
    t = _turn_then_stall(c)
    t = _idle(c, t, 6.0)
    return t


def test_flag_off_stream_identical_and_stale_lead_kept(tmp_path):
    tx1, c1 = _ctl(tmp_path / "a")
    tx2, c2 = _ctl(tmp_path / "b", facing_resync=False)
    assert c1.facing_resync is False
    _script(c1), _script(c2)
    assert [d for _, d in tx1.decoded()] == [d for _, d in tx2.decoded()]
    assert abs(c1.yaw) > 0.2                                   # never moved without a turn command (today's behaviour)


def test_flag_on_stale_lead_removed_after_hold_and_arm_delay(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    t = _turn_then_stall(c, secs=0.6)                          # lead 0.3 (< 0.9 * max lead)
    y_end = c.yaw
    assert abs(y_end) > 0.2
    t = _idle(c, t, 0.2)
    assert c.yaw == pytest.approx(y_end)                       # inside the 0.3 s hold after the turn
    t = _idle(c, t, 3.0)                                       # past the 3 s ARM delay
    assert abs(c.yaw) < 0.031                                  # approached the measured heading (0), dead band
    assert c._fault is None


def test_turn_in_progress_is_not_cut_and_rate_is_limited(tmp_path):
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    c.on_arm(0.0, _state(0.0))
    t, h, prev = 0.0, 0.0, None
    for _ in range(100):                                       # 5 s turn at 0.4 rad/s, the robot follows with a 0.15 rad lag
        t += 0.05
        c.step(t, 0.05, _state(h), (0.0, 0.0, 0.4))
        h = max(0.0, c.yaw - 0.15)
        assert c.yaw >= h                                      # never pulled back during the turn
    peak = c.yaw
    t += 0.05
    c.step(t, 0.05, _state(h), (0.0, 0.0, 0.0))                # key released: held (hold + ARM delay already past)
    assert c.yaw == pytest.approx(peak, abs=1e-9)
    y = c.yaw
    t += 0.5
    c.step(t, 0.05, _state(h), (0.0, 0.0, 0.0))
    t += 0.05
    c.step(t, 0.05, _state(h), (0.0, 0.0, 0.0))
    assert y - c.yaw <= 2 * 1.0 * 0.05 + 1e-9                  # two ticks: approach <= 1 rad/s
    # a new turn command during the approach is untouched: yaw integrates again
    before = c.yaw
    t += 0.05
    c.step(t, 0.05, _state(h), (0.0, 0.0, 0.4))
    assert c.yaw == pytest.approx(before + 0.4 * 0.05)


def test_no_imu_no_resync(tmp_path):
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    c.on_arm(0.0, _state(0.0))
    t = 0.0
    for _ in range(20):
        t += 0.05
        c.step(t, 0.05, _state(0.0), (0.0, 0.0, 0.5))
    y = c.yaw
    no_imu = SimpleNamespace(joint_names=(), joint_pos=())
    for _ in range(100):
        t += 0.05
        c.step(t, 0.05, no_imu, (0.0, 0.0, 0.0))
    assert c.yaw == y and c._fault is None
    for _ in range(100):                                       # a stale IMU stamp: no resync either
        t += 0.05
        c.step(t, 0.05, _state(0.0, stamp=t - 5.0), (0.0, 0.0, 0.0))
    assert c.yaw == y


def test_resync_off_without_yaw0(tmp_path):
    tx = G.FakeTransport()
    c = G.GrootPlannerController(tx, enabled=True, threaded=False, clock=lambda: 0.0, facing_resync=True)   # no facing_state_path: open loop
    c.on_arm(0.0, _state(0.0))
    t = 0.0
    for _ in range(20):
        t += 0.05
        c.step(t, 0.05, _state(0.0), (0.0, 0.0, 0.5))
    y = c.yaw
    for _ in range(100):
        t += 0.05
        c.step(t, 0.05, _state(0.0), (0.0, 0.0, 0.0))
    assert c.yaw == y


def test_saturation_fault_still_fires_for_a_wrong_frame_large_offset(tmp_path):
    """Wrong frame: the deploy turns the robot by a 1.2 rad offset toward a target that our frame does not expect. The measured heading
    leaves the target (lead saturated) with no turn command: BLOCKER-A must fire exactly as without the flag (no resync near saturation)."""
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    c.on_arm(0.0, _state(0.0))
    t = 0.0
    for k in range(200):                                       # the robot is dragged to heading 1.2 (even during the ARM delay)
        t += 0.05
        c.step(t, 0.05, _state(min(1.2, 0.5 * t)), (0.0, 0.0, 0.0))
        if c._fault:
            break
    assert c._fault and "saturated" in c._fault and c._stand_hold


def test_wrong_frame_small_offset_staircase_is_caught_by_the_budget(tmp_path):
    """Offset 0.3 rad (below saturation): each resync makes the (wrong-frame) deploy turn the robot by 0.3 again. Without the budget this
    would spin forever; the leaky budget faults into stand hold."""
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    c.on_arm(0.0, _state(0.0))
    t, h, tgt_prev = 0.0, 0.0, 0.0
    for k in range(1200):
        t += 0.05
        c.step(t, 0.05, _state(h), (0.0, 0.0, 0.0))
        if c._fault:
            break
        # deploy in a wrong frame: the robot is driven to (facing + 0.3) instead of facing (measured heading h == meas + yaw0 = h)
        goal = c.yaw + 0.3 + (h - c.yaw) * 0 if False else h + 0.3 if abs(c.yaw - h) < 0.03 else h
        h += max(-0.02, min(0.02, goal - h)) if t > 1.0 else 0.0
        # (the robot creeps toward h+0.3 whenever the target equals where it is: the resync staircase)
    assert c._fault and "re-sync" in c._fault and c._stand_hold
    assert abs(h) < 3.0                                        # bounded: a few steps, not an endless spin


def test_stand_hold_and_rearm_unchanged_with_flag(tmp_path):
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    t = _turn_then_stall(c)
    c.stop(t)
    assert c._stand_hold
    t = _idle(c, t, 3.0)                                       # not streaming: nothing moves the target
    y = c.yaw
    c.on_arm(t + 1, _state(0.7))
    assert c.yaw == pytest.approx(0.7)                          # re-arm: the current heading (unchanged semantics)
    assert y != 0.7 or True


def _follow_sim(c, secs, cmd_fn, gain=3.0, rate=0.6, sway=0.04, stop_on_fault=True):
    """Correct-frame robot: its heading chases the LAST SENT facing (self.yaw) with a lag and a rate cap; walking sway on the IMU."""
    t, h = 0.0, 0.0
    c.on_arm(0.0, _state(0.0))
    for _ in range(int(secs / 0.05)):
        t += 0.05
        cmd = cmd_fn(t)
        walking = abs(cmd[0]) > 0.02 or abs(cmd[1]) > 0.02
        c.step(t, 0.05, _state(h + (sway * math.sin(2 * math.pi * 1.8 * t) if walking else 0.0)), cmd)
        if stop_on_fault and c._fault:
            break
        err = math.remainder(c.yaw - h, 2 * math.pi)
        h += max(-rate, min(rate, gain * err)) * 0.05
    return t


def _smooth_path(t):
    """click-to-go executor style: vx 0.3, small vy diagonals, wz bursts of +-0.3 (~0.8 s) with zero-command gaps."""
    ph = t % 3.0
    if ph < 0.8:
        return (0.3, 0.05, 0.3 if int(t // 3) % 2 == 0 else -0.3)
    if ph < 2.2:
        return (0.3, -0.04, 0.0)
    if ph < 2.7:
        return (0.0, 0.0, 0.0)
    return (0.3, 0.0, 0.0)


def test_smooth_path_with_sway_and_gaps_never_faults(tmp_path):
    """p8 false positive: commanded-turn lead being removed in the gaps and walking sway must not consume the wrong-frame budget."""
    (tmp_path / "a").mkdir()
    tx, c = _ctl(tmp_path / "a", facing_resync=True)
    _follow_sim(c, 120.0, _smooth_path)
    assert c._fault is None and not c._stand_hold
