"""Real-robot day 1 (2026-11-27): loop rate scheduling, heartbeat refusals, heartbeat gaps, the turn-time 'blocked' from self-hits."""
from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.g1_layout import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINTS
from humanoid_arc_bme.onboard.manipulation import grasp_search as GS
from humanoid_arc_bme.onboard.runtime.operator_runtime import RuntimeConfig
from humanoid_arc_bme.onboard.sensors.self_model import arm_points
from tests.onboard.test_operator import armed_sup
from tests.onboard.test_operator_runtime import Clock, arm, make, release_once, run


def test_absolute_deadlines_keep_50_hz_when_sleep_overshoots(tmp_path):
    rt, clock, _ = make(tmp_path)
    real = clock.sleep

    def late(s):                                                  # the OS wakes us 1.5 ms late every time (Orin under load)
        real(s + 0.0015)
    rt.sleep = late
    t0 = clock.t
    n0 = len(rt._tick_times)
    rt.run(2.0)
    ticks = len(rt._tick_times) - n0
    assert 98 <= ticks <= 101, ticks                               # 50 Hz average; the old loop gave 2 / 0.0215 = 93


def test_min_loop_hz_threshold_is_configurable_and_reported(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    st = rt.status()
    assert st["loop_hz_min"] == 30.0 and "heartbeat_max_gap_ms" in st and st["deadman_timeout_s"] == pytest.approx(0.3)
    rt.cfg = RuntimeConfig(min_loop_hz=55.0)
    lr = [c for c in rt.preflight() if c.name == "loop_rate"][0]
    assert lr.status == "fail" and "need >= 55" in lr.detail


def test_a_slow_tick_does_not_refuse_a_heartbeat(tmp_path):
    import threading
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    rt.lock.acquire()                                             # a 150 ms tick holds the lock (old timeout: 100 ms -> 503)
    threading.Timer(0.15, rt.lock.release).start()
    r = rt.heartbeat({"mode": "teleop", "held": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
    assert r["state"] == "armed"


def test_heartbeat_gaps_on_the_server_clock():
    s, _ = armed_sup(0.0)
    for t in (0.1, 0.2, 0.45, 0.55):
        s.heartbeat(t, (0.0, 0.0, 0.0))
    assert s.heartbeat_max_gap(0.6) == pytest.approx(0.25)
    assert s.heartbeat_max_gap(20.0) == 0.0                       # outside the 10 s window


def _turning_arms():
    j = {n: 0.0 for n in WAIST_JOINTS + LEFT_ARM_JOINTS}
    for n, v in zip(RIGHT_ARM_JOINTS, GS.SONIC_ARM_DEFAULT):
        j[n] = v
    for n, v in zip(LEFT_ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)):
        j[n] = v
    j["right_shoulder_pitch_joint"], j["right_elbow_joint"] = -0.6, 0.9   # an arm swung forward (SONIC swings them while turning)
    return j


def test_inverted_lidar_self_hits_of_a_forward_arm_land_in_the_guard_corridor():
    """Synthetic: the robot's LidarDistance corridor (|y| <= 0.35, 0.4 <= x <= 3, 0.15 <= z <= 1.3, min_hits 3) with the hand forward:
    the hand points fall inside it at < the 0.5 m d_margin, so ObstacleStage reports 'blocked' (scale 0) although nothing is there.
    The arm skeleton mask (sensors/self_model.arm_points + lidar.self_points_keep) removes them."""
    from humanoid_arc_bme.onboard.pipeline.perception.lidar import self_points_keep
    pts = arm_points(_turning_arms(), 0.78)
    hand = pts[np.argmax(pts[:, 0])]
    rng = np.random.default_rng(0)
    cloud = hand + rng.normal(0, 0.01, (30, 3))                    # lidar returns on the hand
    band = (cloud[:, 2] >= 0.15) & (cloud[:, 2] <= 1.3) & (np.abs(cloud[:, 1]) <= 0.35) & (cloud[:, 0] >= 0.4) & (cloud[:, 0] <= 3.0)
    assert band.sum() >= 3 and np.sort(cloud[band, 0])[2] < 0.5     # a 'reading' inside the 0.5 m margin: blocked
    kept = cloud[self_points_keep(cloud, pts, 0.10)]
    assert len(kept) == 0                                          # with the arm mask: nothing left


# ------------------------------------------------------------------------------------------------------------------- deadman_action
def _inhibit_rt(tmp_path):
    from humanoid_arc_bme.onboard.runtime import groot_controller as G
    from humanoid_arc_bme.onboard.api.safety import load_limits
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    tx = G.FakeTransport()
    holder = {}
    rt, clock, _ = make(tmp_path, controllers={"groot": lambda: G.GrootPlannerController(
        tx, enabled=True, threaded=False, clock=lambda: clock.t, limits=load_limits(CONFIG_DIR / "g1_limits.yaml"))})
    rt.cfg = RuntimeConfig(deadman_action="inhibit")
    rt.sup.deadman_action = "inhibit"
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    return rt, clock, tx


def test_heartbeat_loss_while_moving_inhibits_brakes_and_stays_armed(tmp_path):
    from humanoid_arc_bme.onboard.runtime import groot_controller as G
    rt, clock, tx = _inhibit_rt(tmp_path)
    run(rt, clock, 1.0, hb=(0.2, 0.0, 0.0), held=True)
    assert rt.last_cmd[0] > 0.1
    n = len(tx.sent)
    run(rt, clock, 1.0, hb=None)                                   # the browser goes quiet while the robot walks
    assert rt.sup.armed and rt.sup.inhibited and rt.last_cmd == (0.0, 0.0, 0.0)
    after = [G.decode_message(m) for m in tx.sent[n:]]
    idle_at = next(i for i, (k, f) in enumerate(after) if k == "planner" and f["mode"] == G.MODE_IDLE)
    assert all(f["mode"] == G.MODE_IDLE for k, f in after[idle_at:] if k == "planner")
    st = rt.status()
    assert st["supervisor"]["inhibited"] and "NO HEARTBEAT" in st["supervisor"]["inhibit_message"]
    assert any(e.get("event") == "heartbeat_lost" for e in rt._events)
    # a LATE heartbeat with held=true must not start motion; a released one first, then a press
    run(rt, clock, 0.5, hb=(0.2, 0.0, 0.0), held=True)
    assert rt.last_cmd == (0.0, 0.0, 0.0) and not rt.sup.inhibited and any(e.get("event") == "heartbeat_back" for e in rt._events)
    run(rt, clock, 0.2, hb=(0.0, 0.0, 0.0), held=False)
    run(rt, clock, 0.5, hb=(0.2, 0.0, 0.0), held=True)
    assert rt.last_cmd[0] > 0.0


def test_heartbeat_loss_while_standing_does_not_disarm_but_stop_and_tilt_still_do(tmp_path):
    rt, clock, tx = _inhibit_rt(tmp_path)
    run(rt, clock, 2.0, hb=None)
    assert rt.sup.armed and rt.sup.inhibited
    rt._tilt = lambda: 25.0
    run(rt, clock, 0.1, hb=None)
    assert not rt.sup.armed and rt.sup.reason == "tilt_limit"      # the tilt trip still disarms
    rt2, clock2, _ = _inhibit_rt(tmp_path / "b")
    run(rt2, clock2, 1.0, hb=None)
    rt2.stop("test")
    assert not rt2.sup.armed and rt2.sup.stop_latched


def test_default_deadman_action_is_disarm_and_the_day1_config_inhibits(tmp_path):
    import yaml
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    run(rt, clock, 1.0, hb=None)
    assert not rt.sup.armed and rt.sup.reason == "deadman_timeout"   # code default unchanged
    rc = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    assert rc["deadman_action"] == "inhibit" and RuntimeConfig.from_dict(rc).deadman_action == "inhibit"
    with pytest.raises(ValueError):
        RuntimeConfig.from_dict({"deadman_action": "panic"})
