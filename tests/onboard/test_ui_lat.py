"""UI-LAT (2026-11-27): release = brake (IDLE at once), operator start accel, teleop slow-walk floor, day-1 limits file, rate limit."""
from __future__ import annotations

import math

import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from humanoid_arc_bme.onboard.runtime import groot_controller as G
from humanoid_arc_bme.onboard.runtime.operator import load_operator_limits
from humanoid_arc_bme.onboard.runtime.operator_runtime import RuntimeConfig
from tests.onboard.test_operator import armed_sup, feed
from tests.onboard.test_operator_runtime import arm, make, release_once, run


def test_release_brakes_the_ramp_at_once():
    s, log = armed_sup(0.0)
    feed(s, 0.0, 0.3, target=(0.0, 0.0, 0.0))
    s.heartbeat(0.31, (0.0, 0.0, 0.0), held=False)                    # neutral first
    s.heartbeat(0.4, (0.2, 0.0, 0.0), held=True)
    for _ in range(20):
        s.command(0.02)
    assert s.ramp.value[0] > 0.1
    s.heartbeat(0.5, (0.2, 0.0, 0.0), held=False)                    # let go
    assert s.braked and s.ramp.value == (0.0, 0.0, 0.0) and s.command(0.02) == (0.0, 0.0, 0.0)


def _groot_rt(tmp_path, min_walk=0.3):
    tx = G.FakeTransport()
    rt, clock, _ = make(tmp_path, controllers={"groot": lambda: G.GrootPlannerController(
        tx, enabled=True, threaded=False, clock=lambda: clock.t, limits=load_limits(CONFIG_DIR / "g1_limits_day1.yaml"),
        min_walk_speed=min_walk)})
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    return rt, clock, tx


def test_release_sends_idle_immediately_and_small_commands_are_a_dead_band(tmp_path):
    rt, clock, tx = _groot_rt(tmp_path)
    run(rt, clock, 1.0, hb=(0.2, 0.0, 0.0), held=True)               # below min_walk_speed 0.3: IDLE, never raised (dead band)
    assert all(f["mode"] == G.MODE_IDLE for k, f in tx.decoded() if k == "planner")
    rt, clock, tx = _groot_rt(tmp_path / "b", min_walk=0.15)        # (this runtime's operator cap is 0.2 m/s)
    run(rt, clock, 2.5, hb=(0.2, 0.0, 0.0), held=True)               # calmer commands (on by default): an increase waits up to 1 s
    moving = [f for k, f in tx.decoded() if k == "planner" and f["mode"] != G.MODE_IDLE]
    assert moving and moving[-1]["mode"] == 1 and moving[-1]["speed"] == pytest.approx(0.2, abs=1e-6)   # sent as is
    n = len(tx.sent)
    rt.heartbeat({"mode": "teleop", "held": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
    after = [G.decode_message(m) for m in tx.sent[n:]]
    assert after and after[0][1]["mode"] == G.MODE_IDLE                # IDLE sent inside the heartbeat call, not at the next tick


def test_below_min_walk_speed_is_idle_and_above_is_sent_as_is():
    """Mirrors the robot branch (f3ea931) tests/onboard/test_groot_start_config.py."""
    import struct

    def msg(cmd):
        c = G.GrootPlannerController(G.FakeTransport(), enabled=True, walk_mode=1, min_walk_speed=0.3, threaded=False)
        c._cmd = cmd
        return c._planner_msg()
    low, high = msg((0.2, 0.0, 0.0)), msg((0.5, 0.0, 0.0))
    assert low != high and len(low) == len(high)
    assert struct.pack("<f", 0.5) in high and struct.pack("<f", 0.3) not in high
    assert struct.pack("<i", 0) in low and struct.pack("<i", 1) in high


def test_robot_runtime_sets_the_dead_band():
    import yaml
    rc = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    assert rc["groot"]["min_walk_speed"] == 0.3 and rc["groot"]["walk_mode"] == 1 and "teleop_min_walk_mps" not in rc


@pytest.mark.parametrize("name", ["g1_limits.yaml", "g1_limits_firstwalk.yaml", "g1_limits_day1.yaml"])
def test_operator_start_accel(name):
    lim = load_limits(CONFIG_DIR / name)
    op = load_operator_limits(CONFIG_DIR / name, lim.base_vel_max)
    assert (op.ax, op.ay, op.awz) == (1.5, 1.5, 3.0) and op.stop_factor >= 3.0


def test_day1_limits_file():
    lim = load_limits(CONFIG_DIR / "g1_limits_day1.yaml")
    op = load_operator_limits(CONFIG_DIR / "g1_limits_day1.yaml", lim.base_vel_max)
    assert lim.validated_on_robot is False and lim.base_vel_max[0] == 0.5 and lim.base_vel_max[2] == 0.5
    assert op.vx_max == 0.5 and op.vx_min == 0.0 and op.vy_max == 0.0 and op.wz_max == 0.5 and op.deadman_timeout_s == 0.3
    G.GrootPlannerController(G.FakeTransport(), threaded=False, limits=lim, walk_mode=1)        # accepted: 0.5 <= 0.8
    with pytest.raises(ValueError):
        G.GrootPlannerController(G.FakeTransport(), threaded=False, limits=lim, walk_mode=2)    # refused: WALK would not move


def test_rate_limit_headroom():
    from humanoid_arc_bme.onboard.runtime.web import server
    assert server.RATE_PER_S >= 40
