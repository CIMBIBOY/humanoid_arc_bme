"""Package safety review 2026-11-27: HIGH-2 obstacle memory, MEDIUM-1 heartbeat seq, MEDIUM-3 pure-turn clearance, MEDIUM-5 bad limits."""
from __future__ import annotations

import dataclasses
import math
import shutil

import pytest
import yaml

from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from tests.onboard.test_operator_runtime import arm, make, release_once, run


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_low_obstacle_that_drops_out_of_view_up_close_is_remembered():
    """A 0.4 m box: seen from 0.66 m, invisible below ~0.6 m (inverted lidar). Without memory the stage reads 'clear' and walks into it."""
    clk = Clock()
    x = {"d": 0.75}
    src = lambda d: x["d"] if d > 0 else math.inf                          # the rear is clear
    st = ObstacleStage(src, a_stop=0.3, d_margin=0.5, clock=clk)
    old = ObstacleStage(src, a_stop=0.3, d_margin=0.5, memory_s=0.0, clock=clk)
    dist = 0.75
    outs = []
    for k in range(60):
        x["d"] = dist if dist >= 0.7 else math.inf            # the box vanishes from view below 0.7 m
        r = st.apply((0.3, 0.0, 0.0))
        outs.append(r)
        if r.cmd[0] >= 0.3 - 1e-9:                                         # SONIC walks only at >= 0.3 (dead band: IDLE below)
            dist -= r.cmd[0] * 0.05
        clk.t += 0.05
    assert outs[-1].cmd[0] < 0.3 and dist > 0.6 and x["d"] == math.inf      # stands (IDLE) before the box, from memory
    assert old.apply((0.3, 0.0, 0.0)).reason == "clear"                    # the old stage: 'clear' at full speed
    clk.t += 1.0
    for _ in range(20):                                                    # backing away 0.4 m (at a walkable speed) forgets it
        st.apply((-0.3, 0.0, 0.0))
        clk.t += 0.1
    x["d"] = math.inf
    assert st.apply((0.3, 0.0, 0.0)).reason == "clear"


def test_memory_expires_after_its_hold_and_a_farther_reading_never_replaces_it():
    clk = Clock()
    x = {"d": 0.7}
    st = ObstacleStage(lambda d: x["d"], memory_s=2.0, clock=clk)
    st.apply((0.0, 0.0, 0.0))
    st.apply((0.01, 0.0, 0.0))
    x["d"] = 2.5                                                           # a wall far behind it: the low box is still remembered
    assert st.apply((0.3, 0.0, 0.0)).distance == pytest.approx(0.7, abs=0.01)
    st.apply((0.0, 0.0, 0.0))                                              # stands
    clk.t += 2.5
    assert st.apply((0.3, 0.0, 0.0)).distance < 0.75                        # P4: standing still never expires it


def test_pure_turn_near_a_wall_is_blocked():
    assert ObstacleStage(lambda d: 0.3).apply((0.0, 0.0, 0.4)).cmd == (0.0, 0.0, 0.0)
    assert ObstacleStage(lambda d: 0.3 if d < 0 else math.inf).apply((0.0, 0.0, 0.4)).cmd == (0.0, 0.0, 0.4)   # P4: behind does not block
    assert ObstacleStage(lambda d: 0.5).apply((0.0, 0.0, 0.4)).cmd == (0.0, 0.0, 0.4)


def test_reordered_older_heartbeat_never_moves_the_robot(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    hb = lambda seq, held, vx: rt.heartbeat({"mode": "teleop", "held": held, "vx": vx, "vy": 0.0, "wz": 0.0, "seq": seq}, client="local")
    hb(1, False, 0.0)
    hb(2, True, 0.15)
    assert rt.sup.target[0] == pytest.approx(0.15)
    hb(3, False, 0.0)                                                      # release
    r = hb(2, True, 0.15)                                                  # the older press arrives late
    assert r.get("stale_seq") and rt.sup.target == (0.0, 0.0, 0.0)
    hb(4, True, 0.15)
    assert rt.sup.target[0] == pytest.approx(0.15)
    hb(3, False, 0.0)                                                      # a late release still zeroes (safe direction)
    assert rt.sup.target == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        hb(-1, False, 0.0)


def test_old_client_without_seq_still_works_and_is_logged(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 0.5)
    assert any(e.get("event") == "heartbeat_without_seq" for e in rt._events)


def test_bad_limits_file_stops_serve_groot_at_start(tmp_path):
    from humanoid_arc_bme.onboard.runtime.cli import build_operator
    from tests.onboard.test_web import Args
    cfg = tmp_path / "cfg"
    shutil.copytree(CONFIG_DIR, cfg)
    d = yaml.safe_load((cfg / "g1_limits.yaml").read_text())
    d["base_vel_max"]["vx"] = 3.0
    d["operator"]["vx_max"] = 3.0
    (cfg / "g1_limits.yaml").write_text(yaml.safe_dump(d))
    a = Args(tmp_path)
    a.groot, a.config_dir = True, str(cfg)
    with pytest.raises(SystemExit, match="refused to start"):
        build_operator(a)


def test_groot_serve_has_no_vendor_controller(tmp_path):
    from humanoid_arc_bme.onboard.runtime.cli import build_operator
    from tests.onboard.test_web import Args
    a = Args(tmp_path)
    a.groot = True
    rt, app, _ = build_operator(a)
    try:
        assert "vendor" not in rt.controller_names() and rt.controller_name == "groot"
    finally:
        rt.close()


def test_restarted_client_seq_reset_and_status_keys(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)
    hb = lambda seq, held=False: rt.heartbeat({"mode": "teleop", "held": held, "vx": 0.0, "vy": 0.0, "wz": 0.0, "seq": seq}, client="local")
    hb(1_800_000_000_000)
    assert rt.status()["heartbeat_seq"] == 1_800_000_000_000
    r = hb(1_799_999_000_000)                                              # the page was reloaded with an OLDER base: disarmed -> new session
    assert not r.get("stale_seq") and any(e.get("event") == "heartbeat_seq_reset" for e in rt._events)
    assert rt.status()["heartbeat_seq"] == 1_799_999_000_000
    assert hb(1_799_999_000_000 - 10).get("stale_seq")


def test_heartbeat_without_seq_still_feeds_the_deadman(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 1.2)                                                    # the test helper sends heartbeats without seq
    assert arm(rt)[0]
    release_once(rt, clock)
    run(rt, clock, 1.0)
    assert rt.sup.armed


def test_controller_status_reports_start_control():
    from humanoid_arc_bme.onboard.runtime import groot_controller as G
    assert G.GrootPlannerController(G.FakeTransport(), threaded=False, start_control=True).status()["start_control"] is True
    assert G.GrootPlannerController(G.FakeTransport(), threaded=False).status()["start_control"] is False


# ------------------------------------------------------------------------------------------------------------------- review P4 HIGH-A
def _seen_then_vanished(clk):
    x = {"d": 0.6}
    st = ObstacleStage(lambda d: x["d"], a_stop=0.3, d_margin=0.5, clock=clk)
    st.apply((0.0, 0.0, 0.0))
    x["d"] = math.inf
    return st


def test_memory_not_released_by_s_below_the_dead_band():
    clk = Clock()
    st = _seen_then_vanished(clk)
    for _ in range(31):                                                    # S held 3.1 s at -0.1 (SONIC: IDLE, the robot stands)
        st.apply((-0.1, 0.0, 0.0))
        clk.t += 0.1
    assert st.apply((0.5, 0.0, 0.0)).reason in ("blocked", "capped") and st.last.cmd[0] < 0.3


def test_memory_not_released_by_waiting():
    clk = Clock()
    st = _seen_then_vanished(clk)
    clk.t += 5.1
    assert st.apply((0.5, 0.0, 0.0)).cmd[0] < 0.3


def test_memory_not_released_by_a_and_then_d():
    clk = Clock()
    st = _seen_then_vanished(clk)
    for wz in (0.4, -0.4):
        for _ in range(10):
            st.apply((0.0, 0.0, wz))
            clk.t += 0.1
    assert st.apply((0.5, 0.0, 0.0)).cmd[0] < 0.3


def test_diagonal_travel_is_counted_in_full():
    clk = Clock()
    x = {"d": 0.9}
    st = ObstacleStage(lambda d: x["d"], clock=clk, a_stop=0.3, d_margin=0.5)
    st.apply((0.0, 0.0, 0.0))
    x["d"] = math.inf
    walked = 0.0
    for _ in range(10):                                                    # diagonal travel (counted only while SONIC can walk it)
        r = st.apply((0.25, 0.25, 0.0))
        sp = math.hypot(r.cmd[0], r.cmd[1])
        walked += sp * 0.1 if sp > 0.02 else 0.0                          # P6 MEDIUM-2: travel TOWARD it counts at any speed
        clk.t += 0.1
    assert walked > 0.2 and st.apply((0.1, 0.0, 0.0)).distance == pytest.approx(0.9 - walked, abs=0.02)   # hypot, not vx only


# ------------------------------------------------------------------------------------------------------------------- sim P4 d4 deadlock
def test_d4_vanished_obstacle_memory_no_longer_deadlocks():
    """Sim P4 d4: the obstacle removed (reading inf, floor visible): the operator could do nothing until serve restarted. P6 HIGH-2: the
    slow turn is kept for a memory OUTSIDE the hands' reach (0.65 m), and the release needs the MEASURED turn to clear the corridor."""
    clk = Clock()
    x = {"d": 0.6}
    st = ObstacleStage(lambda d: x["d"] if d > 0 else math.inf, clock=clk, measured_yaw=0.0)
    st.apply((0.0, 0.0, 0.0))
    x["d"] = math.inf
    clk.t += 10.0
    assert st.apply((0.4, 0.0, 0.0)).cmd[0] < 0.3                       # walking into the remembered box: still held back (HIGH-A)
    r = st.apply((0.0, 0.0, 0.4))
    assert r.reason == "clear" and r.cmd == (0.0, 0.0, 0.4)              # 0.6 m is outside the turn clearance: the turn passes
    yaw = 0.0
    while yaw < 0.83:                                                    # the robot really turns (IMU): 0.6 * sin(0.83) = 0.443 < 0.45
        r = st.apply((0.0, 0.0, 0.4))
        clk.t += 0.1
        yaw += r.cmd[2] * 0.1
        st.measured_yaw = yaw
    assert st._mem                                                       # not yet out of the corridor
    for _ in range(3):
        st.apply((0.0, 0.0, 0.4))
        clk.t += 0.1
        yaw += 0.025
        st.measured_yaw = yaw
    assert not st._mem and st.apply((0.4, 0.0, 0.0)).reason == "clear"   # 0.6 * sin(0.9) > 0.45: out of the corridor


def test_d4_turn_stays_blocked_when_the_current_reading_is_close_or_unobserved():
    clk = Clock()
    assert ObstacleStage(lambda d: 0.3, clock=clk).apply((0.0, 0.0, 0.4)).cmd == (0.0, 0.0, 0.0)   # really there: no turn
    x = {"d": 0.3}
    st = ObstacleStage(lambda d: x["d"], clock=clk)
    st.apply((0.0, 0.0, 0.4))
    x["d"] = None                                                        # unobserved now: no reading -> zero
    assert st.apply((0.0, 0.0, 0.4)).cmd == (0.0, 0.0, 0.0)


def test_operator_clear_memory_needs_the_typed_confirmation_and_is_logged(tmp_path):
    rt, clock, _ = make(tmp_path)
    run(rt, clock, 0.2)
    rt.obstacle = ObstacleStage(lambda d: 0.3, clock=Clock())
    rt.obstacle.apply((0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        rt.clear_obstacle_memory("yes")
    r = rt.clear_obstacle_memory("CLEAR MEMORY")
    assert r["cleared"] and r["held"] and any(e.get("event") == "obstacle_memory_cleared" for e in rt._events)
    assert rt.obstacle._mem == {}


# ------------------------------------------------------------------------------------------------------------------- review P6
def _p6_seen(d0, yaw=0.0, **kw):
    t = [0.0]
    x = {"v": d0}
    kw.setdefault("memory_release_s", 0.0)       # these tests pin the measured-turn / travel rules: the far-reading release (2026-11-28) is off here
    st = ObstacleStage(lambda d: x["v"] if d == 1 else math.inf, clock=lambda: t[0], measured_yaw=yaw, **kw)

    def run(cmd, secs, dt=0.02, yaw_rate=0.0):
        r = None
        for _ in range(int(round(secs / dt))):
            t[0] += dt
            if yaw_rate and st.measured_yaw is not None:
                st.measured_yaw += yaw_rate * dt
            r = st.apply(cmd)
        return r
    run((0.0, 0.0, 0.0), 0.2)
    x["v"] = math.inf                                                     # the low box / the post inside min_range is now invisible
    return st, run


def test_p6_high2_review_probe_close_memory_no_slow_turn_and_no_release_by_command():
    st, run = _p6_seen(0.32, turn_memory_close_s=0.0)       # the OLD rule (2026-11-28: the bounded close slow turn is on by default, see test_command_shaping)
    assert run((0.5, 0.0, 0.0), 0.2).reason == "blocked"
    r = run((0.0, 0.0, 0.4), 0.1)
    assert r.reason == "blocked" and r.cmd == (0.0, 0.0, 0.0)            # 0.32 < 0.40: the hands could hit it - no slow turn
    assert "CLEAR MEMORY" in r.warning and "back away" in r.warning      # the status says how to get out
    run((0.0, 0.0, 0.4), 3.3)                                             # the review probe: A held 3.3 s
    assert st._mem and run((0.5, 0.0, 0.0), 0.1).cmd[0] == 0.0           # never released by holding a key


def test_p6_high2_release_needs_the_measured_turn_out_of_the_corridor():
    st, run = _p6_seen(0.65)
    run((0.0, 0.0, 0.4), 4.0)                                             # commanded 1.0 rad but the robot does NOT turn (gantry, snag)
    assert st._mem and run((0.5, 0.0, 0.0), 0.1).cmd[0] < 0.3
    st2, run2 = _p6_seen(0.32)
    st2.measured_yaw = 0.0
    run2((0.0, 0.0, 0.0), 0.5, yaw_rate=1.64)                             # measured 0.82 rad (pushed by hand): point at (0.22, 0.23)
    assert st2._mem                                                       # still in the 0.35 m corridor: kept
    run2((0.0, 0.0, 0.0), 0.5, yaw_rate=1.6)                              # past pi/2: beside the robot
    assert not st2._mem
    st3, run3 = _p6_seen(0.65, yaw=None)                                  # no IMU heading: never released by turning (fail closed)
    run3((0.0, 0.0, 0.4), 20.0)
    assert st3._mem


def test_p6_medium2_review_probe_creep_below_the_dead_band_shrinks_the_memory():
    st, run = _p6_seen(0.62)
    r = run((0.2, 0.0, 0.0), 10.0)                                        # 0.2 m/s held 10 s (walk_hysteresis: SONIC may walk it)
    assert r.cmd[0] < 0.03 and r.distance < 0.52                          # the creep shrank the memory to the stop distance: stopped
    assert ObstacleStage(memory_s=0.0, distance=lambda d: math.inf).apply((0.2, 0.0, 0.0)).cmd[0] == 0.2   # (before: 0.2 passed for 10 s)
    st2, run2 = _p6_seen(0.62)
    run2((-0.1, 0.0, 0.0), 5.0)                                           # S below the dead band: no release by "backing away"
    assert st2._mem


def test_p6_turn_memory_slow_turn_kept_between_040_and_the_clearance():
    st, run = _p6_seen(0.42)
    r = run((0.0, 0.0, 0.4), 0.1)
    assert r.reason == "turn_memory" and r.cmd == (0.0, 0.0, 0.25)       # outside the hands' reach: the slow turn (d4) still works
