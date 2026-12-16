"""2026-11-28 SONIC command audit: five command-shaping fixes.

1 walk start at the walk floor (no 0.03 m/s ramp tick)   2 minimum walk hold (soft vs hard causes)   3 cap-flip debounce + the 0.3993 m
turn_memory deadlock   4 settle gate after turns   5 walk hysteresis default on.
SOFT (held): a stage cut (stopdist / ramp cap / turn_only) whose nearest reading is still above the hard floor; an executor walk -> turn toggle
below 0.8 rad of heading error; a sagging, non-zero speed request not limited by the guard.  HARD (never held): no/bad reading, a reading below
the hard floor (live or memory), STOP, HOLD / key release, deadman, permit end / zero request, disarm, tilt, arrival brake, large heading error.
"""
from __future__ import annotations

import math

import pytest
import yaml

from humanoid_arc_bme.onboard.api.safety import SafetyLayer, Watchdog, load_limits
from humanoid_arc_bme.onboard.command import Move, Route
from humanoid_arc_bme.onboard.nav.obstacle_stage import ObstacleStage, configure
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from humanoid_arc_bme.onboard.runtime import groot_controller as G
from humanoid_arc_bme.onboard.runtime.io.fake import FakeRobotIO
from humanoid_arc_bme.onboard.runtime.operator import RateLimiter, load_operator_limits
from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime, RuntimeConfig
from humanoid_arc_bme.onboard.runtime.runlog import RunLog
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, ExecutorConfig, TaskExecutor, TaskObservation
from tests.onboard.test_gait_floor import DOOR, GLOBAL
from tests.onboard.test_operator_runtime import Clock, arm, release_once, run

INF = math.inf
TABLE = ((0.30, 0.162), (0.40, 0.196), (0.50, 0.337))       # config/obstacle_stopdist_example.yaml: d_stop(0.3) = 0.162 + 0.12 + 0.15 = 0.432


# ------------------------------------------------------------------------------------------------------------------------------ 1 walk start
def test_ramp_starts_a_walk_at_the_floor_not_at_0_03():
    r = RateLimiter((1.5, 1.5, 3.0), 3.0)
    assert r.step((0.5, 0.0, 0.0), 0.02)[0] == pytest.approx(0.03)                   # off (the old ramp from zero)
    r = RateLimiter((1.5, 1.5, 3.0), 3.0)
    r.start_floor = 0.3
    first = r.step((0.5, 0.0, 0.0), 0.02)
    assert first == (pytest.approx(0.3), 0.0, 0.0)
    assert r.step((0.5, 0.0, 0.0), 0.02)[0] == pytest.approx(0.33)                    # the ramp shapes only the speed ABOVE the start speed
    r2 = RateLimiter((1.5, 1.5, 3.0), 3.0)
    r2.start_floor = 0.3
    assert r2.step((0.2, 0.0, 0.0), 0.02)[0] == pytest.approx(0.3)                    # a request below the floor starts at the floor ...
    assert r2.step((0.2, 0.0, 0.0), 0.02)[0] == pytest.approx(0.3 - 1.5 * 3.0 * 0.02)  # ... then slows to the request (stop_factor)
    r3 = RateLimiter((1.5, 1.5, 3.0), 3.0)
    r3.start_floor = 0.3
    assert r3.step((0.0, 0.0, 0.3), 0.02) == (0.0, 0.0, pytest.approx(0.06))          # a pure turn is not floored
    r4 = RateLimiter((1.5, 1.5, 3.0), 3.0)
    r4.start_floor = 0.3
    assert r4.step((0.0, 0.0, 0.0), 0.02) == (0.0, 0.0, 0.0)
    r5 = RateLimiter((1.5, 1.5, 3.0), 3.0)
    r5.start_floor = 0.3
    out = r5.step((0.4, 0.3, 0.0), 0.02)                                              # direction kept (3-4-5): speed 0.3 along (0.8, 0.6)
    assert out[0] == pytest.approx(0.24) and out[1] == pytest.approx(0.18)


def _rt(tmp_path, dist, hold_s=1.5, start_floor=0.3, deadman="disarm", memory_s=0.0, **stage_kw):
    """Operator runtime + GR00T controller (hysteresis 0.3 / 0.1, hold 1.5 s) + a stopdist stage with the shaping on; day-1 limits (vx 0.5)."""
    clock = Clock()
    path = CONFIG_DIR / "g1_limits_day1.yaml"
    lim = load_limits(path)
    op = load_operator_limits(path, lim.base_vel_max)
    tx = G.FakeTransport()
    rt = OperatorRuntime(FakeRobotIO(clock), {"groot": lambda: G.GrootPlannerController(
        tx, enabled=True, threaded=False, clock=clock, limits=lim, min_walk_speed=0.3,
        walk_hysteresis={"enabled": True, "start_speed": 0.3, "continue_speed": 0.1, "hold_s": hold_s})},
        op, SafetyLayer(lim, Watchdog(0.1)), RunLog(tmp_path / "run", wall=lambda: 1.8e9 + clock.t), cfg=RuntimeConfig(deadman_action=deadman),
        clock=clock, wall=lambda: 1.8e9 + clock.t, sleep=clock.sleep, disk_free=lambda p: 100e9)
    rt.obstacle = ObstacleStage(lambda d: dist["d"], mode="stopdist", stop_table=TABLE, memory_s=memory_s, clock=clock, cap_flip_ticks=3,
                                cap_flip_s=0.15, walk_hold_s=hold_s, **stage_kw)
    rt.sup.ramp.start_floor = start_floor
    run(rt, clock, 1.2)
    assert arm(rt)[0]
    release_once(rt, clock)
    return rt, clock, tx


def _planner(tx, n0=0):
    return [f for k, f in (G.decode_message(m) for m in tx.sent[n0:]) if k == "planner"]


def test_walk_start_sends_no_message_below_the_floor(tmp_path):
    dist = {"d": INF}
    rt, clock, tx = _rt(tmp_path, dist)
    n0 = len(tx.sent)
    run(rt, clock, 1.0, hb=(0.5, 0.0, 0.0), held=True)
    walk = [f for f in _planner(tx, n0) if f["mode"] != G.MODE_IDLE]
    assert walk and walk[0]["speed"] == pytest.approx(0.3, abs=1e-6)              # the first walk message is 0.3, not 0.03 / 0.09 / 0.24
    assert all(f["speed"] >= 0.3 - 1e-6 for f in walk)
    assert all(f["mode"] == G.MODE_IDLE or f["speed"] >= 0.1 for f in _planner(tx, n0))      # nothing under the mode-1 minimum is ever sent


# ------------------------------------------------------------------------------------------------------------------------------ 5 hysteresis
def _modes(seq, clock=None, **kw):
    t = [0.0]
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, walk_mode=1, min_walk_speed=0.3, clock=lambda: t[0], **kw)
    out = []
    for v, dt in seq:
        t[0] += dt
        c._cmd = (v, 0.0, 0.0)
        f = G.decode_message(c._planner_msg())[1]
        out.append((f["mode"], round(float(f["speed"]), 3)))
    return out


def test_hysteresis_is_on_in_the_shipped_config_and_start_continue_are_both_0_3():
    wh = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())["groot"]["walk_hysteresis"]
    assert wh["enabled"] is True and wh["start_speed"] == 0.3 and wh["continue_speed"] == 0.3 and wh["hold_s"] == 1.5
    g = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())["groot"]
    assert g["walk_start_floor"] is True and g["min_walk_speed"] == 0.3


def test_min_walk_hold_keeps_a_sagging_nonzero_request_walking_but_never_zero_or_a_guard_limited_one():
    wh = {"enabled": True, "start_speed": 0.3, "continue_speed": 0.1, "hold_s": 1.5}
    m = _modes([(0.3, 0.02), (0.05, 0.5), (0.05, 0.5), (0.05, 0.6)], walk_hysteresis=wh)
    assert m[0][0] == 1 and m[1] == (1, 0.1) and m[2] == (1, 0.1) and m[3][0] == 0     # held at continue_speed for 1.5 s, then IDLE
    m = _modes([(0.3, 0.02), (0.0, 0.1)], walk_hysteresis=wh)
    assert m[1][0] == 0                                                                  # ZERO (STOP / release / brake / arrival) is never held
    t = [0.0]
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, walk_mode=1, clock=lambda: t[0], walk_hysteresis=wh)
    c._cmd = (0.3, 0.0, 0.0)
    c._planner_msg()
    c.guard_limited = True                                                               # the obstacle stage limited it: not raised
    c._cmd = (0.05, 0.0, 0.0)
    assert G.decode_message(c._planner_msg())[1]["mode"] == 0
    off = _modes([(0.3, 0.02), (0.05, 0.1)], walk_hysteresis={**wh, "hold_s": 0.0})
    assert off[1][0] == 0                                                                # hold_s 0 = off


# ------------------------------------------------------------------------------------------------------------------------------ 2 + 3 stage
def _stage(src, clock, **kw):
    kw.setdefault("memory_s", 0.0)
    return ObstacleStage(lambda d: src["d"] if d > 0 else INF, mode="stopdist", stop_table=TABLE, clock=clock, cap_flip_ticks=3, cap_flip_s=0.15,
                         walk_hold_s=1.5, **kw)


class T:
    t = 100.0

    def __call__(self):
        return self.t


_KEEP = object()


def _walk(st, clk, src, secs, cmd=(0.3, 0.0, 0.0), dt=0.02, d=_KEEP):
    if d is not _KEEP:
        src["d"] = d
    r = None
    for _ in range(int(round(secs / dt))):
        clk.t += dt
        r = st.apply(cmd)
    return r


def test_audit_case_0_4285_does_not_flip_idle_during_the_first_1_5_s_but_cuts_after():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    r = _walk(st, clk, src, 0.2)
    assert r.cmd[0] == 0.3 and r.reason == "clear"
    for _ in range(40):                                                     # 0.8 s with the reading at 0.4285 (< d_stop 0.432, >= hard 0.332)
        r = _walk(st, clk, src, 0.02, d=0.4285)
        assert r.cmd[0] == pytest.approx(0.3) and r.reason == "hold" and r.held == "stopdist" and not r.hard
    r = _walk(st, clk, src, 1.0, d=0.4285)                                  # past 1.5 s from the walk start and persistent: the cut acts
    assert r.cmd == (0.0, 0.0, 0.0) and r.reason == "stopdist"


def test_hold_never_exceeds_the_request_or_the_speed_last_allowed():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    _walk(st, clk, src, 0.2)
    r = _walk(st, clk, src, 0.02, d=0.62, cmd=(0.5, 0.0, 0.0))              # the request rose to 0.5 while the cut is held: at most the 0.3 last allowed
    assert r.cmd[0] == pytest.approx(0.3) and r.cmd[0] <= 0.5
    r = _walk(st, clk, src, 0.02, d=0.4285, cmd=(0.2, 0.0, 0.0))            # a lower request is passed as is
    assert r.cmd[0] <= 0.2 + 1e-9


@pytest.mark.parametrize("hard_reading", [0.30, 0.2, 0.0, None, float("nan"), -1.0])
def test_hard_cut_acts_at_once_inside_the_hold(hard_reading):
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    _walk(st, clk, src, 0.2)
    r = _walk(st, clk, src, 0.02, d=hard_reading)                           # 0.2 s after the walk start: far inside the 1.5 s hold
    assert r.cmd == (0.0, 0.0, 0.0) and r.reason in ("stopdist", "no_reading", "bad_reading", "blocked")


def test_hard_floor_follows_the_speed_not_only_0_3_m():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    _walk(st, clk, src, 0.2, cmd=(0.5, 0.0, 0.0))
    r = _walk(st, clk, src, 0.02, d=0.62, cmd=(0.5, 0.0, 0.0))              # 0.5 m/s: brake 0.337 + reaction 0.2 + margin 0.05 = 0.587: 0.62 is soft
    assert r.reason == "hold"
    r = _walk(st, clk, src, 0.02, d=0.58, cmd=(0.5, 0.0, 0.0))              # under it: hard (a reading above 0.30 m, but the robot cannot stop in time)
    assert r.cmd == (0.0, 0.0, 0.0)


def test_no_reading_and_no_sensor_zero_translation_are_hard_not_held():
    clk = T()
    st = ObstacleStage(None, clock=clk, cap_flip_ticks=3, cap_flip_s=0.15, walk_hold_s=1.5, no_sensor_speed=0.3)
    assert st.apply((0.3, 0.0, 0.0)).cmd[0] == 0.3
    clk.t += 0.02
    assert st.apply((-0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)                # rear without a sensor: zero, at once


def test_memory_inside_the_hard_floor_is_hard_but_a_memory_above_it_is_soft():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk, memory_s=5.0)
    _walk(st, clk, src, 0.2, cmd=(0.0, 0.0, 0.0))
    _walk(st, clk, src, 0.3, d=0.37, cmd=(0.0, 0.0, 0.0))                   # remembered 0.37 m (standing), then the live reading is lost to the blind zone
    assert 1 in st._mem
    src["d"] = INF
    r = _walk(st, clk, src, 0.02, cmd=(0.3, 0.0, 0.0))
    assert r.cmd == (0.0, 0.0, 0.0)                                         # standing: stays blocked (stopdist 0.37 < 0.432)
    # walking toward a memory: the soft hold lasts only until the memory shrinks (travel counted) to the hard floor, never closer
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk, memory_s=5.0)
    _walk(st, clk, src, 0.4, cmd=(0.3, 0.0, 0.0))
    st._mem[1] = {"d0": 0.45, "t": clk.t, "travel": 0.0, "moved": 0.0, "yaw0": 0.0}
    src["d"] = INF
    closest, held = 9.0, 0
    for _ in range(100):
        clk.t += 0.02
        r = st.apply((0.3, 0.0, 0.0))
        held += r.reason == "hold"
        if r.cmd[0] == 0.0:
            break
        closest = min(closest, 0.45 - st._mem[1]["travel"])
    assert held > 0 and r.cmd == (0.0, 0.0, 0.0) and closest >= 0.30       # held a few ticks, then the memory's remaining distance cut it (hard)


def test_cap_flip_debounce_after_the_hold_one_tick_flicker_never_idles_and_release_needs_persistence():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    _walk(st, clk, src, 2.0)                                                # walking for 2 s: past the hold
    for k in range(10):                                                     # a 1-tick dip into the soft band every 5 ticks: never IDLE
        r = _walk(st, clk, src, 0.02, d=0.40)
        assert r.cmd[0] == pytest.approx(0.3), k
        for _ in range(4):
            assert _walk(st, clk, src, 0.02, d=2.0).cmd[0] == pytest.approx(0.3)
    r = None
    for i in range(12):                                                     # persistent: 3 ticks AND 0.15 s -> the cut (the 7th tick = 0.14 s is still held)
        r = _walk(st, clk, src, 0.02, d=0.40)
        if r.cmd[0] == 0.0:
            break
    assert 6 <= i <= 8 and r.cmd == (0.0, 0.0, 0.0)
    outs = [_walk(st, clk, src, 0.02, d=2.0).cmd[0] for _ in range(10)]     # open again: released only after persistence (3 ticks, 0.15 s)
    assert outs[0] == 0.0 and outs[1] == 0.0 and outs[6] == 0.0 and outs[-1] == pytest.approx(0.3)
    assert [o for o in outs if o == 0.0] and outs.index(pytest.approx(0.3)) >= 7


def test_hard_cut_then_open_flicker_does_not_chatter():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    _walk(st, clk, src, 2.0)
    assert _walk(st, clk, src, 0.02, d=0.25).cmd == (0.0, 0.0, 0.0)         # hard: at once
    seq = [_walk(st, clk, src, 0.02, d=d).cmd[0] for d in (2.0, 0.25, 2.0, 2.0, 0.25, 2.0, 2.0, 2.0)]
    assert all(v == 0.0 for v in seq)                                       # flicker back and forth never releases


def test_shaping_off_by_default_keeps_the_old_stage_exactly():
    clk, src = T(), {"d": 2.0}
    st = ObstacleStage(lambda d: src["d"], mode="stopdist", stop_table=TABLE, memory_s=0.0, clock=clk)
    st.apply((0.3, 0.0, 0.0))
    src["d"] = 0.4285
    assert st.apply((0.3, 0.0, 0.0)).reason == "stopdist"
    with pytest.raises(ValueError):
        ObstacleStage(cap_flip_ticks=0)
    with pytest.raises(ValueError):
        configure(ObstacleStage(), {"walk_hold_s": 9.0})
    configure(st, {"walk_hold_s": 1.5, "cap_flip_ticks": 3, "cap_flip_s": 0.15})
    assert st.walk_hold_s == 1.5 and st.cap_flip_ticks == 3
    oc = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())["obstacle_stage"]
    assert oc["walk_hold_s"] == 1.5 and oc["cap_flip_ticks"] == 3 and oc["cap_flip_s"] == 0.15
    configure(ObstacleStage(), oc)                                          # the shipped block is valid


# ---- turn_memory deadlock: remembered 0.3993 m (< turn_memory_min_m 0.40)
def _seen(d0, **kw):
    t = [0.0]
    x = {"v": d0}
    st = ObstacleStage(lambda d: x["v"] if d == 1 else INF, mode="stopdist", stop_table=TABLE, clock=lambda: t[0], measured_yaw=0.0, **kw)

    def go(cmd, secs, dt=0.02, yaw_rate=0.0):
        r = None
        for _ in range(int(round(secs / dt))):
            t[0] += dt
            if yaw_rate and st.measured_yaw is not None:
                st.measured_yaw += yaw_rate * dt
            r = st.apply(cmd)
        return r
    go((0.0, 0.0, 0.0), 0.2)
    x["v"] = INF
    return st, go, t


def test_remembered_0_3993_m_is_no_longer_a_trap_but_forward_stays_blocked():
    st, go, _ = _seen(0.3993)
    assert go((0.3, 0.0, 0.0), 0.1).cmd == (0.0, 0.0, 0.0)                  # forward: blocked by the stop distance
    r = go((0.0, 0.0, 0.4), 0.1)
    assert r.reason == "turn_memory" and r.cmd == (0.0, 0.0, 0.25)          # was: blocked ("closer than 0.40 m") = trapped
    go((0.0, 0.0, 0.4), 2.0, yaw_rate=0.25)                                 # the measured turn (0.5 rad) moves the point out: 0.3993 sin 0.5 = 0.19 < 0.45, not yet
    assert st._mem
    go((0.0, 0.0, 0.4), 4.7, yaw_rate=0.25)                                 # past pi/2 (about 1.6 rad in total): beside the robot, released
    assert not st._mem
    assert go((0.3, 0.0, 0.0), 0.1).cmd[0] == pytest.approx(0.3)


def test_close_turn_is_bounded_in_time_and_has_a_contact_floor_and_needs_the_heading():
    st, go, _ = _seen(0.3993, turn_memory_close_s=1.0)
    assert go((0.0, 0.0, 0.4), 0.5).reason == "turn_memory"
    r = go((0.0, 0.0, 0.4), 1.0)                                            # the robot does not turn (gantry, snag): the budget runs out
    assert r.reason == "blocked" and "budget" in r.warning
    st, go, _ = _seen(0.20)
    assert go((0.0, 0.0, 0.4), 0.1).reason == "blocked"                     # inside the 0.25 m contact floor: operator action
    st, go, _ = _seen(0.3993)
    st.measured_yaw = None
    assert go((0.0, 0.0, 0.4), 0.1).reason == "blocked"                     # heading unknown: the turn could not release it
    st, go, _ = _seen(0.3993, turn_memory_close_s=0.0)
    assert go((0.0, 0.0, 0.4), 0.1).reason == "blocked"                     # 0 = the old rule


def test_close_turn_needs_the_live_front_to_be_clear_a_real_obstacle_blocks_everything():
    clk = T()
    st = ObstacleStage(lambda d: 0.35, mode="stopdist", stop_table=TABLE, memory_s=0.0, clock=clk, measured_yaw=0.0)
    assert st.apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)                 # a persistent real obstacle at 0.35 m: forward blocked
    for _ in range(100):
        clk.t += 0.02
        assert st.apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)
        assert st.apply((0.0, 0.0, 0.3)).cmd == (0.0, 0.0, 0.0)             # live source confirms it inside the turn clearance: no turn either
    st = _stage({"d": 0.35}, clk)                                           # ... and with the shaping on, from standing it stays blocked
    for _ in range(100):
        clk.t += 0.02
        assert st.apply((0.3, 0.0, 0.0)).cmd == (0.0, 0.0, 0.0)


def test_real_obstacle_approached_while_walking_is_stopped_by_the_hard_floor():
    clk, src = T(), {"d": 2.0}
    st = _stage(src, clk)
    x, t, stopped_at = 0.0, 0.0, None
    obstacle = 1.4
    while t < 8.0:
        src["d"] = obstacle - x
        clk.t += 0.02
        t += 0.02
        r = st.apply((0.3, 0.0, 0.0))
        x += r.cmd[0] * 0.02
        if r.cmd[0] == 0.0:
            stopped_at = obstacle - x
            break
    assert stopped_at is not None and stopped_at >= 0.30                    # cut at or before the stop distance 0.432 (+ the soft band): never inside 0.30


# ------------------------------------------------------------------------------------------------------------------------------ 2 hard causes (runtime)
def _walking(tmp_path, **kw):
    dist = {"d": INF}
    rt, clock, tx = _rt(tmp_path, dist, **kw)
    run(rt, clock, 0.4, hb=(0.3, 0.0, 0.0), held=True)
    assert _planner(tx)[-1]["mode"] == 1
    dist["d"] = 0.40                                                        # SOFT zone: below d_stop 0.432, above the hard floor 0.332
    return rt, clock, tx, dist


def test_soft_cause_alone_keeps_walking_inside_the_hold(tmp_path):
    rt, clock, tx, dist = _walking(tmp_path)
    n0 = len(tx.sent)
    run(rt, clock, 0.4, hb=(0.3, 0.0, 0.0), held=True)
    assert rt.sup.armed and all(f["mode"] == 1 for f in _planner(tx, n0)) and rt.obstacle_info["reason"] == "hold"


def _idle_within(tx, n0, clock_run, n_ticks=3):
    clock_run()
    after = _planner(tx, n0)
    return any(f["mode"] == G.MODE_IDLE for f in after[: n_ticks + 2]), after


def test_hard_cause_STOP_wins_at_once_inside_the_hold(tmp_path):
    rt, clock, tx, _ = _walking(tmp_path)
    n0 = len(tx.sent)
    rt.stop("test")
    assert not rt.sup.armed and rt.sup.stop_latched
    after = _planner(tx, n0)
    assert after and after[0]["mode"] == G.MODE_IDLE                        # the IDLE (stand hold) goes out inside the stop call
    run(rt, clock, 0.3)
    assert all(f["mode"] == G.MODE_IDLE for f in _planner(tx, n0))


def test_hard_cause_HOLD_release_wins_at_once_inside_the_hold(tmp_path):
    rt, clock, tx, _ = _walking(tmp_path)
    n0 = len(tx.sent)
    rt.heartbeat({"mode": "teleop", "held": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
    after = _planner(tx, n0)
    assert after and after[0]["mode"] == G.MODE_IDLE and rt.sup.armed       # IDLE inside the heartbeat call, still armed
    run(rt, clock, 0.3)
    assert all(f["mode"] == G.MODE_IDLE for f in _planner(tx, n0))


@pytest.mark.parametrize("action", ["disarm", "inhibit"])
def test_hard_cause_heartbeat_loss_wins_inside_the_hold(tmp_path, action):
    rt, clock, tx, _ = _walking(tmp_path, deadman=action)
    n0 = len(tx.sent)
    run(rt, clock, 0.6, hb=None)                                            # the deadman is 0.3 s; the hold would run to 1.5 s
    after = _planner(tx, n0)
    k = next(i for i, f in enumerate(after) if f["mode"] == G.MODE_IDLE)
    assert all(f["mode"] == G.MODE_IDLE for f in after[k:]) and (len(after) - k) >= 5
    assert (not rt.sup.armed) if action == "disarm" else (rt.sup.armed and rt.sup.inhibited)       # inhibit: still armed and standing


def test_hard_cause_disarm_and_tilt_win_inside_the_hold(tmp_path):
    rt, clock, tx, _ = _walking(tmp_path)
    n0 = len(tx.sent)
    rt.disarm("test")
    assert _planner(tx, n0)[0]["mode"] == G.MODE_IDLE
    rt, clock, tx, _ = _walking(tmp_path / "t")
    n0 = len(tx.sent)
    rt._tilt = lambda: 25.0
    run(rt, clock, 0.1, hb=(0.3, 0.0, 0.0), held=True)
    assert not rt.sup.armed and rt.sup.reason == "tilt_limit" and _planner(tx, n0)[0]["mode"] == G.MODE_IDLE
    assert all(f["mode"] == G.MODE_IDLE for f in _planner(tx, n0))


def test_hard_cause_hard_obstacle_wins_inside_the_hold(tmp_path):
    rt, clock, tx, dist = _walking(tmp_path)
    run(rt, clock, 0.2, hb=(0.3, 0.0, 0.0), held=True)                      # 0.2 s of the soft zone: still walking
    n0 = len(tx.sent)
    dist["d"] = 0.30                                                        # a LIVE reading under the hard floor
    run(rt, clock, 0.1, hb=(0.3, 0.0, 0.0), held=True)
    after = _planner(tx, n0)
    assert after[-1]["mode"] == G.MODE_IDLE and rt.sup.armed                # IDLE within two ticks, and still armed / standing
    k = next(i for i, f in enumerate(after) if f["mode"] == G.MODE_IDLE)
    assert k <= 2 and all(f["mode"] == G.MODE_IDLE for f in after[k:])
    dist["d"] = None                                                        # no reading is hard as well (fail closed)
    run(rt, clock, 0.1, hb=(0.3, 0.0, 0.0), held=True)
    assert _planner(tx)[-1]["mode"] == G.MODE_IDLE


def test_hard_cause_zero_request_permit_end_or_cancel_is_never_held(tmp_path):
    rt, clock, tx, _ = _walking(tmp_path)
    run(rt, clock, 0.1, hb=(0.0, 0.0, 0.0), held=True)                      # the request goes to zero (a task ended / cancelled / permit lost)
    n0 = len(tx.sent)
    run(rt, clock, 0.3, hb=(0.0, 0.0, 0.0), held=True)
    assert all(f["mode"] == G.MODE_IDLE for f in _planner(tx, n0)) and rt.sup.armed


def test_robot_stays_armed_and_standing_on_a_soft_cut_after_the_hold(tmp_path):
    rt, clock, tx, _ = _walking(tmp_path)
    run(rt, clock, 2.5, hb=(0.3, 0.0, 0.0), held=True)
    assert rt.sup.armed and _planner(tx)[-1]["mode"] == G.MODE_IDLE and rt.obstacle_info["reason"] == "stopdist"


# ------------------------------------------------------------------------------------------------------------------------------ 4 settle gate + walk hold
def _ex(**kw):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, **kw), door=DoorRunner(None, GLOBAL, profile_limits=DOOR))


def _leg(ex, rate_fn, t_end=12.0, yaw0=0.0):
    ex.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, yaw0)))
    t, yaw, outs = 0.0, yaw0, []
    while t < t_end:
        out = ex.tick(TaskObservation(t, (0.0, 0.0, yaw), yaw_rate=rate_fn(t)), 0.05)
        outs.append((t, out))
        if out.status.state != RUNNING or out.base[0] > 0:
            break
        t += 0.05
    return outs


def test_settle_gate_waits_for_a_calm_imu_and_then_walks():
    outs = _leg(_ex(), lambda t: 1.5 if t < 1.0 else 0.05)                  # still turning at 1.5 rad/s until t = 1.0 s
    t_walk, out = outs[-1]
    assert out.base[0] > 0.0 and t_walk >= 1.0 + 0.5 - 1e-9                 # first walk command only after 0.5 s below 0.2 rad/s
    assert all(o.base[0] == 0.0 for t, o in outs[:-1])


def test_settle_gate_restarts_its_hold_when_the_rate_jumps_again():
    outs = _leg(_ex(), lambda t: 0.8 if 0.4 <= t < 0.6 else 0.05)           # calm, a blip at 0.4-0.6, calm again
    assert outs[-1][0] >= 0.6 + 0.5 - 1e-9


def test_settle_gate_times_out_loudly_and_never_walks_on():
    ex = _ex(settle_gate_timeout_s=3.0)
    outs = _leg(ex, lambda t: 1.0)
    assert outs[-1][1].status.state == FAILED and "settle gate" in outs[-1][1].status.message and "not walking" in outs[-1][1].status.message
    assert all(o.base[0] == 0.0 for t, o in outs)
    outs = _leg(_ex(settle_gate_timeout_s=3.0), lambda t: None)             # no IMU rate and a motionless pose: the pose fallback sees 0 rad/s
    assert outs[-1][1].base[0] > 0.0


def test_settle_gate_uses_the_pose_when_there_is_no_imu_rate_and_fails_on_a_spinning_pose():
    ex = _ex(settle_gate_timeout_s=2.0)
    ex.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    t, out = 0.0, None
    while t < 4.0:
        out = ex.tick(TaskObservation(t, (0.0, 0.0, 0.05 * math.sin(8.0 * t))), 0.05)    # the localizer yaw wobbles at up to 0.4 rad/s, error <= 0.05 rad
        if out.status.state != RUNNING:
            break
        assert out.base[0] == 0.0
        t += 0.05
    assert out.status.state == FAILED and "settle gate" in out.status.message


def test_settle_gate_heading_error_outside_the_tolerance_waits_then_fails_never_walks():
    ex = _ex(settle_gate_timeout_s=2.0, leg_heading_tol_rad=0.5)            # the leg-start re-turn does not fire (0.3 < 0.5), the gate tolerance 0.175 does
    ex.submit(Route(((2.0, 0.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.3)))
    ex._steps, ex._phase = [("go", (2.0, 0.0), 0.0)], "go"
    t, out = 0.0, None
    while t < 4.0:
        out = ex.tick(TaskObservation(t, (0.0, 0.0, 0.3), yaw_rate=0.0), 0.05)
        assert out.base[0] == 0.0
        if out.status.state != RUNNING:
            break
        t += 0.05
    assert out.status.state == FAILED and "heading error" in out.status.message


def test_settle_gate_off_with_hold_zero_and_validation():
    outs = _leg(_ex(settle_gate_hold_s=0.0), lambda t: 3.0)
    assert outs[-1][1].base[0] > 0.0 and len(outs) == 1
    for bad in (dict(settle_gate_yaw_rate=0.0), dict(settle_gate_timeout_s=0.3), dict(walk_hold_s=9.0), dict(settle_gate_heading_tol_rad=1.0)):
        with pytest.raises(ValueError):
            ExecutorConfig(min_walk_mps=0.3, **bad)
    assert yaml.safe_load((CONFIG_DIR / "autonomy.yaml").read_text())["executor"]["settle_gate_hold_s"] == 0.5


def _go_world(ex, yaw_err_at, t_end=4.0):
    """Walk a leg; at `yaw_err_at` seconds the heading is kicked off by 0.5 rad (above turn_first_rad 0.35, below the hard 0.8)."""
    ex.submit(Move(5.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    t, x, yaw, outs = 0.0, 0.0, 0.0, []
    while t < t_end:
        out = ex.tick(TaskObservation(t, (x, 0.0, yaw), yaw_rate=0.0), 0.05)
        outs.append((t, out))
        if out.status.state != RUNNING:
            break
        if abs(t - yaw_err_at) < 1e-6:
            yaw += 0.5
        x += out.base[0] * 0.05
        yaw += out.base[2] * 0.05
        t += 0.05
    return outs


def test_executor_walk_hold_no_walk_to_turn_toggle_in_the_first_1_5_s_but_a_big_error_turns_at_once():
    ex = _ex()
    outs = _go_world(ex, yaw_err_at=1.5)
    walk_start = next(t for t, o in outs if o.base[0] > 0)
    kick = [o for t, o in outs if walk_start + 0.9 <= t < walk_start + 1.4]
    assert kick and all(o.base[0] > 0.0 for o in kick)                      # held: keeps walking with a yaw command
    ex2 = _ex(walk_hold_s=0.0)
    outs2 = _go_world(ex2, yaw_err_at=1.5)
    ws2 = next(t for t, o in outs2 if o.base[0] > 0)
    assert any(o.base[0] == 0.0 and o.base[2] != 0.0 for t, o in outs2 if ws2 + 0.9 <= t < ws2 + 1.6)      # off: the old toggle
    ex3 = _ex()
    ex3.submit(Move(5.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    t, yaw, hard = 0.0, 0.0, None
    while t < 3.0:
        out = ex3.tick(TaskObservation(t, (0.0, 0.0, yaw), yaw_rate=0.0), 0.05)
        if out.base[0] > 0 and hard is None:
            hard, yaw = t, 1.0                                              # 1.0 rad off right after the walk started: HARD, turn at once
            continue
        if hard is not None:
            assert out.base[0] == 0.0 and out.base[2] != 0.0
            break
        t += 0.05
    assert hard is not None


def test_arrival_brake_and_stop_are_never_held():
    ex = _ex()
    outs = _go_world(ex, yaw_err_at=99.0, t_end=60.0)
    assert sum(o.brake for t, o in outs) >= 1 and outs[-1][1].status.state != RUNNING        # arrival: IDLE at once, no hold
    last_walk = max(i for i, (t, o) in enumerate(outs) if o.base[0] > 0)
    assert outs[last_walk + 1][1].base == (0.0, 0.0, 0.0) or outs[last_walk + 1][1].brake
    ex2 = _ex()
    ex2.submit(Move(5.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    for i in range(30):
        ex2.tick(TaskObservation(i * 0.05, (i * 0.015, 0.0, 0.0), yaw_rate=0.0), 0.05)
    ex2.stop("test")
    out = ex2.tick(TaskObservation(2.0, (0.5, 0.0, 0.0), yaw_rate=0.0), 0.05)
    assert out.base == (0.0, 0.0, 0.0)                                      # a cancel zeroes the base at once


# ------------------------------------------------------------------------------------------------------------------------------ 6 line-following cap
def _walk_then_offset(cfg_kw, y_off):
    ex = _ex(**cfg_kw)
    ex.submit(Move(5.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    t, x, walking = 0.0, 0.0, False
    while t < 4.0:
        out = ex.tick(TaskObservation(t, (x, 0.0, 0.0), yaw_rate=0.0), 0.05)
        if out.base[0] > 0:
            walking = True
            break
        t += 0.05
    assert walking
    t += 0.05
    return ex.tick(TaskObservation(t, (x + 0.05, y_off, 0.0), yaw_rate=0.0), 0.05)          # 15-25 cm off the line, heading on the line


def test_small_cross_track_steers_while_walking_and_never_turns_in_place_sim_p1():
    for y in (0.15, 0.25, 0.4):
        out = _walk_then_offset({}, y)
        assert out.base[0] > 0.0, y                              # keeps walking (cap line_ct_max_rad 0.25 < turn_first 0.35)
        assert out.base[2] < 0.0, y                              # and steers back toward the line (robot is left of it)


def test_the_runtime_turns_both_stop_switches_on_for_the_controller_it_builds(tmp_path):
    rt = _rt(tmp_path, {"d": None})[0]
    w = rt.walk_settings()
    assert w["no_slow_stop"] is True and w["finish_swing"] is True


def test_the_calmer_commands_switch_turns_the_message_hold_on_and_off(tmp_path):
    rt = _rt(tmp_path, {"d": None})[0]
    assert rt.walk_settings()["message_hold"] is True                          # on by default
    rt.set_walk_settings({"message_hold": False})
    assert rt.walk_settings()["message_hold"] is False
    rt.set_walk_settings({"message_hold": True})
    assert rt.walk_settings()["message_hold"] is True and rt.controller.hold.enabled is True
