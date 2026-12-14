"""Round 3: seamless route swap (executor.update_route), the state dependent wide diagonal, the wide start turn / no_turn route.
Executor level only; the goal service and the closed loop are in tests/navmap/test_seamless_replan.py."""
import math

import numpy as np
import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.nav.local_avoid import AvoidConfig, LocalAvoid
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import RUNNING, ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")
DT = 0.05


def mk(**kw):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, **kw), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))


def obs(t, x=0.0, y=0.0, yaw=0.0, cells=None):
    return TaskObservation(t, (x, y, yaw), cells=cells)


def route(*pts, **kw):
    return Route(tuple(pts), "map", relax=True, continuous=True, **kw)


def walk(ex, secs, t0=0.0, x=0.0, y=0.0, yaw=0.0, cells=None):
    """Tick `secs` with a frozen pose; returns (t, [outputs])."""
    outs, t = [], t0
    for _ in range(int(round(secs / DT))):
        t += DT
        outs.append(ex.tick(obs(t, x, y, yaw, cells), DT))
    return t, outs


def angle(o):
    return math.atan2(abs(o.base[1]), o.base[0])


# ------------------------------------------------------------------------------------------------ config
def test_new_keys_validate_and_defaults_keep_the_old_behaviour():
    """Both diagonal limits default to 0.2 rad (user decision 2026-11-30, commit c360536: forward + yaw, only a small walk-direction angle;
    was 0.61). path_diag_wide_rad = path_diag_max_rad means the wide diagonal is off by default."""
    c = ExecutorConfig()
    assert c.path_diag_wide_rad == c.path_diag_max_rad == 0.2 and c.path_start_turn_rad_wide is None
    for bad in (dict(path_diag_wide_rad=0.1), dict(path_diag_wide_rad=1.2), dict(path_diag_wide_rate=0.0), dict(path_diag_wide_wz=0.9),
                dict(path_start_turn_rad_wide=0.3), dict(path_start_turn_rad_wide=2.0), dict(path_swap_max_err_rad=1.4),
                dict(path_swap_max_dist_m=0.0), dict(path_diag_wide_after_s=-1.0)):
        with pytest.raises(ValueError):
            ExecutorConfig(**bad)
    ExecutorConfig(path_diag_wide_rad=0.79, path_start_turn_rad_wide=1.2)


def test_yaml_and_loader_know_the_new_keys():
    import inspect

    import yaml

    from humanoid_arc_bme.navmap.service import GoalConfig
    from humanoid_arc_bme.onboard.runtime import autonomy_main
    y = yaml.safe_load(open(CONFIG_DIR / "autonomy.yaml"))
    src = inspect.getsource(autonomy_main)
    for k in ("path_diag_wide_rad", "path_diag_wide_after_s", "path_diag_wide_wz", "path_diag_wide_rate", "path_start_turn_rad_wide",
              "path_swap_max_err_rad", "path_swap_max_dist_m"):
        assert k in y["executor"] and f'"{k}"' in src, k
    assert y["executor"]["path_diag_wide_rad"] == y["executor"]["path_diag_max_rad"]          # shipped: off
    assert y["executor"]["path_start_turn_rad_wide"] is None
    g = GoalConfig.from_autonomy()
    assert g.seamless_replan is False and g.start_turn_rad == 0.0 and g.no_room_walk_off_rad == 0.0
    ExecutorConfig(**{k: y["executor"][k] for k in ("path_diag_wide_rad", "path_diag_wide_after_s", "path_diag_wide_wz", "path_diag_wide_rate",
                                                   "path_swap_max_err_rad", "path_swap_max_dist_m")})


# ------------------------------------------------------------------------------------------------ wide diagonal
def test_default_never_exceeds_the_old_diagonal_however_long_it_walks():
    """The default diagonal limit is 0.2 rad since the user decision of 2026-11-30 (commit c360536, was 0.61); the wide diagonal stays off."""
    ex = mk(path_k_yaw=0.2)
    ex.submit(route((9.0, 0.0)), obs(0.0))
    _, outs = walk(ex, 6.0, yaw=0.9)                       # facing 0.9 rad left of the route: the walk direction is 0.9 right of the body axis
    walking = [o for o in outs if o.base[0] > 0]
    assert walking and max(angle(o) for o in walking) <= 0.2 + 1e-6
    assert ex.line_trace["diag_lim"] == pytest.approx(0.2)


def test_wide_diagonal_only_after_an_established_walk_with_small_yaw_and_ramped():
    ex = mk(path_k_yaw=0.2, path_diag_wide_rad=0.79)       # wz = 0.2 * err stays under 0.2 rad/s
    ex.submit(route((9.0, 0.0)), obs(0.0))
    t, outs = walk(ex, 6.0, yaw=0.7)
    walking = [(i, o) for i, o in enumerate(outs) if o.base[0] > 0]
    i0 = walking[0][0]
    first_s = [o for i, o in walking if (i - i0) * DT < 1.0]
    assert first_s and max(angle(o) for o in first_s) <= 0.61 + 1e-6      # the first second of the walk: old limit only
    last = walking[-1][1]
    assert 0.65 < angle(last) <= 0.79 + 1e-6 and last.base[0] > 0.0       # established: the error (0.7 rad) is now walked as the diagonal
    assert math.hypot(*last.base[:2]) == pytest.approx(0.3, abs=1e-6)
    # rate limited: no tick changes the commanded angle by more than the ramp + the (frozen pose) zero
    angs = [angle(o) for _, o in walking]
    assert max(abs(b - a) for a, b in zip(angs, angs[1:])) <= 0.5 * DT + 1e-6


def test_wide_diagonal_not_with_a_large_yaw_rate_command():
    ex = mk(path_k_yaw=0.5, path_diag_wide_rad=0.79)       # wz = 0.5 * 0.7 = 0.35 -> capped 0.3 > 0.2: stacked demand, no widening
    ex.submit(route((9.0, 0.0)), obs(0.0))
    _, outs = walk(ex, 6.0, yaw=0.7)
    assert max(angle(o) for o in outs if o.base[0] > 0) <= 0.61 + 1e-6


def test_wide_diagonal_capped_by_the_permit_vy_envelope_and_vx_stays_positive():
    ex = mk(path_k_yaw=0.2, path_diag_wide_rad=1.0, path_vy_max_mps=0.2)     # asin(0.2 / 0.3) = 0.73 rad
    ex.submit(route((9.0, 0.0)), obs(0.0))
    vy_cap = ex.permit.vy_max
    assert vy_cap == pytest.approx(0.2)
    _, outs = walk(ex, 5.0, yaw=0.95)               # (a frozen pose: the no-motion watchdog ends the task at 6 s)
    w = [o for o in outs if o.base[0] > 0]
    assert max(angle(o) for o in w) <= math.asin(0.2 / 0.3) + 1e-6 and max(angle(o) for o in w) > 0.65
    assert all(abs(o.base[1]) <= vy_cap + 1e-9 and o.base[0] > 0 for o in w)
    # at the full speed 0.3 and the shipped envelope (vy 0.3) the permit never binds: vy = 0.3 sin(d) <= 0.3 for every d
    # (the default diagonal is 0.2 rad since c360536, user decision 2026-11-30: ramping 0.2 -> 1.0 takes longer than this frozen-pose walk lasts, so the base is 0.61 as when this was written)
    ex = mk(path_k_yaw=0.2, path_diag_max_rad=0.61, path_diag_wide_rad=1.0)
    ex.submit(route((9.0, 0.0)), obs(0.0))
    _, outs = walk(ex, 5.5, yaw=1.0)
    assert max(angle(o) for o in outs if o.base[0] > 0) > 0.9 and max(abs(o.base[1]) for o in outs) <= 0.3 + 1e-9


def test_diag_limit_drops_when_the_walk_breaks_and_the_avoidance_reads_the_same_limit():
    ex = mk(path_k_yaw=0.2, path_diag_wide_rad=0.79, avoid_enabled=True)
    ex.submit(route((9.0, 0.0)), obs(0.0))
    t, _ = walk(ex, 5.0, yaw=0.7, cells=np.empty((0, 2)))
    assert ex.line_trace["diag_lim"] > 0.7
    assert ex._avoid._diag == pytest.approx(ex.line_trace["diag_lim"])                # LocalAvoid uses the CURRENT limit, not 35 deg
    ex._walk_run_s = 0.0                                                              # the walk broke (a zero command): back to the old limit
    _, _ = walk(ex, 1.0, t0=t, yaw=0.7, cells=np.empty((0, 2)))
    assert ex.line_trace["diag_lim"] < 0.7


def test_local_avoid_uses_the_given_diagonal_limit():
    a = LocalAvoid(AvoidConfig(enabled=True))
    a.update(None, 0.0, DT, 0.0)
    assert a._clamp(2.0) == pytest.approx(0.61)
    a.update(None, 0.0, DT, 0.1, diag_max_rad=0.79)
    assert a._clamp(2.0) == pytest.approx(0.79) and a._clamp(-2.0) == pytest.approx(-0.79)
    a.update(None, 0.0, DT, 0.2, diag_max_rad=5.0)                                    # nonsense: ignored
    assert a._clamp(2.0) == pytest.approx(0.61)
    wall = np.array([(1.5, y) for y in np.arange(-0.3, 0.31, 0.05)])
    reach = {}
    for lim in (0.61, 0.79):
        b = LocalAvoid(AvoidConfig(enabled=True, max_bias_rad=1.0))
        for k in range(10):
            b.update(wall, 0.0, DT, k * DT, diag_max_rad=lim)
        reach[lim] = b.status["reach_m"]
    assert reach[0.79] > reach[0.61]                                                  # the reachable shift grows with the allowed diagonal


# ------------------------------------------------------------------------------------------------ start turn
def test_wide_start_turn_walks_the_error_off_instead_of_turning_in_place():
    for kw, phase in ((dict(), "turn"), (dict(path_start_turn_rad_wide=1.2), "path")):
        ex = mk(**kw)
        st = ex.submit(route((3.0, 0.0), (3.0, 2.0)), obs(0.0, yaw=1.1))
        assert st.phase == phase, kw
    ex = mk(path_start_turn_rad_wide=1.2)
    assert ex.submit(route((3.0, 0.0), (3.0, 2.0)), obs(0.0, yaw=1.45)).phase == "turn"         # beyond the wide limit: the old turn
    assert mk(path_start_turn_rad_wide=1.5)._start_turn_limit() == pytest.approx(1.2)           # never above path_hard_dir_err_rad - 0.1


def test_no_turn_route_never_turns_in_place_at_the_start_and_walks_with_wz():
    ex = mk()
    st = ex.submit(route((3.0, 0.0)), obs(0.0, yaw=1.1))
    assert st.phase == "turn"                                                                    # shipped default: turn first
    ex = mk()
    st = ex.submit(route((3.0, 0.0), no_turn=True), obs(0.0, yaw=1.1))
    assert st.phase == "path" and [s[0] for s in ex._steps] == ["path"]
    _, outs = walk(ex, 3.0, yaw=1.1)
    walking = [o for o in outs if o.base[0] > 0]
    assert walking and all(o.base[0] > 0 for o in walking)
    assert all(o.base[2] < 0 and abs(o.base[2]) > 0 for o in walking)                          # yaws toward the route while it walks
    assert max(angle(o) for o in walking) <= 0.61 + 1e-6
    with pytest.raises(ValueError):
        Route(((1.0, 0.0),), "map", no_turn="x")


# ------------------------------------------------------------------------------------------------ route swap
def walking_ex(**kw):
    ex = mk(**kw)
    ex.submit(route((9.0, 0.0)), obs(0.0))
    t, _ = walk(ex, 2.0, x=0.0)
    return ex, t


def test_swap_replaces_the_polyline_without_a_zero_command_and_keeps_the_path_phase():
    ex, t = walking_ex()
    assert ex.can_swap_route() == "" and ex.status.phase == "path"
    old_permit = ex.permit
    pp0 = ex._pp
    pp0["ct_int"] = 0.2
    face0 = pp0["face"]
    ok, why = ex.update_route(route((3.0, 0.8), (8.0, 0.8)), obs(t, 0.5, 0.0), "blocked", anchor=(0.5, 0.0))
    assert ok, why
    assert ex.status.state == RUNNING and ex.status.phase == "path" and ex.busy()
    assert ex._steps == [("path", ex._pp["poly"])] and ex._pp["poly"][0] == (0.5, 0.0) and ex._pp["poly"][-1] == (8.0, 0.8)
    assert ex._pp["ct_int"] == 0.0 and ex._pp["face"] == face0 and not ex._pp["gate"] and not ex._pp["turning"]
    assert ex.permit is not old_permit and ex.permit.task_id != old_permit.task_id and ex.permit.ttl_s <= 600.0     # a permit for the new length
    assert ex.swaps == 1 and ex.last_swap["why"] == "blocked"
    out = ex.tick(obs(t + DT, 0.5, 0.0), DT)
    assert math.hypot(*out.base[:2]) == pytest.approx(0.3, abs=1e-6) and out.base[0] > 0 and not out.brake       # no gate, no zero, no brake


def test_swap_does_not_reset_the_no_motion_watchdog_nor_the_walk_run():
    ex, t = walking_ex()
    nm = ex._nm
    run = ex._walk_run_s
    assert ex.update_route(route((8.0, 1.0)), obs(t, 0.2, 0.0), "off-path")[0]
    assert ex._nm is nm and ex._walk_run_s == run


def test_swap_declined_leaves_everything_untouched():
    ex = mk()
    assert ex.update_route(route((1.0, 0.0)), obs(0.0))[0] is False                          # nothing running
    ex.submit(route((9.0, 0.0)), obs(0.0))
    assert ex.update_route(route((8.0, 1.0)), obs(0.0))[1] == "no path state"                 # submitted, not ticked yet
    ex.tick(obs(0.05), DT)
    ok, why = ex.update_route(route((8.0, 1.0)), obs(0.05))
    assert not ok and why == "settle gate"                                                    # still gated at the start: a standstill
    t, _ = walk(ex, 2.0)
    steps, permit, pp = list(ex._steps), ex.permit, ex._pp

    def declined(cmd, o, **kw):
        ok_, w = ex.update_route(cmd, o, **kw)
        assert ok_ is False and ex._steps == steps and ex.permit is permit and ex._pp is pp and ex.swaps == 0
        return w

    assert "heading error" in declined(route((-6.0, 0.0)), obs(t))                           # new carrot behind the robot
    assert "planned" in declined(route((8.0, 1.0)), obs(t), anchor=(2.0, 0.0))                  # planned too far from where the robot is
    assert "permit mode" in declined(Route(((8.0, 1.0),), "map", relax=False, continuous=True), obs(t))
    assert "continuous" in declined(Route(((8.0, 1.0),), "map", relax=True), obs(t))
    assert "no waypoint" in declined(route((0.0, 0.0)), obs(t))
    pp["turning"] = True
    assert declined(route((8.0, 1.0)), obs(t)) == "turning in place"
    pp["turning"] = False
    ex._walk_run_s = 0.0
    assert declined(route((8.0, 1.0)), obs(t)) == "not walking"


def test_swap_only_for_continuous_path_routes():
    ex = mk()
    ex.submit(Route(((3.0, 0.0),), "map", relax=True), obs(0.0))            # the leg-by-leg Route
    assert ex.can_swap_route() != ""
    ex = mk()
    assert ex.can_swap_route() == "not running"


def test_swap_avoid_latch_kept_when_the_cell_is_still_near_the_route_else_released():
    for cell, kept in (((2.0, 0.5), True), ((2.0, 3.0), False)):
        ex, t = walking_ex(avoid_enabled=True)
        av = LocalAvoid(ex.cfg.avoid_config(True))
        av.side = 1
        ex._avoid = av
        ex.avoid_status = {"state": "steer", "cell": list(cell)}
        assert ex.update_route(route((8.0, 0.0)), obs(t, 0.5, 0.0), "blocked")[0]
        assert (av.side != 0) is kept and ex._avoid is av                  # the object (bias, timers) is kept either way; released = side 0, bias decays
        assert ex.last_swap["avoid_released"] is (not kept)


def test_swap_failure_in_permit_creation_restores_the_old_permit():
    ex, t = walking_ex()
    permit, lim = ex.permit, ex._servo_lim
    ex.walk_profile = None
    ex.door = None                                                          # no profile for a new permit: _gait_setup refuses
    ok, why = ex.update_route(route((8.0, 1.0)), obs(t, 0.2, 0.0))
    assert not ok and "profile" in why and ex.permit is permit and ex._servo_lim is lim
