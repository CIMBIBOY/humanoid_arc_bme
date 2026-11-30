"""Route(continuous=True): one pure-pursuit walk along the whole polyline (executor._p_path)."""
import math

import pytest

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command.types import Route
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")


def mk(**kw):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, **kw), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))


def obs(t, x=0.0, y=0.0, yaw=0.0):
    return TaskObservation(t, (x, y, yaw))


def test_route_continuous_validates():
    assert Route(((1.0, 0.0),), "map", continuous=True).continuous
    with pytest.raises(ValueError):
        Route(((1.0, 0.0),), "map", continuous="yes")


def test_small_initial_error_starts_walking_large_one_turns_first():
    ex = mk()
    st = ex.submit(Route(((3.0, 0.0), (3.0, 2.0)), "map", relax=True, continuous=True), obs(0.0, yaw=0.3))
    assert st.phase == "path" and [s[0] for s in ex._steps] == ["path"]
    ex = mk()
    st = ex.submit(Route(((3.0, 0.0), (3.0, 2.0)), "map", relax=True, continuous=True), obs(0.0, yaw=1.2))
    assert st.phase == "turn" and [s[0] for s in ex._steps] == ["turn", "path"]       # the one initial alignment turn


def test_no_intermediate_waypoint_steps_and_permit_allows_lateral():
    ex = mk()
    ex.submit(Route(((2.0, 0.0), (2.0, 2.0), (4.0, 2.0)), "map", relax=True, continuous=True), obs(0.0))
    assert len(ex._steps) == 1 and len(ex._steps[0][1]) == 4                      # start + 3 points in ONE step
    assert 0.0 < ex.permit.vy_max <= 0.3
    ex = mk(path_diagonal=False)
    ex.submit(Route(((2.0, 0.0),), "map", relax=True, continuous=True), obs(0.0))
    assert ex.permit.vy_max == 0.0


def test_continuous_is_ignored_without_the_gait_floor():
    ex = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.0))
    ex.submit(Route(((2.0, 0.0), (2.0, 2.0)), "map", continuous=True), obs(0.0))
    assert ex._steps and all(s[0] != "path" for s in ex._steps)


def _walk_one(ex, o):
    return ex.tick(o, 0.05)


def test_command_is_floor_speed_diagonal_vx_positive_and_clamped():
    ex = mk()
    ex.submit(Route(((6.0, 0.0), (6.0, 3.0)), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    t = 0.0
    out = None
    for _ in range(60):                      # let the settle gate pass (yaw rate 0)
        t += 0.05
        out = ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
    assert out.base[0] > 0.29 and abs(out.base[1]) < 1e-6
    # robot on the line but facing 0.5 rad left of the path: the command direction is to its RIGHT (vy < 0), speed stays at the floor, vx > 0
    ex = mk()
    ex.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    for _ in range(60):
        t += 0.05
        out = ex.tick(obs(t, 0.0, 0.0, 0.5), 0.05)
    vx, vy, wz = out.base
    assert vx > 0.0 and vy < 0.0 and wz < 0.0
    assert math.hypot(vx, vy) == pytest.approx(0.3, abs=1e-6)
    assert abs(math.atan2(vy, vx)) <= 0.61 + 1e-6


def test_hard_error_turns_in_place_and_stop_is_immediate():
    ex = mk()
    ex.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    t = 0.0
    for _ in range(60):
        t += 0.05
        ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
    for _ in range(80):                      # the body is thrown 1.5 rad off the path: face reference runs away -> in-place turn
        t += 0.05
        out = ex.tick(obs(t, 0.0, 0.0, 1.5), 0.05)
    assert out.base[0] == 0.0 and out.base[1] == 0.0 and out.base[2] < 0.0
    ex.stop("operator stop")
    assert ex.tick(obs(t + 0.05, 0.0, 0.0, 1.5), 0.05).base == (0.0, 0.0, 0.0)


def test_path_hard_turn_false_never_stops_for_a_heading_error_mid_route():
    ex = mk(path_hard_turn=False)
    ex.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    t = 0.0
    for _ in range(60):
        t += 0.05
        ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
    zero = 0
    for _ in range(80):                      # thrown 1.5 rad off the path: the default stops and turns; with the flag off it keeps walking and turning
        t += 0.05
        out = ex.tick(obs(t, 0.0, 0.0, 1.5), 0.05)
        zero += out.base[0] == 0.0 and out.base[1] == 0.0
    assert zero == 0 and out.base[2] < 0.0 and "walk" in ex.why
    ex2 = mk()
    ex2.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    for _ in range(60):
        ex2.tick(obs(0.05), 0.05)
    assert ex2.cfg.path_hard_turn is True      # shipped default unchanged


def test_a_route_submitted_right_after_a_stop_does_not_skip_the_settle_gate():
    """2026-11-29 audit: _walk_t / _walk_run_s were never reset, so stop() + submit within path_gate_skip_s (1 s in the sim) started without the gate."""
    def run(skip, how):
        ex = mk(path_gate_skip_s=skip)
        ex.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
        t, out = 0.0, None
        for _ in range(60):                                   # gate then walking
            t += 0.05
            out = ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
        assert out.base[0] > 0.0 and ex._walk_run_s > 0.0
        if how == "stop":
            ex.stop("replan")
        else:
            ex._finish("SUCCEEDED", "done")
        assert ex._walk_run_s == 0.0 and ex._walk_t < -1e8     # no longer "walking"
        t += 0.05
        ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
        st = ex.submit(Route(((6.0, 1.0),), "map", relax=True, continuous=True), obs(t, 0.0, 0.0, 0.0))
        assert st.phase in ("path", "turn")
        t += 0.05
        return ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05).base
    for how in ("stop", "finish"):
        assert run(0.0, how)[0] == 0.0                         # default: the gate stands the robot still (unchanged)
        assert run(1.0, how)[0] == 0.0                         # enabled: still gated after a stop / a finished command


def test_walk_state_is_kept_while_the_route_keeps_running():
    ex = mk(path_gate_skip_s=1.0)
    ex.submit(Route(((6.0, 0.0),), "map", relax=True, continuous=True), obs(0.0, yaw=0.0))
    t = 0.0
    for _ in range(60):
        t += 0.05
        ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
    assert ex._walk_run_s > 0.0 and ex._walk_t > 0.0


def test_end_brakes_idle_once_level_with_the_goal():
    ex = mk()
    ex.submit(Route(((1.0, 0.0), (2.0, 0.0)), "map", relax=True, continuous=True), obs(0.0))
    t, brake = 0.0, False
    for i in range(80):
        t += 0.05
        out = ex.tick(obs(t, 0.0, 0.0, 0.0), 0.05)
    out = ex.tick(obs(t + 0.05, 1.99, 0.0, 0.0), 0.05)           # intermediate vertex passed without any stop
    assert out.brake
    assert ex.status.phase == "stop_settle"


def test_start_factor_ramps_the_diagonal_and_yaw_rate_after_a_walk_start():
    """2026-11-30 (p51): falls came 1.5-3.5 s after a walk start with the diagonal/yaw at full value from tick one: path_start_ramp_s scales them from path_start_floor to 1."""
    import pytest
    from humanoid_arc_bme.onboard.task.executor import ExecutorConfig, TaskExecutor
    ex = TaskExecutor.__new__(TaskExecutor)
    ex.cfg = ExecutorConfig()
    ex._walk_run_s = 0.0
    assert ex._start_factor() == 1.0                                   # shipped default ramp 0 = off
    ex.cfg = ExecutorConfig(path_start_ramp_s=2.0, path_start_floor=0.4)
    assert ex._start_factor() == pytest.approx(0.4)                    # at the start
    ex._walk_run_s = 1.0
    assert ex._start_factor() == pytest.approx(0.7)
    ex._walk_run_s = 2.0
    assert ex._start_factor() == 1.0                                   # established
    with pytest.raises(ValueError):
        ExecutorConfig(path_start_ramp_s=-1.0)
