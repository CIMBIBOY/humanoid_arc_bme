"""SONIC arrival (Isaac gait_a 2026-11-27): IDLE at once at the arrival point, a stop lead from a speed table, the task succeeds on the settled
pose, an optional slow final segment."""
from __future__ import annotations

import math

import pytest

from humanoid_arc_bme.onboard.command import Move, Route
from humanoid_arc_bme.onboard.runtime.operator import OperatorLimits, Supervisor
from humanoid_arc_bme.onboard.task.executor import RUNNING, SUCCEEDED, ExecutorConfig, TaskObservation
from tests.onboard.test_gait_floor import DOOR, GLOBAL
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import TaskExecutor


def _ex(**kw):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, **kw), door=DoorRunner(None, GLOBAL, profile_limits=DOOR))


def test_stop_lead_table_interpolates_and_validates():
    ex = _ex()
    assert ex.stop_lead(0.30) == pytest.approx(0.084) and ex.stop_lead(0.40) == pytest.approx(0.131)     # gait_summary medians
    assert ex.stop_lead(0.45) == pytest.approx(0.159) and ex.stop_lead(0.6) == pytest.approx(0.187) and ex.stop_lead(0.1) == pytest.approx(0.084)
    assert ex.actual_speed(0.3) == pytest.approx(0.231) and ex.actual_speed(0.5) == pytest.approx(0.46)
    assert _ex(stop_lead_table=()).stop_lead(0.3) == pytest.approx(0.12)          # no table: stop_lead_m
    for bad in (dict(arrival_brake="coast"), dict(stop_lead_table=((0.4, 0.1), (0.3, 0.1))), dict(slow_segment_mps=0.35)):
        with pytest.raises(ValueError):
            ExecutorConfig(min_walk_mps=0.3, **bad)


def _drive(ex, cmd, coast_m=0.0, t_max=40.0):
    """Unicycle stand-in; after a brake the robot coasts `coast_m` in 0.5 s (SONIC's IDLE stop), then stands."""
    x, y, yaw, t = 0.0, 0.0, 0.0, 0.0
    ex.submit(cmd, TaskObservation(0.0, (x, y, yaw)))
    outs, coast_left = [], 0.0
    while t < t_max:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        outs.append((t, out, (x, y)))
        if out.status.state != RUNNING:
            break
        if out.brake:
            coast_left = coast_m
        step = out.base[0] * 0.05
        if coast_left > 0:
            d = min(coast_left, coast_m * 0.1)
            coast_left -= d
            step += d
        x += step * math.cos(yaw)
        y += step * math.sin(yaw)
        yaw += out.base[2] * 0.05
        t += 0.05
    return outs, (x, y)


def test_move_brakes_with_idle_at_the_lead_and_succeeds_on_the_settled_pose():
    ex = _ex()
    outs, end = _drive(ex, Move(1.2, 0.0, relax=True), coast_m=0.084)
    brakes = [(t, o) for t, o, p in outs if o.brake]
    assert len(brakes) == 1 and brakes[0][1].base == (0.0, 0.0, 0.0)
    t_b, = [t for t, o, p in outs if o.brake]
    x_b = [p for t, o, p in outs if o.brake][0][0]
    assert 1.2 - 0.084 - 0.02 <= x_b <= 1.2 - 0.084 + 0.02                        # braked one stop distance early (0.3 m/s -> 0.084 m)
    last_t, last, _ = outs[-1]
    assert last.status.state == SUCCEEDED and "settled" in last.status.message and last_t - t_b >= 1.0   # not at the command, after it settled
    assert abs(end[0] - 1.2) <= 0.03                                              # the coast brought it onto the goal
    phases = [o.status.phase for t, o, p in outs if o.status.state == RUNNING]
    assert "stop_settle" in phases and all(o.base == (0.0, 0.0, 0.0) for t, o, p in outs if o.status.phase == "stop_settle")


def test_ramp_brake_is_the_old_behaviour_and_route_legs_brake_with_idle():
    outs, _ = _drive(_ex(arrival_brake="ramp"), Move(1.0, 0.0, relax=True))
    assert not any(o.brake for t, o, p in outs) and outs[-1][1].status.state == SUCCEEDED
    outs, _ = _drive(_ex(min_turn_wz=0.25), Route(((1.0, 0.0), (1.0, 1.0)), "map", relax=True))
    assert len([o for t, o, p in outs if o.brake]) == 4 and outs[-1][1].status.state == SUCCEEDED   # each turn and each leg ends with IDLE


def test_slow_final_segment_only_when_configured():
    outs, _ = _drive(_ex(), Move(1.2, 0.0, relax=True))
    assert {round(o.base[0], 3) for t, o, p in outs if o.base[0] > 0} == {0.3}
    outs, _ = _drive(_ex(slow_segment_mps=0.2, slow_segment_m=0.3), Move(1.2, 0.0, relax=True))
    speeds = [round(o.base[0], 3) for t, o, p in outs if o.base[0] > 0]
    assert 0.2 in speeds and 0.3 in speeds and speeds[-1] == 0.2


def test_supervisor_brake_zeroes_the_ramp_at_once():
    from tests.onboard.test_operator import CFG, FixedRng
    s = Supervisor(OperatorLimits.from_dict(CFG), on_transition=lambda r: None, rng=FixedRng)
    s.ramp.value = (0.3, 0.0, 0.0)
    s.target = (0.3, 0.0, 0.0)
    s.brake()
    assert s.ramp.value == (0.0, 0.0, 0.0) and s.target == (0.0, 0.0, 0.0)


def test_autonomy_passes_the_brake_to_the_runtime():
    import inspect
    from humanoid_arc_bme.onboard.runtime import autonomy

    src = inspect.getsource(autonomy.AutonomyLoop.tick)
    assert 'getattr(out, "brake", False)' in src and "self.rt.brake()" in src


def _turn_world(ex, cmd, yaw_gain=1.0, rest_drift=0.0, t_max=40.0):
    x, y, yaw, t = 0.0, 0.0, 0.0, 0.0
    ex.submit(cmd, TaskObservation(0.0, (x, y, yaw)))
    outs = []
    while t < t_max:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        outs.append((t, out, (x, y, yaw)))
        if out.status.state != RUNNING:
            break
        x += out.base[0] * 0.05 * math.cos(yaw)
        y += out.base[0] * 0.05 * math.sin(yaw)
        yaw += out.base[2] * 0.05 * yaw_gain + (rest_drift * 0.05 if out.base == (0.0, 0.0, 0.0) else 0.0)
        t += 0.05
    return outs


def test_turn_is_closed_loop_on_the_localizer_heading_and_tolerates_an_under_delivering_gait():
    """gait_summary: SONIC delivers only part of the commanded yaw (30 -> 23 deg); the closed loop keeps commanding the remainder."""
    ex = _ex(min_turn_wz=0.25)
    outs = _turn_world(ex, Route(((0.0, 1.0),), "map", relax=True), yaw_gain=0.6)
    turn_end = [p for t, o, p in outs if o.brake][0]
    assert abs(turn_end[2] - math.pi / 2) <= ex.cfg.turn_tol_rad + 0.02
    assert outs[-1][1].status.state == SUCCEEDED


def test_turn_times_out_and_creep_is_accepted():
    ex = _ex(min_turn_wz=0.25, turn_timeout_s=3.0)
    outs = _turn_world(ex, Route(((0.0, 1.0),), "map", relax=True), yaw_gain=0.0)     # the robot never turns
    assert outs[-1][1].status.state == "failed" and "did not converge" in outs[-1][1].status.message


def test_heading_is_rechecked_before_a_leg_and_bias_feeds_forward():
    ex = _ex(min_turn_wz=0.25)
    ex.submit(Route(((2.0, 0.0),), "map", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    ex._steps = [("go", (2.0, 0.0), 0.0)]
    ex._phase = "go"
    out = ex.tick(TaskObservation(0.0, (0.0, 0.0, 0.3)), 0.05)                       # 17 deg off at the leg start: turn first
    assert ex.status.phase == "turn" and ex._steps[0][0] == "turn"
    b = _ex(heading_bias_rad=0.07, settle_gate_hold_s=0.0)
    b.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    b.tick(TaskObservation(0.0, (0.0, 0.0, 0.0)), 0.05)
    assert b.line_trace["psi_cmd"] == pytest.approx(0.07, abs=1e-3)               # feed-forward on the heading reference
    with pytest.raises(ValueError):
        ExecutorConfig(heading_bias_rad=0.5)


def test_a_4_deg_drift_is_absorbed_without_saturating_the_integrator():
    ex = _ex()
    ex.submit(Move(3.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    x, y, yaw, t = 0.0, 0.0, 0.0, 0.0
    drift = math.radians(-4.0)                                                       # the gait walks 4 deg right of its heading
    ys = []
    while t < 20:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        if out.status.state != RUNNING or ex.status.phase == "stop_settle":
            break
        v = out.base[0]
        x += v * 0.05 * math.cos(yaw + drift)
        y += v * 0.05 * math.sin(yaw + drift)
        yaw += out.base[2] * 0.05
        ys.append(y)
        t += 0.05
    assert max(abs(v) for v in ys) <= 0.10 and not ex.line_trace["int_sat"]
