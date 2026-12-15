"""The deadman on a wall clock (Supervisor.hb_clock): a simulator that runs behind real time, or sprints, must not stretch or shrink the operator's
timeout. Without hb_clock the deadman is on the `now` the runtime ticks on, as on the robot."""
from __future__ import annotations

import dataclasses

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.paths import CONFIG_DIR
from humanoid_arc_bme.onboard.runtime.operator import Supervisor, load_operator_limits


def _sup(wall=None):
    yaml = CONFIG_DIR / "g1_limits.yaml"
    lim = dataclasses.replace(load_operator_limits(yaml, load_limits(yaml).base_vel_max), deadman_timeout_s=0.3, heartbeat_min_hz=5.0)
    return Supervisor(lim, hb_clock=None if wall is None else (lambda: wall[0]))


def _arm(sup, now=0.0, wall=None):
    for i in range(10):                                           # >= 5 Hz heartbeats, the neutral one first
        if wall is not None:
            wall[0] = now + 0.05 * i
        sup.heartbeat(now + 0.05 * i, held=False)
    if wall is not None:
        wall[0] = now + 0.5
    code = sup.request_arm(now + 0.5, "groot")
    ok, why = sup.confirm_arm(now + 0.5, f"ARM {code}", "groot", True)
    assert ok, why


def test_default_deadman_follows_the_tick_clock():
    sup = _sup()
    _arm(sup)
    assert sup.check(0.5 + 0.2, 0.0) is None
    assert sup.check(0.5 + 0.4, 0.0) == "deadman_timeout"          # 0.4 s of tick time since the last heartbeat (0.45)


def test_wall_deadman_ignores_a_session_that_runs_slow():
    """The session clock advanced 0.35 s (simulated) but only 0.1 s of wall time passed (0.15 s since the last heartbeat): fresh."""
    wall = [0.0]
    sup = _sup(wall)
    _arm(sup, wall=wall)
    wall[0] += 0.1
    assert sup.check(0.45 + 0.35, 0.0) is None
    assert 0.14 < sup.heartbeat_age(10.0) < 0.16                   # the age does not depend on `now`
    assert sup.heartbeat_rate(10.0) > 0


def test_wall_deadman_trips_on_wall_time_even_when_the_session_clock_stood_still():
    wall = [0.0]
    sup = _sup(wall)
    _arm(sup, wall=wall)
    wall[0] += 0.35                                                  # the operator went quiet for 0.35 s of real time; the sim advanced 0.02 s
    assert sup.check(0.45 + 0.02, 0.0) == "deadman_timeout"


def test_wall_deadman_sprinting_session_does_not_shorten_the_timeout():
    wall = [0.0]
    sup = _sup(wall)
    _arm(sup, wall=wall)
    wall[0] += 0.1
    assert sup.check(0.45 + 5.0, 0.0) is None                        # 5 s of session time in 0.1 s of wall time (the old sprint)
