"""groot.walk_hysteresis (opt-in): start at start_speed from standing, keep walking down to continue_speed, IDLE below it."""
from __future__ import annotations

import pytest

from humanoid_arc_bme.onboard.runtime import groot_controller as G


def _modes(seq, **kw):
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, walk_mode=1, min_walk_speed=0.3, **kw)
    out = []
    for v in seq:
        c._cmd = (v, 0.0, 0.0)
        out.append(G.decode_message(c._planner_msg())[1]["mode"])
    return out


def test_off_by_default_is_the_dead_band():
    assert _modes([0.2, 0.35, 0.2, 0.1]) == [0, 1, 0, 0]


def test_hysteresis_starts_at_start_speed_and_continues_to_continue_speed():
    wh = {"enabled": True, "start_speed": 0.3, "continue_speed": 0.1}
    assert _modes([0.2, 0.3, 0.2, 0.12, 0.09, 0.2, 0.3], walk_hysteresis=wh) == [0, 1, 1, 1, 0, 0, 1]
    with pytest.raises(ValueError):
        G.GrootPlannerController(G.FakeTransport(), threaded=False, walk_hysteresis={"enabled": True, "start_speed": 0.1, "continue_speed": 0.3})


def test_config_is_on_by_default_since_2026_11_28_and_passed_through():
    import yaml
    from humanoid_arc_bme.onboard.paths import CONFIG_DIR
    rc = yaml.safe_load((CONFIG_DIR / "robot_runtime.yaml").read_text())
    assert rc["groot"]["walk_hysteresis"]["enabled"] is True and rc["min_loop_hz"] == 30.0


def test_status_reports_the_walk_and_deadman_settings(tmp_path):
    from tests.onboard.test_operator_runtime import make, run
    tx = G.FakeTransport()
    rt, clock, _ = make(tmp_path, controllers={"groot": lambda: G.GrootPlannerController(
        tx, enabled=True, threaded=False, clock=lambda: clock.t, min_walk_speed=0.3,
        walk_hysteresis={"enabled": True, "start_speed": 0.3, "continue_speed": 0.1})})
    run(rt, clock, 0.2)
    st = rt.status()
    cs, sup = st["controller_status"], st["supervisor"]
    assert cs["walk_mode"] == 1 and cs["min_walk_speed"] == 0.3 and cs["stand_on_disarm"] == "stream" and "lateral" in cs
    assert cs["walk_hysteresis"] == {"enabled": True, "start_speed": 0.3, "continue_speed": 0.1}
    assert sup["deadman_action"] == "disarm" and sup["deadman_timeout_s"] == pytest.approx(0.3)


def test_no_slow_stop_and_finish_the_step():
    from types import SimpleNamespace

    t = [0.0]
    wh = {"enabled": True, "start_speed": 0.3, "continue_speed": 0.3, "hold_s": 0.0}
    c = G.GrootPlannerController(G.FakeTransport(), enabled=True, threaded=False, walk_mode=1, clock=lambda: t[0], walk_hysteresis=wh)

    def mode(v, knees=(0.2, 0.2), before=None):
        c._cmd, c._knees = (v, 0.0, 0.0), [before or knees, knees]
        return G.decode_message(c._planner_msg())[1]["mode"]

    assert mode(0.35) == 1 and mode(0.2) == 0                                    # off: as before
    c.no_slow_stop = c.finish_swing = True
    assert mode(0.35) == 1 and mode(0.2) == 1                                    # a slow-down keeps walking
    c.guard_limited = True
    assert mode(0.2, (1.0, 0.2), (0.4, 0.2)) == 0                                # the guard's limit is never raised or delayed
    c.guard_limited = False
    assert mode(0.35) == 1 and mode(0.0, (0.8, 0.2), (0.4, 0.2)) == 1            # zero mid-swing: finish the step
    t[0] = 0.1
    assert mode(0.0, (0.3, 0.2)) == 0                                            # the leg is down: stop
    assert mode(0.35) == 1 and mode(0.0, (0.8, 0.2), (0.4, 0.2)) == 1
    t[0] = 0.6
    assert mode(0.0, (0.9, 0.2), (0.8, 0.2)) == 0                                # never longer than SWING_MAX_S
    assert mode(0.35) == 1
    c._urgent = True                                                             # STOP / release (brake_now): at once
    assert mode(0.0, (0.8, 0.2), (0.4, 0.2)) == 0
