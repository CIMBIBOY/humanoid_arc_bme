"""Walk-mode switch: slow walk / walk / auto only, limit-checked, only while disarmed."""
import types

import pytest

from humanoid_arc_bme.onboard.runtime.groot_controller import check_walk_mode
from test_web import TOKEN, req, server, wait_green  # noqa: F401  (fixture)


def lim(vx):
    return types.SimpleNamespace(base_vel_max=(vx, 0.3, 0.5))


def test_only_walk_modes_and_the_limits_must_serve_them():
    check_walk_mode(1, lim(0.5))
    check_walk_mode(2, lim(1.0))
    for bad, limits in ((3, lim(3.0)), (0, lim(0.5)), (9, lim(0.5)), (2, lim(0.5)), (1, lim(1.2)), ("auto", lim(1.2))):
        with pytest.raises(ValueError):
            check_walk_mode(bad, limits)


def test_api_refuses_while_armed_and_without_walk_modes(server):
    rt, app, base = server
    wait_green(base)
    code, body, _ = req(base + "/api/walk_mode", {"mode": 1})
    assert code == 409 and b"no walk modes" in body                  # the fake robot's controller
    for bad in (1.9, True, "2", 1e308, None):
        assert req(base + "/api/walk_mode", {"mode": bad})[0] == 400
    rt.sup.state = "armed"
    assert rt.set_walk_mode(1) == (False, "disarm first")
    rt.sup.state = "disarmed"


def test_live_switch_to_walk_needs_the_permission():
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    c = GrootPlannerController.__new__(GrootPlannerController)
    c._mode_limits, c._allow_walk_mode_2, c.walk_mode = lim(1.0), False, 1
    with pytest.raises(ValueError):
        c.set_walk_mode(2)
    assert c.walk_mode == 1
    c._allow_walk_mode_2 = True
    c.set_walk_mode(2)
    assert c.walk_mode == 2
