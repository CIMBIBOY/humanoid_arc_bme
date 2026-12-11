"""Walk mode through the REAL runtime loop (fake robot): the command may exceed the limits file only while Walk is selected, never above 1.0 m/s,
and the old limit is back after a disarm."""
from types import SimpleNamespace

from humanoid_arc_bme.onboard.runtime.controllers import FakeController

from test_operator_runtime import arm, make, run


class Walker(FakeController):
    walk_mode = 1

    def set_mode(self, mode, height=None):
        self.walk_mode = mode

    def on_disarm(self, now, reason):
        self.walk_mode = 1
        parent = getattr(super(), "on_disarm", None)
        if parent:
            parent(now, reason)


def test_walk_limit_applies_in_the_loop_and_goes_away_on_disarm(tmp_path):
    rt, clock, _ = make(tmp_path, controllers={"fake": Walker()})
    rt.obstacle.distance, rt.obstacle.v_nominal = (lambda direction: float("inf")), float("inf")
    base = rt.lim.vx_max
    assert base < 0.8
    run(rt, clock, 1.0)
    ok, why = arm(rt)
    assert ok, why
    run(rt, clock, 0.5)
    rt.set_walk_settings({"mode": 2, "confirm": "MODE WALK"})
    assert rt.lim.vx_max == 1.0
    run(rt, clock, 0.5)                                   # released inputs after the mode change
    run(rt, clock, 6.0, hb=(1.0, 0.0, 0.0), held=True)
    assert base < rt.last_cmd[0] <= 1.0 + 1e-9, rt.last_cmd
    rt.disarm() if hasattr(rt, "disarm") else rt.sup.disarm(clock(), "test")
    run(rt, clock, 0.5)
    assert rt.controller.walk_mode == 1 and rt.lim.vx_max == base and rt.sup.lim.vx_max == base
