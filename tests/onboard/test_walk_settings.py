"""The page's walking settings: bounded by the operator limits, refused while moving, never an unusable SONIC mode."""
import contextlib
import dataclasses
from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard.runtime import path_follow
from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime


@dataclasses.dataclass(frozen=True)
class Lim:
    vx_max: float
    wz_max: float


@pytest.fixture
def rt():
    saved = dict(path_follow.GOAL_LIMITS), dict(path_follow.TUNE)
    r = OperatorRuntime.__new__(OperatorRuntime)
    r.lim = Lim(vx_max=0.4, wz_max=0.35)
    r.obstacle = SimpleNamespace(distance=lambda d: None)
    r.controller = SimpleNamespace(walk_mode=1, last_planner=None, mode_height=0.8)
    r.controller.set_mode = lambda i, h=None: setattr(r.controller, "walk_mode", i)
    r.nav, r.mode = None, "teleop"
    r.sup = SimpleNamespace(armed=False, held=False, target=(0.0, 0.0, 0.0))
    r._locked = lambda: contextlib.nullcontext()
    r._safe_log = lambda *a: None
    yield r
    path_follow.GOAL_LIMITS.update(saved[0]); path_follow.TUNE.update(saved[1])


def test_speeds_are_clamped_to_the_operator_limits(rt):
    out = rt.set_walk_settings({"speed": 2.0, "turn": 2.0, "walk_floor": True})
    assert out["speed"] == 0.4 and out["turn"] == 0.35 and out["walk_floor"] is True
    out = rt.set_walk_settings({"speed": 0.0})
    assert out["speed"] == 0.32 and out["turn"] == 0.35            # below the step speed is raised; the turn rate stays


def test_walk_mode_that_cannot_move_and_changes_while_moving_are_refused(rt):
    with pytest.raises(ValueError, match="type exactly"):
        rt.set_walk_settings({"mode": 2})
    with pytest.raises(ValueError):
        rt.set_walk_settings({"speed": float("nan")})
    rt.sup = SimpleNamespace(armed=True, held=True, target=(0.0, 0.0, 0.0))
    with pytest.raises(PermissionError):
        rt.set_walk_settings({"speed": 0.35})


def test_special_modes_need_the_typed_phrase_and_the_speed_limit(rt):
    with pytest.raises(ValueError, match="type exactly"):
        rt.set_walk_settings({"mode": 18})
    assert rt.set_walk_settings({"mode": 18, "confirm": "MODE STEALTH WALK"})["mode"] == 18
    with pytest.raises(ValueError, match="above the forward limit"):
        rt.set_walk_settings({"mode": 3, "confirm": "MODE RUN"})
    assert rt.set_walk_settings({"mode": 1})["mode"] == 1


def test_controller_messages_per_kind_and_reset_on_disarm():
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    sent = []
    c = GrootPlannerController(SimpleNamespace(send=sent.append), enabled=True, select_planner=False, threaded=False, clock=lambda: 0.0)
    for mode, cmd, expect in ((18, (0.4, 0, 0), 18), (18, (0.0, 0, 0), 0), (4, (0.4, 0, 0), 4)):
        c.set_mode(mode)
        c._cmd = cmd
        c._planner_msg()
        assert c.last_planner["mode"] == expect, (mode, cmd)
        if mode == 4:
            assert c.last_planner["speed"] == -1.0 and c.last_planner["height"] == 0.8
    c.on_disarm(0.0, "stop")
    assert c.walk_mode == 1


def test_walk_raises_the_forward_limit_only_while_selected(rt):
    rt.set_walk_settings({"mode": 2, "confirm": "MODE WALK"})
    assert rt.lim.vx_max == 1.0 and rt.sup.lim.vx_max == 1.0 and rt.walk_settings()["speed_max"] == 0.4
    rt.controller.walk_mode = 1                      # what a disarm / STOP does in the controller
    rt._sync_walk_limits()
    assert rt.lim.vx_max == 0.4 and rt.sup.lim.vx_max == 0.4
    rt.set_walk_settings({"mode": 2, "confirm": "MODE WALK"})
    rt.mode = "waypoints"
    rt._sync_walk_limits()
    assert rt.controller.walk_mode == 1 and rt.lim.vx_max == 0.4


def test_walk_is_refused_without_the_guard(rt):
    rt.obstacle = SimpleNamespace(distance=None)
    with pytest.raises(PermissionError, match="guard"):
        rt.set_walk_settings({"mode": 2, "confirm": "MODE WALK"})
    assert rt.lim.vx_max == 0.4


@pytest.mark.parametrize("mode", [5, 6, 7, 8, 14])
def test_floor_modes_are_gone(mode, rt):
    """Removed 2026-12-11: standing up out of them is not safe."""
    with pytest.raises(ValueError):
        rt.set_walk_settings({"mode": mode, "confirm": "MODE LIE FACE DOWN"})
    assert mode not in [m["id"] for m in rt.walk_settings()["modes"]]


def test_squat_does_not_go_below_its_floor():
    from humanoid_arc_bme.onboard.runtime.groot_controller import GrootPlannerController

    c = GrootPlannerController(SimpleNamespace(send=lambda m: None), enabled=True, select_planner=False, threaded=False, clock=lambda: 0.0)
    c.set_mode(4, 0.2)
    assert c.mode_height == 0.55
