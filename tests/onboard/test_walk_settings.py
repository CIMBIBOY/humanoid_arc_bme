"""The page's walking settings: bounded by the operator limits, refused while moving, never an unusable SONIC mode."""
import contextlib
from types import SimpleNamespace

import pytest

from humanoid_arc_bme.onboard.runtime import path_follow
from humanoid_arc_bme.onboard.runtime.operator_runtime import OperatorRuntime


@pytest.fixture
def rt():
    saved = dict(path_follow.GOAL_LIMITS), dict(path_follow.TUNE)
    r = OperatorRuntime.__new__(OperatorRuntime)
    r.lim = SimpleNamespace(vx_max=0.4, wz_max=0.35)
    r.controller = SimpleNamespace(walk_mode=1, last_planner=None)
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
    with pytest.raises(ValueError):
        rt.set_walk_settings({"mode": 2})
    with pytest.raises(ValueError):
        rt.set_walk_settings({"speed": float("nan")})
    rt.sup = SimpleNamespace(armed=True, held=True, target=(0.0, 0.0, 0.0))
    with pytest.raises(PermissionError):
        rt.set_walk_settings({"speed": 0.35})
