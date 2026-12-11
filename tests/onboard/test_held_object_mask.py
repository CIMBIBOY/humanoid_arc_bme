"""The executor reports the object in the hand for the own-body mask; the stack keeps the mask in step (set after the grasp, cleared after)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from humanoid_arc_bme.onboard.manipulation.kinematics import DEFAULT_TOOL_OFFSET
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig, TaskExecutor


def executor(carry):
    ex = TaskExecutor(SimpleNamespace(holding=False, side=None, _runner=None), ExecutorConfig(pick_skill="pick_object", pick_plan_in_thread=False))
    ex._carry, ex._target, ex._side = carry, ("cup", "red", (1.0, 0.0, 0.8)), "right"
    return ex


def test_nothing_held_gives_none():
    assert executor(None).held_object() is None


@pytest.mark.parametrize("psi_deg", [0.0, -15.0])
def test_a_top_grasp_puts_the_mug_at_its_pocket_from_the_tool_point(psi_deg):
    pocket = np.array([0.135, 0.07, -0.02])
    ex = executor(SimpleNamespace(holding=True, pocket=pocket, plan_info={"wrist_yaw_deg": psi_deg}))
    shape, size, hand, off = ex.held_object()
    m = ex.cfg.held_mask_margin_m
    assert shape == "cylinder" and hand == "right" and size == pytest.approx((0.04 + m, 0.10 + 2 * m))     # vocabulary cup (the mug)
    d = pocket - np.asarray(DEFAULT_TOOL_OFFSET)
    c, s = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    assert off == pytest.approx((c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]), abs=1e-4)
