"""'pick up' / 'put it down' through the TaskExecutor into skills/pick_object.py (ExecutorConfig.pick_skill = "pick_object"): grasp with
closure confirmation, carry with grip checks every tick, object lost while carrying, place, HOLD pause, STOP keeps the object held."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.command import LocalGrammarParser, Pick, Place
from humanoid_arc_bme.onboard.g1_layout import RIGHT_HAND_JOINTS
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, SUCCEEDED, ExecutorConfig, TaskExecutor, TaskObservation
from tests.onboard.test_pick_object import CUP, POSE, World


def _executor():
    # the executor <-> skill plumbing in the side-grasp test world (its cup sits at the side stance, the world tracks the waist pitch); the
    # robot default (top grasp, SONIC holding the pitch) is checked by tests/onboard/test_pick_top.py and in Isaac
    ex = TaskExecutor(SimpleNamespace(holding=False, _runner=None), ExecutorConfig(pick_skill="pick_object", pick_plan_in_thread=False,
                                                                                    pick_grasp_style="side", pick_waist_pitch_tracked=True))
    ex._target = ("cup", "red", tuple(CUP.center))                   # as the docking approach leaves it (tested in the executor suite)
    ex._clear_keep = None
    ex._steps = [("grasp_obj",)]
    ex._begin("Pick", "grasp_obj")
    return ex


def _obs(w, held=True, safe=True):
    return TaskObservation(w.t, POSE, (), dict(w.j), 0.0, False, safe, (), None, w.obs().roll, 0.0, held)


def _drive(ex, w, n=2000, hook=None):
    out = None
    for _ in range(n):
        if hook:
            hook(w, ex)
        out = ex.tick(_obs(w), 0.05)
        w.step(0.05, out.arm)
        if out.status.state != RUNNING:
            break
    return out


def test_grammar_still_parses_pick_and_place():
    g = LocalGrammarParser()
    assert g.parse("pick up the red cup") == Pick("cup", "red") and g.parse("put it down") == Place("front")


def test_pick_carry_and_place_through_the_executor():
    w = World(CUP)
    ex = _executor()
    out = _drive(ex, w)
    assert out.status.state == SUCCEEDED and ex._carry is not None and w.engaged, out.status
    for _ in range(20):                                               # carrying while idle: arms held, grip checked every tick
        out = ex.tick(_obs(w), 0.05)
        w.step(0.05, out.arm)
        assert out.arm is not None and ex._carry is not None
    assert ex.submit(Pick("cup"), _obs(w)).state == FAILED            # already holding
    assert ex.submit(Place("front"), _obs(w)).state == RUNNING
    out = _drive(ex, w)
    assert out.status.state == SUCCEEDED and out.arm is None and not w.engaged and ex._carry is None
    assert abs(w.c[2] - CUP.center[2]) < 0.03


def test_object_lost_while_carrying_is_reported_and_the_arm_held():
    w = World(CUP)
    ex = _executor()
    _drive(ex, w)
    w.engaged = False
    for n, v in zip(RIGHT_HAND_JOINTS, w.hr.closure_to_joints(1.0)):
        w.j[n] = float(v)
    out = ex.tick(_obs(w), 0.05)
    assert ex._carry is None and out.arm is not None and "object lost while carrying" in ex.status.message


def test_stop_during_the_pick_keeps_a_held_object_held():
    w = World(CUP)
    ex = _executor()

    def hook(w_, e):
        if e._obj_skill is not None and e._obj_skill.phase == "lift":
            e.stop("operator stop")
    out = _drive(ex, w, hook=hook)
    assert ex.status.state == FAILED and ex._carry is not None and w.engaged    # still held, still carried


def test_hold_released_pauses_the_pick():
    w = World(CUP)
    ex = _executor()
    for _ in range(30):
        out = ex.tick(_obs(w), 0.05)
        w.step(0.05, out.arm)
    phase = ex._obj_skill.phase
    frozen = out.arm
    for _ in range(10):
        out = ex.tick(_obs(w, held=False), 0.05)
        w.step(0.05, out.arm)
        assert out.arm == frozen and out.status.phase.endswith(":paused")
    assert ex._obj_skill.phase == phase
