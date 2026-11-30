"""SONIC gait floor for Move (executor.min_walk_mps): 0 or >= the floor, computed by the stack (no hidden controller floor, so no
overshoot), only with an operator-confirmed nav permit (the global S1 cap is below the floor)."""

from __future__ import annotations

import math

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command import Move
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import FAILED, RUNNING, SUCCEEDED, ExecutorConfig, TaskExecutor, TaskObservation

GLOBAL = load_limits(DEFAULT_LIMITS)
DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")


def _ex(floor=0.3, profile=True):
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=floor), door=DoorRunner(None, GLOBAL, profile_limits=DOOR if profile else None))


def test_move_needs_the_relaxation_when_the_floor_is_above_s1():
    ex = _ex()
    st = ex.submit(Move(1.2, 0.0), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert st.state == FAILED and "accept the relaxations" in st.message
    assert ex.submit(Move(1.2, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0))).state == RUNNING
    p = ex.permit
    assert p.skill == "nav" and p.problems() == [] and p.vx_min == 0.0 and p.vx_max == 0.3 and p.vy_max == 0.0 and p.rear_budget_m == 0.0
    assert _ex(profile=False).submit(Move(1.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0))).state == FAILED


def test_floor_commands_and_no_overshoot():
    ex = _ex()
    ex.submit(Move(1.2, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    x, t, speeds = 0.0, 0.0, []
    while t < 30:
        out = ex.tick(TaskObservation(t, (x, 0.0, 0.0)), 0.05)
        sp = math.hypot(out.base[0], out.base[1])
        speeds.append(sp)
        assert sp == 0.0 or sp >= 0.3 - 1e-9
        if out.status.state != RUNNING:
            break
        x += out.base[0] * 0.05
        t += 0.05
    assert out.status.state == SUCCEEDED
    assert 1.2 - 0.15 <= x <= 1.2 + 0.02                            # stops early by the stopping lead, never past the goal
    assert ex.permit is None


def test_stack_floor_tightens_guard_caps_below_the_floor():
    ex = _ex()
    ex.submit(Move(1.2, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert ex.apply_floor((0.2, 0.0, 0.1)) == (0.0, 0.0, 0.1)        # the guard capped it below SONIC's floor: stop, do not creep
    assert ex.apply_floor((0.35, 0.0, 0.0)) == (0.35, 0.0, 0.0)
    off = TaskExecutor(None, ExecutorConfig())                        # floor off: nothing changes
    assert off.apply_floor((0.1, 0.0, 0.0)) == (0.1, 0.0, 0.0)


def test_walk_profile_does_not_need_the_door_runner():
    """Isaac S4: a gateway 'go forward' confirmed with accept_relaxations must walk even in a stack without the door section."""
    ex = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, settle_gate_hold_s=0.0), walk_profile=DOOR)     # (settle gate off: one tick walks)
    assert ex.submit(Move(1.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0))).state == RUNNING
    assert ex.permit is not None and ex.permit.skill == "nav"
    out = ex.tick(TaskObservation(0.05, (0.0, 0.0, 0.0)), 0.05)
    assert out.base[0] >= 0.3 - 1e-9
    st = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3)).submit(Move(1.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert st.state == FAILED and "walk_profile" in st.message                       # the reason names the missing config


def test_shipped_autonomy_config_has_a_walk_profile():
    from humanoid_arc_bme.onboard.runtime.autonomy_main import load_config

    cfg = load_config(CONFIG_DIR / "autonomy.yaml")
    assert cfg["executor"]["walk_profile"] and cfg["executor"]["min_walk_mps"] == 0.3 and cfg["executor"]["pick_skill"] == "pick_object"
