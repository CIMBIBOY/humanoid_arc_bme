"""Fetch ("bring me the red mug") end to end in the CPU simulator: search, pick, walk back, hand over, and the failure injections.
A KINEMATIC check of the logic and the wiring (grasp physics belongs to Isaac Lab)."""

import dataclasses
import math

import pytest

from humanoid_arc_bme.cpusim.session import make_session
from humanoid_arc_bme.cpusim.world import Box, Cylinder, World
from humanoid_arc_bme.onboard.command.types import Fetch, Release
from humanoid_arc_bme.onboard.stack import default_runner_config
from humanoid_arc_bme.onboard.task.executor import ExecutorConfig

RED, BLUE = (200, 30, 30), (30, 60, 200)


def mug(x, y, color=RED, z=0.72):
    return Cylinder(x, y, 0.04, 0.12, color, "mug", base_z=z)


def world_behind(*mugs):
    """A table 1 m BEHIND the robot (it starts facing +x at the origin, the operator's place P0)."""
    return World(boxes=[Box(-1.6, -0.95, -0.5, 0.5, 0.72)], cylinders=list(mugs))


def world_ahead(*mugs):
    return World(boxes=[Box(0.95, 1.6, -0.5, 0.5, 0.72)], cylinders=list(mugs))


# OPEN GUARD ISSUE (reported): docked, the pelvis stands ~0.11-0.17 m from the table edge. The guard's turn-in-place exception refuses while a
# raw obstacle is within turn_clearance_m (0.45 m, a placeholder) and the base never reverses, so with the stack's default config the robot cannot
# leave the table it picked from. These tests lower the clearance so the rest of the Fetch can be checked; the decision belongs to the guard owner.
LEAVE_TABLE = dataclasses.replace(default_runner_config(), turn_clearance_m=0.05)


def start(world, **kw):
    s = make_session(world, runner_cfg=LEAVE_TABLE, **kw)
    s.run(1.0)
    return s


def until_done(s, seconds=400, stop_when=None):
    s.run(seconds, until=lambda s: not s.stack.executor.busy() or (stop_when is not None and stop_when(s)))
    return s.stack.executor.status


def phases(s):
    """The stage names the operator saw, in order, without repeats."""
    out = []
    for row in s.log:
        if row[5] == "running" and (not out or out[-1] != row[6]):
            out.append(row[6])
    return out


def test_mug_behind_the_robot_is_found_and_fetched():
    w = world_behind(mug(-1.04, -0.04), mug(-1.07, 0.15, BLUE))
    s = start(w)
    st = s.command(Fetch("mug", "red"))
    assert st.state == "running" and st.phase == "searching"
    st = until_done(s, stop_when=lambda s: s.stack.executor.status.phase == "handing over" and s.stack.executor._phase == "handover")
    ex = s.stack.executor
    assert ex.status.state == "running" and ex._phase == "handover", (ex.status, ex.last_error)
    red = w.cylinders[0]
    assert s.robot.held is red and red.base_z > 0.72 + 0.03                              # lifted off the table
    seen = phases(s)
    assert seen.index("searching") < seen.index("going") < seen.index("picking") < seen.index("returning") < seen.index("handing over")
    # at the hand-over stand-off: handover_standoff_m short of P0, facing it
    assert abs(math.hypot(s.robot.x, s.robot.y) - ex.cfg.handover_standoff_m) < 0.12
    assert abs(math.remainder(s.robot.yaw - math.atan2(-s.robot.y, -s.robot.x), 2 * math.pi)) < 0.15
    assert s.robot.speed() < 0.03
