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


# Docked, the pelvis stands ~0.11-0.17 m from the table edge and the guard refuses an in-place turn within turn_clearance_m (0.45 m). On the robot
# the return starts with a straight back-off (ExecutorConfig.fetch_backoff_m) that the runner allows only with a clear lidar rear corridor. The
# CPU sim has no lidar, so these tests switch the back-off off and lower the clearance to check the rest of the Fetch; the back-off itself is
# checked in test_backoff_without_a_lidar_fails_closed below and in Isaac.
LEAVE_TABLE = dataclasses.replace(default_runner_config(), turn_clearance_m=0.05)


def start(world, **kw):
    kw["executor_cfg"] = dataclasses.replace(kw.get("executor_cfg") or ExecutorConfig(), fetch_backoff_m=0.0)
    s = make_session(world, runner_cfg=kw.pop("runner_cfg", LEAVE_TABLE), **kw)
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


def at_handover(s):
    return s.stack.executor._phase == "handover" and s.stack.executor.busy()


def fetch_to_handover(world=None, **kw):
    """A session with the red mug picked and held out at the hand-over (the mug is ahead: no search)."""
    w = world or world_ahead(mug(1.04, 0.04), mug(1.07, -0.15, BLUE))
    s = start(w, **kw)
    assert s.command(Fetch("mug", "red")).state == "running"
    until_done(s, stop_when=at_handover)
    assert at_handover(s), (s.stack.executor.status, s.stack.executor.last_error)
    return s, w


def test_release_by_command_opens_the_hand_waits_and_takes_the_arm_home():
    s, w = fetch_to_handover()
    ex = s.stack.executor
    assert s.robot.held is w.cylinders[0] and ex.arm.holding
    s.run(3.0)
    assert s.robot.held is w.cylinders[0] and ex.busy()                   # waiting: nothing opens by itself
    assert s.command(Release()).state == "running"
    st = until_done(s, 60)
    assert st.state == "succeeded" and "handed over the red mug" in st.message, (st, ex.last_error)
    assert s.robot.held is None and ex.arm.holding is False
    assert ex.fail_code == "" and ex._arm_targets is None                    # the arm is back with the planner


def test_a_pull_from_the_contact_estimate_releases_like_the_command():
    s, w = fetch_to_handover()
    pulled = [False]
    s.stack.executor.pull_detector = lambda: pulled[0]
    s.run(2.0)
    assert s.stack.executor.busy() and s.robot.held is not None
    pulled[0] = True
    st = until_done(s, 60)
    assert st.state == "succeeded" and s.robot.held is None


def test_the_hand_stays_closed_on_a_timeout_no_one_took_it():
    s, w = fetch_to_handover(executor_cfg=ExecutorConfig(handover_timeout_s=5.0))
    st = until_done(s, 30)
    ex = s.stack.executor
    assert st.state == "failed" and ex.fail_code == "no_one_took_it" and "no one took it" in st.message, st
    s.run(5.0)
    assert s.robot.held is w.cylinders[0] and ex.arm.holding and s.robot.speed() < 0.03          # still in the hand, arm held out
    assert s.command(Release()).state == "running"                          # someone comes later: Release still works
    assert until_done(s, 60).state == "succeeded" and s.robot.held is None


def sweep_deg(s, t0):
    """Total measured yaw turned (degrees, signed) since time t0, from the simulated robot's own yaw."""
    yaws = [row[3] for row in s.log if row[0] >= t0]
    return math.degrees(sum(math.remainder(b - a, 2 * math.pi) for a, b in zip(yaws, yaws[1:])))


def test_no_mug_is_not_found_after_a_full_turn():
    s = start(world_ahead())                                           # a table, no mug
    t0, pose0 = s.t, (s.robot.x, s.robot.y)
    s.command(Fetch("mug", "red"))
    st = until_done(s, 300)
    ex = s.stack.executor
    assert st.state == "failed" and ex.fail_code == "not_found" and "not found" in st.message, (st, ex.last_error)
    assert 345 < sweep_deg(s, t0) < 375                                # 360 deg turned, measured
    assert math.dist((s.robot.x, s.robot.y), pose0) < 0.03             # no translation at all
    assert s.robot.speed() < 0.03


def test_only_a_blue_mug_is_not_accepted_for_the_red_one():
    s = start(world_ahead(mug(1.04, 0.04, BLUE)))
    pose0 = (s.robot.x, s.robot.y)
    s.command(Fetch("mug", "red"))
    st = until_done(s, 300)
    assert st.state == "failed" and s.stack.executor.fail_code == "not_found" and "blue mug" in st.message, st      # it says what it saw instead
    assert math.dist((s.robot.x, s.robot.y), pose0) < 0.03 and s.robot.held is None


def test_a_slow_turn_plant_still_covers_the_circle_on_the_measured_yaw():
    s = start(world_behind(mug(-1.04, -0.04)), yaw_gain=0.4)
    s.command(Fetch("mug", "red"))
    st = until_done(s, stop_when=at_handover, seconds=500)
    assert at_handover(s), (s.stack.executor.status, s.stack.executor.last_error)


def test_grasp_on_air_fails_with_a_reason_and_does_not_return():
    w = world_ahead(mug(1.04, 0.04))
    s = start(w)
    s.command(Fetch("mug", "red"))
    until_done(s, stop_when=lambda s: s.stack.executor._phase == "grasp")
    assert s.stack.executor._phase == "grasp"
    w.cylinders.clear()                                                # the mug vanishes: the hand closes on air
    st = until_done(s, 200)
    ex = s.stack.executor
    assert st.state == "failed" and ex.fail_code == "failed_picking" and "pick failed" in st.message, (st, ex.last_error)
    x, y = s.robot.x, s.robot.y
    s.run(5.0)
    assert math.dist((s.robot.x, s.robot.y), (x, y)) < 0.02 and s.robot.held is None      # it stays at the table: no return


# STOP in every phase: the base goes to zero at once and an object in the hand stays in the hand.
STOP_AT = {
    "search dwell": ("none", lambda ex: ex._phase == "search"),
    "search turn": ("none", lambda ex: ex._phase == "turn" and ex._fx.searching),
    "going": ("ahead", lambda ex: ex._phase == "approach"),
    "picking": ("ahead", lambda ex: ex._phase == "grasp"),
    "return turn": ("ahead", lambda ex: ex._phase == "turn" and ex._fx.returning),
    "return walk": ("ahead", lambda ex: ex._phase == "go" and ex._fx.returning),
    "present": ("ahead", lambda ex: ex._phase == "present" and ex._arm_started),
    "handover": ("ahead", lambda ex: ex._phase == "handover"),
    "release": ("ahead", lambda ex: ex._phase == "open_wait"),
}


@pytest.mark.parametrize("name", list(STOP_AT))
def test_stop_in_every_phase_zeroes_the_base_and_keeps_a_held_object(name):
    where, hit = STOP_AT[name]
    w = world_ahead(mug(1.04, 0.04)) if where == "ahead" else world_ahead()
    s = start(w)
    s.command(Fetch("mug", "red"))
    ex = s.stack.executor
    if name == "release":
        until_done(s, stop_when=at_handover)
        s.command(Release())
    until_done(s, 300, stop_when=lambda s: hit(ex))
    assert hit(ex), (name, ex.status, ex.last_error)
    held_before = s.robot.held
    s.say("stop")
    out = s.tick()
    assert not ex.busy() and ex.status.state == "failed" and out.base == (0.0, 0.0, 0.0)
    s.run(3.0)
    assert s.robot.speed() < 0.03 and not ex.busy()
    if name != "release":                                             # at "release" the hand is already open
        assert s.robot.held is held_before
    if name in ("return turn", "return walk", "present", "handover"):
        assert s.robot.held is not None and ex.arm.holding



def test_backoff_without_a_lidar_fails_closed():
    """The back-off reverses only under a clear lidar rear corridor. The CPU sim has no lidar: the runner keeps the reverse stopped, the robot
    never walks backward, and the Fetch fails at the back-off with its reason (the object stays held)."""
    w = world_ahead(mug(1.04, 0.0))
    s = make_session(w, executor_cfg=ExecutorConfig(), runner_cfg=default_runner_config())
    s.run(1.0)
    s.command(Fetch("mug", "red"))
    seen = []
    st = until_done(s, stop_when=lambda s_: seen.append(s_.stack.executor._phase) or False)
    assert "backoff" in seen, phases(s)
    assert st.state == "failed" and "step back" in st.message, (st.state, st.message)
    assert s.stack.executor.fail_code == "backoff_failed"
