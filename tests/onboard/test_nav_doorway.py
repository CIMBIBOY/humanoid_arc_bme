"""Navigation fixes from the Isaac nav runs: along-track arrival at the gait floor (S2 stop-and-go near the goal), doorway centring from
the costmap gap (S3 off the centre line), and the map/waypoint follower fed with the localizer pose (S4 'arrived' after 0.25 m)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from humanoid_arc_bme.onboard.api.safety import load_limits
from humanoid_arc_bme.onboard.command import Move
from humanoid_arc_bme.onboard.paths import CONFIG_DIR, DEFAULT_LIMITS
from humanoid_arc_bme.onboard.pipeline.perception.costmap import LocalCostmap
from humanoid_arc_bme.onboard.skills.door_runner import DoorRunner
from humanoid_arc_bme.onboard.task.executor import RUNNING, SUCCEEDED, ExecutorConfig, TaskExecutor, TaskObservation

DOOR = load_limits(CONFIG_DIR / "g1_limits_door.yaml")


def _ex():
    return TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))


def test_move_arrives_along_track_even_with_a_sideways_error():
    ex = _ex()
    ex.submit(Move(1.2, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    x, y, yaw, t = 0.0, 0.0, 0.0, 0.0
    while t < 30:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        if out.status.state != RUNNING:
            break
        c, s = math.cos(yaw + 0.25), math.sin(yaw + 0.25)                # SONIC drifts: it walks 14 deg off the commanded heading
        x += c * out.base[0] * 0.05
        y += s * out.base[0] * 0.05
        yaw += out.base[2] * 0.05
        t += 0.05
    assert out.status.state == SUCCEEDED and t < 9.0, (out.status, t)   # no 60 s of stop-and-go turning back for the point
    assert abs(y) < 0.10, y                                              # the line-following law also removes the heading drift


def _costmap_with_jambs(y_left, y_right, x0=0.6, x1=1.2):
    cm = LocalCostmap()
    pts = []
    for x in np.arange(x0, x1, 0.02):
        for z in (0.3, 0.6, 0.9):
            pts += [(x, y_left, z), (x, y_right, z)]
    cm.update(np.array(pts * 3), 0.0)
    return cm


def test_gap_ahead_finds_the_doorway_centre():
    assert abs(_costmap_with_jambs(0.43, -0.43).gap_ahead() - 0.0) < 0.03
    assert abs(_costmap_with_jambs(0.30, -0.56).gap_ahead() - (-0.13)) < 0.03    # the robot is 13 cm off the centre line
    assert _costmap_with_jambs(0.43, -2.0).gap_ahead() is None                     # one side only: not a doorway
    assert _costmap_with_jambs(0.20, -0.20).gap_ahead() is None                    # too narrow to be a passage
    assert LocalCostmap().gap_ahead() is None


def test_move_steers_toward_the_doorway_centre():
    ex = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, settle_gate_hold_s=0.0), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))
    ex.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    out = ex.tick(TaskObservation(0.05, (0.0, 0.0, 0.0), gap_y=-0.13), 0.05)
    assert out.base[2] < 0.0                                                     # turns toward the centre (to the right)
    out2 = TaskExecutor(None, ExecutorConfig(min_walk_mps=0.3, settle_gate_hold_s=0.0), door=DoorRunner(None, load_limits(DEFAULT_LIMITS), profile_limits=DOOR))
    out2.submit(Move(2.0, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert out2.tick(TaskObservation(0.05, (0.0, 0.0, 0.0), gap_y=None), 0.05).base[2] == 0.0


def test_autonomy_feeds_the_localizer_pose_to_the_map_follower():
    from humanoid_arc_bme.onboard.pipeline.interfaces import LocalizerEstimate, yaw_pose
    from humanoid_arc_bme.onboard.runtime.autonomy import AutonomyLoop

    fixes = []
    nav = SimpleNamespace(external_pose=lambda t, x, y, yaw: fixes.append((t, x, y, yaw)))
    rt = SimpleNamespace(sup=SimpleNamespace(armed=True, held=True), mode="ros", state=None, fault=None, nav=nav,
                         set_external_cmd=lambda *c: None)
    est = LocalizerEstimate(1.0, yaw_pose(0.4, 0.2, 0.0, 0.3), (1e-4,) * 6)
    frame = SimpleNamespace(stamp=1.0, pose=est)
    hub = SimpleNamespace(frame=lambda now, state, safe=True: frame)
    stack = SimpleNamespace(step=lambda f, dt: SimpleNamespace(base=(0.0, 0.0, 0.0), arm=None), stop=lambda why="": None,
                            reset_perception=lambda: None)
    loop = AutonomyLoop(rt, stack, hub, controller=SimpleNamespace(set_upper_body=lambda *a: None, release_upper_body=lambda: None))
    loop._armed_before = True
    loop.tick()
    assert fixes and abs(fixes[0][1] - 0.4) < 1e-9 and abs(fixes[0][3] - 0.3) < 1e-9


def test_map_follower_never_succeeds_on_dead_reckoning_when_a_localizer_is_required():
    """Isaac S4: the waypoint follower reported SUCCEEDED after 0.34 m of a 1.0 m goal (it integrated its own commands while SONIC
    stepped in place). With require_external_pose (set when the autonomy stack runs) a silent localizer fails it with zero command;
    the adapter the runtime holds forwards the pose and the flag."""
    from humanoid_arc_bme.onboard.nav.runtime_hook import NavSession
    from humanoid_arc_bme.onboard.runtime.path_follow import NavSessionAdapter

    t = {"now": 0.0}
    ad = NavSessionAdapter(NavSession(), clock=lambda: t["now"])
    ad.require_external_pose = True
    assert ad.require_external_pose is True
    ad.set_waypoints([[1.0, 0.0]])
    state = None
    cmds = []
    for _ in range(100):                                             # no external pose ever arrives
        c = ad.command(state)
        cmds.append(tuple(c) if c is not None else (0.0, 0.0, 0.0))
        t["now"] += 0.05
    st = ad.status()
    assert st.get("state") == "FAILED" and st.get("reason") == "no_external_pose", st
    assert all(abs(v) < 1e-9 for c in cmds for v in c)
    t["now"] = 0.0                                                    # the old behaviour, for contrast: dead reckoning "arrives"
    old = NavSessionAdapter(NavSession(), clock=lambda: t["now"])
    old.set_waypoints([[1.0, 0.0]])
    for _ in range(600):
        old.command(None)
        t["now"] += 0.05
    assert old.status().get("state") == "SUCCEEDED"
    ad2 = NavSessionAdapter(NavSession(), clock=lambda: t["now"])
    ad2.external_pose(t["now"], 0.0, 0.0, 0.0)
    assert ad2.s.external_fixes == 1


def test_floored_move_holds_its_line_against_sideways_drift():
    """Isaac R20 S10: legs ended 0.24-0.46 m off their line. With a SONIC-like sideways drift (0.08 m/s to the right while walking) the
    cross-track law keeps the robot within 0.12 m of the line and it arrives (R20 had 0.24-0.46 m).
    The bound was 0.10 m with the cross-track lookahead 0.4 m; the lookahead is 0.6 m since 2026-11-28 (line_lookahead_m comment in executor.py,
    commit 2023ed5: a shorter one made the robot stop and turn in place at 15 cm off the line), which gives 0.112 m in this plant (0.094 at 0.4)."""
    ex = _ex()
    ex.submit(Move(2.15, 0.0, relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    x, y, yaw, t, worst = 0.0, 0.0, 0.0, 0.0, 0.0
    while t < 30:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        if out.status.state != RUNNING:
            break
        c, s = math.cos(yaw), math.sin(yaw)
        drift = 0.08 if out.base[0] > 0 else 0.0
        x += (c * out.base[0] + s * drift) * 0.05
        y += (s * out.base[0] - c * drift) * 0.05
        yaw += out.base[2] * 0.05
        t += 0.05
        if x > 0.5:
            worst = max(worst, abs(y))
        sp = math.hypot(out.base[0], out.base[1])
        assert sp == 0.0 or sp >= 0.3 - 1e-9
    assert out.status.state == SUCCEEDED and worst < 0.12, (worst, out.status)


def test_route_walks_10_m_as_floored_legs():
    """Isaac R20 S9: the runtime waypoint follower runs under the 0.2 m/s cap (SONIC steps in place). A Route runs the same waypoints as
    turn-in-place + floored line-following legs under the nav permit."""
    from humanoid_arc_bme.onboard.command import Route

    ex = _ex()
    route = Route(((3.0, 0.0), (3.0, 2.2), (6.0, 2.2), (6.0, 0.0)), "start")      # 10.4 m
    assert ex.submit(route, TaskObservation(0.0, (0.0, 0.0, 0.0))).state == "failed"   # needs the operator's accept_relaxations
    assert ex.submit(Route(route.waypoints, "start", relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0))).state == RUNNING
    assert ex.permit is not None and ex.permit.ttl_s >= 2 * 10.4 / 0.3
    x, y, yaw, t, ends = 0.0, 0.0, 0.0, 0.0, []
    while t < 150:
        out = ex.tick(TaskObservation(t, (x, y, yaw)), 0.05)
        if out.status.state != RUNNING:
            break
        sp = math.hypot(out.base[0], out.base[1])
        assert sp == 0.0 or sp >= 0.3 - 1e-9
        c, s = math.cos(yaw), math.sin(yaw)
        drift = 0.06 if out.base[0] > 0 else 0.0
        x += (c * out.base[0] + s * drift) * 0.05
        y += (s * out.base[0] - c * drift) * 0.05
        yaw += out.base[2] * 0.05
        t += 0.05
    assert out.status.state == SUCCEEDED, out.status
    assert math.dist((x, y), (6.0, 0.0)) < 0.25, (x, y)
    from humanoid_arc_bme.onboard.command.types import Route as R
    import pytest
    with pytest.raises(ValueError):
        R(tuple((float(i), 0.0) for i in range(30)))                                   # too many waypoints
    st = _ex().submit(R(((20.0, 0.0), (0.0, 0.0)), relax=True), TaskObservation(0.0, (0.0, 0.0, 0.0)))
    assert st.state == "failed" and "longer than" in st.message                         # 40 m


def test_gateway_route_endpoint_needs_confirm():
    import pytest
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from humanoid_arc_bme.onboard.command import Route
    from humanoid_arc_bme.onboard.runtime.command_gateway import create_app
    from humanoid_arc_bme.onboard.task.executor import TaskStatus

    class Svc:
        def __init__(self):
            self.sub = []

        def parse(self, t):
            raise AssertionError("not used")

        def submit(self, c):
            self.sub.append(c)
            return TaskStatus(RUNNING, "turn", "", "Route")

        def stop(self, w):
            pass

        def status(self):
            return {}

        def scene(self):
            return []

        def ready(self):
            return True, ""

    svc = Svc()
    c = TestClient(create_app(svc, "tok"))
    h = {"Authorization": "Bearer tok"}
    r = c.post("/api/route", json={"waypoints": [[2.0, 0.0], [2.0, 1.0]]}, headers=h).json()
    assert r["needs_confirm"] and r["command"]["intent"] == "route" and not svc.sub
    c.post("/api/confirm", json={"id": r["id"], "accept_relaxations": True}, headers=h)
    assert svc.sub == [Route(((2.0, 0.0), (2.0, 1.0)), "start", relax=True)]
    assert c.post("/api/route", json={"waypoints": [[1.0, 0.0]]}).status_code == 401
