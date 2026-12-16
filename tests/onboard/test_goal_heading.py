"""A goal with a heading: walk there, then turn on the spot to face that way."""
import math

from humanoid_arc_bme.onboard.runtime.path_follow import load_nav


def run(heading, start_yaw=0.0, goal=(1.0, 0.0)):
    t = [0.0]
    nav, why = load_nav("humanoid_arc_bme.onboard.nav.runtime_hook", clock=lambda: t[0])
    assert nav is not None, why
    nav.planner = lambda a, b, extra, **kw: [a, b]
    x, y, yaw = 0.0, 0.0, start_yaw
    nav.external_pose(t[0], x, y, yaw)
    route = nav.plan_goal([goal])
    route.heading = heading
    nav.start_goal(route)
    for _ in range(3000):
        t[0] += 0.02
        nav.external_pose(t[0], x, y, yaw)
        vx, _vy, wz = nav.command(None)
        x, y, yaw = x + vx * math.cos(yaw) * 0.02, y + vx * math.sin(yaw) * 0.02, yaw + wz * 0.02
        if nav.s.follower.state == "SUCCEEDED":
            break
    return nav.s.follower.state, x, y, yaw


def test_the_robot_ends_up_facing_the_asked_way():
    for want in (math.pi / 2, -math.pi / 2, math.pi):
        state, x, y, yaw = run(want)
        assert state == "SUCCEEDED" and math.hypot(x - 1.0, y) < 0.45
        assert abs(math.remainder(yaw - want, 2 * math.pi)) < 0.2


def test_without_a_heading_it_keeps_the_way_it_walked():
    state, _x, _y, yaw = run(None)
    assert state == "SUCCEEDED" and abs(yaw) < 0.2
