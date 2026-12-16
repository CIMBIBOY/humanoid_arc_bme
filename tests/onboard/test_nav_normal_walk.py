"""Walking card switch: click-to-go sends normal walk at the asked speed; joystick driving stays in slow walk."""
from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController


def planner(switch, nav):
    g = GrootPlannerController(FakeTransport(), enabled=True, threaded=False)
    g._streaming = True
    g.nav_normal_walk, g.driving_nav = switch, nav
    g.step(0.0, 0.02, None, (0.35, 0.0, 0.0))
    return g.last_planner


def test_normal_walk_only_for_click_to_go_with_the_switch_on():
    on = planner(True, True)
    assert on["mode"] == 2 and on["speed"] == 0.35
    for switch, nav in ((False, True), (True, False), (False, False)):
        assert planner(switch, nav)["mode"] == 1
