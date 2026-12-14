"""The turn rate is limited while walking, not in place (operator, 2026-12-14)."""
from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController


def sent(cmd, limit=0.25):
    g = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, walk_wz_max=limit,
                               walk_hysteresis={"enabled": True, "start_speed": 0.3, "continue_speed": 0.3})
    g._streaming = True
    g.step(0.0, 0.1, None, cmd)
    return g._cmd


def test_walking_limits_the_turn_and_in_place_does_not():
    assert sent((0.35, 0.0, 0.5))[2] == 0.25 and sent((0.35, 0.0, -0.5))[2] == -0.25
    assert sent((0.0, 0.0, 0.5))[2] == 0.5
    assert sent((0.35, 0.0, 0.5), limit=None)[2] == 0.5
