"""Normal walk below 0.8 m/s: stands by default, sent as asked (never raised) with G1_WALK2_SLOW=1."""
from humanoid_arc_bme.onboard.runtime.groot_controller import FakeTransport, GrootPlannerController


def planner(monkeypatch, on):
    monkeypatch.setenv("G1_WALK2_SLOW", "1" if on else "")
    g = GrootPlannerController(FakeTransport(), enabled=True, threaded=False, walk_mode=2,
                               walk_hysteresis={"enabled": True, "start_speed": 0.3, "continue_speed": 0.3})
    g._cmd = (0.35, 0.0, 0.0)
    g._planner_msg()
    return g.last_planner


def test_default_stands_and_the_switch_sends_the_asked_speed(monkeypatch):
    assert planner(monkeypatch, False)["mode"] == 0
    p = planner(monkeypatch, True)
    assert p["mode"] == 2 and p["speed"] == 0.35
